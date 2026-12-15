"""Flask REST API and web application for Sports Person Tracking & Analytics."""

from __future__ import annotations

import logging
import mimetypes
import re
import shutil
import uuid
from pathlib import Path
from typing import Any, Dict, Optional

from flask import (
    Flask,
    Response,
    jsonify,
    request,
    send_file,
    send_from_directory,
)
from werkzeug.exceptions import RequestEntityTooLarge

from database.db import JobDatabase

from .config import (
    DATABASE_PATH,
    FRONTEND_DIR,
    MAX_UPLOAD_BYTES,
    OUTPUTS_DIR,
    STATIC_DIR,
    UPLOADS_DIR,
    get_runtime_capabilities,
)
from .job_manager import JobManager
from .pipeline_runner import build_analytics_extras
from .validators import (
    ValidationError,
    inspect_video_file,
    resolve_safe_output_file,
    validate_job_id,
    validate_processing_request,
    validate_upload_filename,
)

logger = logging.getLogger(__name__)
RANGE_HEADER_RE = re.compile(r"bytes=(\d*)-(\d*)")


def _serialize_job(job: Dict[str, Any]) -> Dict[str, Any]:
    """Strip internal filesystem paths and return safe API job representation."""
    results = job.get("results") or {}
    summary = results.get("summary") or {}
    return {
        "job_id": job["job_id"],
        "original_filename": job["original_filename"],
        "file_size": job["file_size"],
        "file_format": job["file_format"],
        "video_info": job.get("video_info") or {},
        "upload_timestamp": job["upload_timestamp"],
        "selected_sport": job["selected_sport"],
        "status": job["status"],
        "settings": job.get("settings") or {},
        "progress": job.get("progress") or {},
        "error_message": job.get("error_message"),
        "updated_at": job["updated_at"],
        "preview_url": f"/api/upload/{job['job_id']}/preview",
        "summary_meta": {
            "total_unique_players": summary.get("total_unique_players", 0),
            "frames_processed": results.get("frames_processed", 0),
            "avg_processing_fps": results.get("avg_processing_fps", 0.0),
        }
        if job["status"] == "completed"
        else None,
    }


def _stream_video_range(video_path: Path, mimetype: str = "video/mp4") -> Response:
    """Serve video file with HTTP 206 Partial Content byte-range support."""
    file_size = video_path.stat().st_size
    range_header = request.headers.get("Range")

    if not range_header:
        resp = send_file(video_path, mimetype=mimetype, conditional=True)
        resp.headers["Accept-Ranges"] = "bytes"
        return resp

    match = RANGE_HEADER_RE.match(range_header.strip())
    if not match:
        return Response(status=416)

    start_str, end_str = match.groups()
    start = int(start_str) if start_str else 0
    end = int(end_str) if end_str else file_size - 1
    if start >= file_size or end < start:
        resp = Response(status=416)
        resp.headers["Content-Range"] = f"bytes */{file_size}"
        return resp

    end = min(end, file_size - 1)
    chunk_len = end - start + 1

    def _generate():
        with video_path.open("rb") as fh:
            fh.seek(start)
            remaining = chunk_len
            while remaining > 0:
                buf = fh.read(min(262144, remaining))
                if not buf:
                    break
                remaining -= len(buf)
                yield buf

    resp = Response(_generate(), status=206, mimetype=mimetype, direct_passthrough=True)
    resp.headers["Content-Range"] = f"bytes {start}-{end}/{file_size}"
    resp.headers["Accept-Ranges"] = "bytes"
    resp.headers["Content-Length"] = str(chunk_len)
    return resp


def create_app(test_config: Optional[Dict[str, Any]] = None) -> Flask:
    """Create and configure the Flask web application."""
    app = Flask(
        __name__,
        static_folder=str(STATIC_DIR),
        static_url_path="/static",
    )

    uploads_dir = Path(
        (test_config or {}).get("UPLOADS_DIR", UPLOADS_DIR)
    )
    outputs_dir = Path(
        (test_config or {}).get("OUTPUTS_DIR", OUTPUTS_DIR)
    )
    db_path = Path(
        (test_config or {}).get("DATABASE_PATH", DATABASE_PATH)
    )
    max_upload = int(
        (test_config or {}).get("MAX_CONTENT_LENGTH", MAX_UPLOAD_BYTES)
    )

    uploads_dir.mkdir(parents=True, exist_ok=True)
    outputs_dir.mkdir(parents=True, exist_ok=True)
    app.config["MAX_CONTENT_LENGTH"] = max_upload
    app.config["UPLOADS_DIR"] = uploads_dir
    app.config["OUTPUTS_DIR"] = outputs_dir

    db = JobDatabase(db_path)
    job_manager = JobManager(db)
    app.extensions["db"] = db
    app.extensions["job_manager"] = job_manager

    @app.errorhandler(RequestEntityTooLarge)
    def handle_file_too_large(_err):
        max_mb = app.config["MAX_CONTENT_LENGTH"] // (1024 * 1024)
        return (
            jsonify(
                {"error": f"Uploaded file exceeds the {max_mb} MB size limit."}
            ),
            413,
        )

    @app.errorhandler(ValidationError)
    def handle_validation_error(err: ValidationError):
        return jsonify({"error": str(err)}), 400

    @app.route("/", methods=["GET"])
    def index():
        return send_from_directory(FRONTEND_DIR, "index.html")

    @app.route("/api/health", methods=["GET"])
    def health():
        return jsonify(
            {"status": "ok", "capabilities": get_runtime_capabilities()}
        )

    @app.route("/api/jobs", methods=["GET"])
    def list_jobs():
        jobs = [_serialize_job(j) for j in db.list_jobs(limit=100)]
        stats = db.get_dashboard_stats()
        return jsonify({"jobs": jobs, "stats": stats})

    @app.route("/api/upload", methods=["POST"])
    def upload_video():
        if "video" not in request.files:
            raise ValidationError("Missing 'video' file field in multipart upload.")

        file = request.files["video"]
        safe_name, fmt = validate_upload_filename(file.filename or "")

        job_id = uuid.uuid4().hex
        job_upload_dir = uploads_dir / job_id
        job_upload_dir.mkdir(parents=True, exist_ok=True)
        upload_path = job_upload_dir / safe_name

        try:
            file.save(str(upload_path))
            file_size = upload_path.stat().st_size
            video_info = inspect_video_file(upload_path)
        except Exception:
            shutil.rmtree(job_upload_dir, ignore_errors=True)
            raise

        job_output_dir = outputs_dir / job_id
        job = db.create_job(
            job_id=job_id,
            original_filename=file.filename or safe_name,
            stored_filename=safe_name,
            upload_path=str(upload_path),
            file_size=file_size,
            file_format=fmt,
            video_info=video_info,
            output_dir=str(job_output_dir),
            selected_sport="general",
        )
        return jsonify({"job": _serialize_job(job)}), 201

    @app.route("/api/upload/<job_id>/preview", methods=["GET"])
    def preview_uploaded_video(job_id: str):
        jid = validate_job_id(job_id)
        job = db.get_job(jid)
        if job is None:
            return jsonify({"error": "Job not found."}), 404

        upload_path = Path(job["upload_path"]).resolve()
        expected_root = uploads_dir.resolve()
        if not str(upload_path).startswith(str(expected_root)) or not upload_path.is_file():
            return jsonify({"error": "Uploaded video file is no longer available."}), 404

        mime, _ = mimetypes.guess_type(str(upload_path))
        return _stream_video_range(upload_path, mimetype=mime or "video/mp4")

    @app.route("/api/process", methods=["POST"])
    def start_processing():
        payload = request.get_json(silent=True)
        if payload is None:
            raise ValidationError("Request body must be valid JSON.")

        job_id, sport, settings = validate_processing_request(payload)
        job = db.get_job(job_id)
        if job is None:
            return jsonify({"error": "Job not found."}), 404

        if not Path(job["upload_path"]).is_file():
            return jsonify({"error": "Source video file is missing for this job."}), 404

        try:
            updated = job_manager.submit_job(job_id, sport=sport, settings=settings)
        except RuntimeError as exc:
            return jsonify({"error": str(exc)}), 409

        return jsonify({"job": _serialize_job(updated)}), 202

    @app.route("/api/status/<job_id>", methods=["GET"])
    def job_status(job_id: str):
        jid = validate_job_id(job_id)
        job = db.get_job(jid)
        if job is None:
            return jsonify({"error": "Job not found."}), 404
        return jsonify({"job": _serialize_job(job)})

    @app.route("/api/jobs/<job_id>/cancel", methods=["POST"])
    def cancel_job(job_id: str):
        jid = validate_job_id(job_id)
        job = job_manager.cancel_job(jid)
        if job is None:
            return jsonify({"error": "Job not found."}), 404
        return jsonify({"job": _serialize_job(job)})

    @app.route("/api/jobs/<job_id>", methods=["DELETE"])
    def delete_job(job_id: str):
        jid = validate_job_id(job_id)
        deleted = job_manager.delete_job_and_files(jid)
        if not deleted:
            return jsonify({"error": "Job not found."}), 404
        return jsonify({"deleted": True, "job_id": jid})

    @app.route("/api/results/<job_id>", methods=["GET"])
    def job_results(job_id: str):
        jid = validate_job_id(job_id)
        job = db.get_job(jid)
        if job is None:
            return jsonify({"error": "Job not found."}), 404

        if job["status"] != "completed":
            return (
                jsonify(
                    {
                        "error": f"Results unavailable while job status is '{job['status']}'.",
                        "status": job["status"],
                    }
                ),
                409,
            )

        results = dict(job.get("results") or {})
        out_dir = Path(job["output_dir"])
        summary = results.get("summary") or {}

        # Refresh artifact listing from disk in case files were inspected
        extras = build_analytics_extras(out_dir, summary)
        artifacts = extras["artifacts"]

        download_urls: Dict[str, Any] = {
            "video": f"/api/download/{jid}/{artifacts['video']}"
            if artifacts.get("video")
            else None,
            "csv": f"/api/download/{jid}/{artifacts['csv']}"
            if artifacts.get("csv")
            else None,
            "mot": f"/api/download/{jid}/{artifacts['mot']}"
            if artifacts.get("mot")
            else None,
            "json": f"/api/download/{jid}/{artifacts['json']}"
            if artifacts.get("json")
            else None,
            "heatmaps": [
                {
                    "filename": name,
                    "view_url": f"/api/heatmap/{jid}/{name}",
                    "download_url": f"/api/download/{jid}/{name}",
                }
                for name in artifacts.get("heatmaps", [])
            ],
        }

        return jsonify(
            {
                "job": _serialize_job(job),
                "frames_processed": results.get("frames_processed", 0),
                "avg_processing_fps": results.get("avg_processing_fps", 0.0),
                "total_detections": results.get(
                    "total_detections", extras["total_detections"]
                ),
                "summary": summary,
                "timeline": results.get("timeline") or extras["timeline"],
                "teams": results.get("teams") or extras["teams"],
                "video_url": f"/api/video/{jid}" if artifacts.get("video") else None,
                "downloads": download_urls,
            }
        )

    @app.route("/api/video/<job_id>", methods=["GET"])
    def stream_annotated_video(job_id: str):
        jid = validate_job_id(job_id)
        job = db.get_job(jid)
        if job is None:
            return jsonify({"error": "Job not found."}), 404

        try:
            video_path = resolve_safe_output_file(
                Path(job["output_dir"]), "annotated.mp4"
            )
        except FileNotFoundError:
            return jsonify({"error": "Annotated video not found."}), 404

        return _stream_video_range(video_path, mimetype="video/mp4")

    @app.route("/api/heatmap/<job_id>/<filename>", methods=["GET"])
    def serve_heatmap(job_id: str, filename: str):
        jid = validate_job_id(job_id)
        job = db.get_job(jid)
        if job is None:
            return jsonify({"error": "Job not found."}), 404

        if not filename.endswith(".png"):
            raise ValidationError("Heatmap endpoint only serves PNG images.")

        try:
            target = resolve_safe_output_file(Path(job["output_dir"]), filename)
        except FileNotFoundError:
            return jsonify({"error": "Heatmap image not found."}), 404

        return send_file(target, mimetype="image/png")

    @app.route("/api/download/<job_id>/<filename>", methods=["GET"])
    def download_artifact(job_id: str, filename: str):
        jid = validate_job_id(job_id)
        job = db.get_job(jid)
        if job is None:
            return jsonify({"error": "Job not found."}), 404

        try:
            target = resolve_safe_output_file(Path(job["output_dir"]), filename)
        except FileNotFoundError:
            return jsonify({"error": "Requested output file not found."}), 404

        return send_file(target, as_attachment=True, download_name=target.name)

    return app


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    flask_app = create_app()
    flask_app.run(host="127.0.0.1", port=5000, debug=False, threaded=True)
