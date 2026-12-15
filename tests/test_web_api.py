"""Integration tests for the Flask Web API, SQLite persistence, and real tracking pipeline."""

from __future__ import annotations

import io
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app import create_app


@pytest.fixture()
def web_client(tmp_path: Path):
    """Create an isolated Flask test client with temporary uploads, outputs, and SQLite DB."""
    app = create_app(
        {
            "UPLOADS_DIR": tmp_path / "uploads",
            "OUTPUTS_DIR": tmp_path / "outputs",
            "DATABASE_PATH": tmp_path / "database" / "test_jobs.db",
            "MAX_CONTENT_LENGTH": 50 * 1024 * 1024,
        }
    )
    app.config["TESTING"] = True
    try:
        with app.test_client() as client:
            yield client, app
    finally:
        app.extensions["job_manager"].shutdown()


def _make_test_mp4(dest: Path, num_frames: int = 10) -> Path:
    """Create a real playable MP4 test video (using sample sports clip if present)."""
    sample = PROJECT_ROOT / "video" / "15304812_1080_1920_60fps.mp4"
    if sample.exists():
        cap = cv2.VideoCapture(str(sample))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total > 120:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 100)
        ok, first = cap.read()
        if ok and first is not None:
            h, w = first.shape[:2]
            scale = 720.0 / float(max(w, 1))
            out_w = max(2, int(round(w * scale)) // 2 * 2)
            out_h = max(2, int(round(h * scale)) // 2 * 2)
            writer = cv2.VideoWriter(
                str(dest), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (out_w, out_h)
            )
            writer.write(cv2.resize(first, (out_w, out_h)))
            written = 1
            while written < num_frames:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                writer.write(cv2.resize(frame, (out_w, out_h)))
                written += 1
            writer.release()
            cap.release()
            if written > 0:
                return dest
        cap.release()

    writer = cv2.VideoWriter(
        str(dest), cv2.VideoWriter_fourcc(*"mp4v"), 15.0, (480, 270)
    )
    try:
        for i in range(num_frames):
            frame = np.full((270, 480, 3), (38, 110, 45), dtype=np.uint8)
            x = 80 + i * 18
            cv2.rectangle(frame, (x, 90), (x + 36, 210), (240, 240, 240), -1)
            writer.write(frame)
    finally:
        writer.release()
    return dest


def test_health_and_frontend_serve(web_client) -> None:
    client, _ = web_client
    home_resp = client.get("/")
    assert home_resp.status_code == 200
    assert b"Sports Person Tracking" in home_resp.data

    health = client.get("/api/health")
    assert health.status_code == 200
    payload = health.get_json()
    assert payload["status"] == "ok"
    assert "cuda_available" in payload["capabilities"]


def test_upload_rejects_unsupported_and_corrupt_files(web_client) -> None:
    client, _ = web_client

    # Unsupported extension
    bad_ext = client.post(
        "/api/upload",
        data={"video": (io.BytesIO(b"hello"), "notes.txt")},
        content_type="multipart/form-data",
    )
    assert bad_ext.status_code == 400
    assert "Unsupported video format" in bad_ext.get_json()["error"]

    # Fake mp4 content
    fake_mp4 = client.post(
        "/api/upload",
        data={"video": (io.BytesIO(b"not really a video"), "fake.mp4")},
        content_type="multipart/form-data",
    )
    assert fake_mp4.status_code == 400


def test_authorized_route_security_and_error_handling(web_client) -> None:
    client, _ = web_client
    # Invalid job ID format blocked
    assert client.get("/api/status/../../etc/passwd").status_code in (400, 404)
    assert client.get("/api/status/invalid_id!").status_code == 400
    # Valid hex format but nonexistent
    assert client.get("/api/status/abcdef123456").status_code == 404
    # Unauthorized download filename rejected
    assert client.get("/api/download/abcdef123456/app.py").status_code in (400, 404)


def test_end_to_end_upload_process_results_and_downloads(web_client, tmp_path: Path) -> None:
    client, _ = web_client
    mp4_path = _make_test_mp4(tmp_path / "clip.mp4", num_frames=10)

    with mp4_path.open("rb") as fh:
        up_resp = client.post(
            "/api/upload",
            data={"video": (fh, "clip.mp4")},
            content_type="multipart/form-data",
        )
    assert up_resp.status_code == 201
    up_data = up_resp.get_json()
    job_id = up_data["job"]["job_id"]
    assert up_data["job"]["file_format"] == "mp4"
    # Raw filesystem paths must never leak in API responses
    assert "upload_path" not in up_data["job"]
    assert "output_dir" not in up_data["job"]

    # Preview endpoint works
    prev_resp = client.get(f"/api/upload/{job_id}/preview")
    assert prev_resp.status_code == 200

    # Results unavailable before processing
    early_res = client.get(f"/api/results/{job_id}")
    assert early_res.status_code == 409

    # Trigger real YOLO11 + ByteTrack + Re-ID pipeline
    proc_resp = client.post(
        "/api/process",
        json={
            "job_id": job_id,
            "sport": "cricket",
            "settings": {
                "model_path": "yolo11m.pt",
                "device": "cpu",
                "reid_enabled": True,
                "cmc_enabled": True,
                "team_classification": False,
                "num_teams": 2,
                "conf_thresh": 0.25,
                "frame_skip": 1,
                "resize_width": 640,
                "max_frames": 10,
            },
        },
    )
    assert proc_resp.status_code == 202

    # Poll until completed (up to 90s on CPU)
    final_status = None
    deadline = time.monotonic() + 90.0
    while time.monotonic() < deadline:
        st_resp = client.get(f"/api/status/{job_id}")
        assert st_resp.status_code == 200
        job_snap = st_resp.get_json()["job"]
        final_status = job_snap["status"]
        if final_status in ("completed", "failed", "cancelled"):
            break
        time.sleep(0.5)

    assert final_status == "completed", f"Job ended with status={final_status}: {job_snap}"

    # Verify results payload
    res_resp = client.get(f"/api/results/{job_id}")
    assert res_resp.status_code == 200
    res_data = res_resp.get_json()
    assert res_data["frames_processed"] == 10
    assert res_data["downloads"]["video"] is not None
    assert res_data["downloads"]["csv"] is not None
    assert res_data["downloads"]["mot"] is not None
    assert res_data["downloads"]["json"] is not None

    # Verify annotated video playback + HTTP Range request
    vid_range = client.get(
        f"/api/video/{job_id}", headers={"Range": "bytes=0-1023"}
    )
    assert vid_range.status_code == 206
    assert "Content-Range" in vid_range.headers
    assert len(vid_range.data) > 0

    # Verify downloads
    for fname in ("annotated.mp4", "tracks.csv", "tracks_mot.txt", "stats.json"):
        dl_resp = client.get(f"/api/download/{job_id}/{fname}")
        assert dl_resp.status_code == 200
        if fname != "tracks_mot.txt":
            assert len(dl_resp.data) > 0

    # Verify unauthorized filename inside valid completed job is blocked
    bad_dl = client.get(f"/api/download/{job_id}/../config.yaml")
    assert bad_dl.status_code in (400, 404)

    # Verify job listing & delete cleanup
    jobs_list = client.get("/api/jobs").get_json()
    assert any(j["job_id"] == job_id for j in jobs_list["jobs"])

    del_resp = client.delete(f"/api/jobs/{job_id}")
    assert del_resp.status_code == 200
    assert client.get(f"/api/status/{job_id}").status_code == 404
