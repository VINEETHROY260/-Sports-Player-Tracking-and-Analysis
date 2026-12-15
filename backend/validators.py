"""Input validation, OpenCV video probing, and path-traversal protection."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, Tuple

import cv2
import numpy as np
from werkzeug.utils import secure_filename

from .config import (
    ALLOWED_VIDEO_EXTENSIONS,
    SUPPORTED_MODELS,
    SUPPORTED_RESIZE_WIDTHS,
    SUPPORTED_SPORTS,
    get_runtime_capabilities,
)

JOB_ID_PATTERN = re.compile(r"^[a-f0-9]{12,64}$")
ALLOWED_DOWNLOAD_RE = re.compile(
    r"^(annotated\.mp4|tracks\.csv|tracks_mot\.txt|stats\.json|heatmap_all\.png|heatmap_\d+\.png)$"
)


class ValidationError(ValueError):
    """Raised when user input or file validation fails."""


def validate_job_id(job_id: str) -> str:
    """Validate job ID format to prevent path traversal."""
    cleaned = (job_id or "").strip().lower()
    if not JOB_ID_PATTERN.match(cleaned):
        raise ValidationError("Invalid job ID format.")
    return cleaned


def validate_upload_filename(raw_filename: str) -> Tuple[str, str]:
    """Sanitize uploaded filename and validate extension.

    Returns:
        `(safe_filename, extension_without_dot)`
    """
    if not raw_filename or not raw_filename.strip():
        raise ValidationError("No video file selected.")

    safe_name = secure_filename(raw_filename)
    if not safe_name:
        raise ValidationError("Invalid filename.")

    ext = Path(safe_name).suffix.lower()
    if ext not in ALLOWED_VIDEO_EXTENSIONS:
        allowed_str = ", ".join(sorted(e.lstrip(".").upper() for e in ALLOWED_VIDEO_EXTENSIONS))
        raise ValidationError(
            f"Unsupported video format '{ext or 'unknown'}'. Supported formats: {allowed_str}."
        )
    return safe_name, ext.lstrip(".")


def inspect_video_file(video_path: Path) -> Dict[str, Any]:
    """Verify the uploaded file is a decodable video and return metadata."""
    if not video_path.exists() or video_path.stat().st_size == 0:
        raise ValidationError("Uploaded file is empty.")

    cap = cv2.VideoCapture(str(video_path))
    try:
        if not cap.isOpened():
            raise ValidationError(
                "Uploaded file could not be opened as a valid video stream."
            )
        ok, frame = cap.read()
        if not ok or frame is None or frame.size == 0:
            raise ValidationError(
                "Uploaded video contains no readable frames or uses an unsupported codec."
            )
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or int(frame.shape[1])
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or int(frame.shape[0])
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        if not np.isfinite(fps) or fps <= 0.0 or fps > 240.0:
            fps = 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_frames < 0:
            total_frames = 0
        duration_sec = round(total_frames / fps, 2) if total_frames > 0 else None
        return {
            "width": width,
            "height": height,
            "fps": round(fps, 2),
            "total_frames": total_frames if total_frames > 0 else None,
            "duration_sec": duration_sec,
        }
    finally:
        cap.release()


def validate_processing_request(payload: Dict[str, Any]) -> Tuple[str, str, Dict[str, Any]]:
    """Validate `/api/process` JSON payload and normalize settings."""
    if not isinstance(payload, dict):
        raise ValidationError("Request body must be a JSON object.")

    job_id = validate_job_id(str(payload.get("job_id", "")))
    sport = str(payload.get("sport", "general")).strip().lower()
    if sport not in SUPPORTED_SPORTS:
        raise ValidationError(
            f"Unsupported sport '{sport}'. Allowed: {', '.join(SUPPORTED_SPORTS.keys())}."
        )

    raw_settings = payload.get("settings") or {}
    if not isinstance(raw_settings, dict):
        raise ValidationError("Settings must be a JSON object.")

    caps = get_runtime_capabilities()

    model_path = str(raw_settings.get("model_path", "yolo11m.pt")).strip()
    if model_path not in SUPPORTED_MODELS:
        raise ValidationError(f"Unsupported model '{model_path}'.")

    device = str(raw_settings.get("device", "auto")).strip().lower()
    if device not in {"auto", "cpu", "cuda", "mps"}:
        raise ValidationError(f"Unsupported device '{device}'.")
    if device == "cuda" and not caps["cuda_available"]:
        raise ValidationError(
            "CUDA GPU was selected, but no CUDA-enabled GPU is available on this server."
        )
    if device == "mps" and not caps["mps_available"]:
        raise ValidationError(
            "Apple MPS was selected, but MPS is not available on this server."
        )

    reid_enabled = bool(raw_settings.get("reid_enabled", True))
    cmc_enabled = bool(raw_settings.get("cmc_enabled", True))
    team_classification = bool(raw_settings.get("team_classification", False))

    num_teams = int(raw_settings.get("num_teams", 2))
    if num_teams not in (2, 3):
        raise ValidationError("num_teams must be 2 or 3.")

    try:
        conf_thresh = float(raw_settings.get("conf_thresh", 0.25))
    except (TypeError, ValueError) as exc:
        raise ValidationError("conf_thresh must be a number.") from exc
    if not (0.05 <= conf_thresh <= 0.85):
        raise ValidationError("conf_thresh must be between 0.05 and 0.85.")

    try:
        frame_skip = int(raw_settings.get("frame_skip", 1))
    except (TypeError, ValueError) as exc:
        raise ValidationError("frame_skip must be an integer.") from exc
    if not (1 <= frame_skip <= 15):
        raise ValidationError("frame_skip must be between 1 and 15.")

    raw_resize = raw_settings.get("resize_width")
    if raw_resize in (None, "", 0, "original"):
        resize_width = None
    else:
        try:
            resize_width = int(raw_resize)
        except (TypeError, ValueError) as exc:
            raise ValidationError("resize_width must be an integer or null.") from exc
        if resize_width not in SUPPORTED_RESIZE_WIDTHS:
            raise ValidationError(
                f"resize_width must be one of {SUPPORTED_RESIZE_WIDTHS} or null."
            )

    raw_max_frames = raw_settings.get("max_frames")
    if raw_max_frames in (None, "", 0):
        max_frames = None
    else:
        try:
            max_frames = int(raw_max_frames)
        except (TypeError, ValueError) as exc:
            raise ValidationError("max_frames must be an integer or null.") from exc
        if max_frames < 1 or max_frames > 100000:
            raise ValidationError("max_frames must be between 1 and 100000.")

    normalized_settings = {
        "model_path": model_path,
        "device": device,
        "reid_enabled": reid_enabled,
        "cmc_enabled": cmc_enabled,
        "team_classification": team_classification,
        "num_teams": num_teams,
        "conf_thresh": round(conf_thresh, 2),
        "frame_skip": frame_skip,
        "resize_width": resize_width,
        "max_frames": max_frames,
    }
    return job_id, sport, normalized_settings


def resolve_safe_output_file(job_output_dir: Path, filename: str) -> Path:
    """Resolve an output artifact path safely inside `job_output_dir`."""
    if not filename or Path(filename).name != filename:
        raise ValidationError("Invalid artifact filename.")
    if not ALLOWED_DOWNLOAD_RE.match(filename):
        raise ValidationError("Requested file is not an authorized tracking output.")

    base = job_output_dir.resolve()
    target = (base / filename).resolve()
    if target.parent != base:
        raise ValidationError("Path traversal attempt blocked.")
    if not target.is_file():
        raise FileNotFoundError(f"Output file '{filename}' does not exist.")
    return target
