"""Backend configuration constants and runtime hardware capability detection."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Tuple

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TRACKER_CONFIG = PROJECT_ROOT / "config.yaml"
UPLOADS_DIR = PROJECT_ROOT / "uploads"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
DATABASE_PATH = PROJECT_ROOT / "database" / "jobs.db"
FRONTEND_DIR = PROJECT_ROOT / "frontend"
STATIC_DIR = PROJECT_ROOT / "static"

ALLOWED_VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
MAX_UPLOAD_BYTES = 500 * 1024 * 1024  # 500 MB

SUPPORTED_SPORTS: Dict[str, Dict[str, Any]] = {
    "cricket": {
        "label": "Cricket",
        "field_preset": "cricket",
        "notes": "Tracks batters, bowlers, fielders, and umpires; supports pitch preset metadata.",
    },
    "football": {
        "label": "Football / Soccer",
        "field_preset": "football",
        "notes": "Optimized for wide pitch views with camera motion compensation and team clustering.",
    },
    "basketball": {
        "label": "Basketball",
        "field_preset": "basketball",
        "notes": "Tracks fast court cuts, player trails, and team/referee jersey clusters.",
    },
    "tennis": {
        "label": "Tennis",
        "field_preset": "tennis",
        "notes": "Tracks singles/doubles players and movement heatmaps on court.",
    },
    "kabaddi": {
        "label": "Kabaddi",
        "field_preset": "kabaddi",
        "notes": "Tracks raiders and defenders through close-contact occlusions via Re-ID.",
    },
    "general": {
        "label": "General Sports",
        "field_preset": None,
        "notes": "General person detection, tracking, trails, and pixel-space analytics.",
    },
}

SUPPORTED_MODELS: Tuple[str, ...] = (
    "yolo11n.pt",
    "yolo11s.pt",
    "yolo11m.pt",
    "yolo11l.pt",
    "yolo11x.pt",
    "yolov8n.pt",
    "yolov8s.pt",
    "yolov8m.pt",
)

SUPPORTED_RESIZE_WIDTHS: Tuple[int, ...] = (640, 960, 1280, 1920)


def get_runtime_capabilities() -> Dict[str, Any]:
    """Inspect real hardware & local model availability."""
    cuda_available = bool(torch.cuda.is_available())
    mps_available = bool(
        hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    )
    if cuda_available:
        default_device = "cuda"
        cuda_name = torch.cuda.get_device_name(0)
    elif mps_available:
        default_device = "mps"
        cuda_name = None
    else:
        default_device = "cpu"
        cuda_name = None

    available_devices = ["auto", "cpu"]
    if cuda_available:
        available_devices.append("cuda")
    if mps_available:
        available_devices.append("mps")

    local_models = [
        m for m in SUPPORTED_MODELS if (PROJECT_ROOT / m).exists()
    ]

    return {
        "cuda_available": cuda_available,
        "cuda_device_name": cuda_name,
        "mps_available": mps_available,
        "default_device": default_device,
        "available_devices": available_devices,
        "supported_extensions": sorted(ALLOWED_VIDEO_EXTENSIONS),
        "max_upload_mb": MAX_UPLOAD_BYTES // (1024 * 1024),
        "sports": SUPPORTED_SPORTS,
        "models": list(SUPPORTED_MODELS),
        "local_models": local_models,
        "resize_widths": list(SUPPORTED_RESIZE_WIDTHS),
    }
