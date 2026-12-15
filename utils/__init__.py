"""Utilities for video I/O, visualization, and structured data export."""

from __future__ import annotations

import importlib
from typing import Any

_EXPORTS = {
    "FrameRecord": ".export",
    "export_csv": ".export",
    "export_mot": ".export",
    "export_stats_json": ".export",
    "VideoMetadata": ".video_io",
    "VideoReader": ".video_io",
    "VideoWriter": ".video_io",
    "detect_source_type": ".video_io",
    "Visualizer": ".visualize",
}

__all__ = list(_EXPORTS.keys())


def __getattr__(name: str) -> Any:
    if name in _EXPORTS:
        module = importlib.import_module(_EXPORTS[name], __name__)
        return getattr(module, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
