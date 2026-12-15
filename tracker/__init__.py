"""Sports tracker core modules."""

from __future__ import annotations

import importlib
from typing import Any

_EXPORTS = {
    "SportsAnalytics": ".analytics",
    "CameraMotionCompensator": ".camera_motion",
    "DetectionResult": ".detector",
    "PersonDetector": ".detector",
    "select_device": ".detector",
    "BoxKalmanFilter": ".kalman",
    "xyxy_to_z": ".kalman",
    "z_to_xyxy": ".kalman",
    "ReIDExtractor": ".reid",
    "build_resnet50_backbone": ".reid",
    "TeamClassifier": ".team_classifier",
    "Track": ".track",
    "TrackState": ".track",
    "SportsTracker": ".tracker",
}

__all__ = list(_EXPORTS.keys())


def __getattr__(name: str) -> Any:
    if name in _EXPORTS:
        module = importlib.import_module(_EXPORTS[name], __name__)
        return getattr(module, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
