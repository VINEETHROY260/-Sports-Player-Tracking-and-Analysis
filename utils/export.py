"""Structured export helpers for CSV, MOTChallenge TXT, and JSON analytics."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class FrameRecord:
    """Single tracked detection row for tabular export."""

    frame: int
    track_id: int
    x1: float
    y1: float
    x2: float
    y2: float
    conf: float
    team: Optional[int] = None


def export_csv(records: Iterable[FrameRecord], output_path: Path) -> Path:
    """Save tracked boxes as `tracks.csv` (`frame,id,x1,y1,x2,y2,conf,team`)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rows = [
        {
            "frame": r.frame,
            "id": r.track_id,
            "x1": round(float(r.x1), 2),
            "y1": round(float(r.y1), 2),
            "x2": round(float(r.x2), 2),
            "y2": round(float(r.y2), 2),
            "conf": round(float(r.conf), 4),
            "team": -1 if r.team is None else int(r.team),
        }
        for r in records
    ]
    columns = ["frame", "id", "x1", "y1", "x2", "y2", "conf", "team"]
    df = pd.DataFrame(rows, columns=columns)
    df.to_csv(output_path, index=False)
    logger.info("Saved CSV tracks (%d rows) to '%s'", len(df), output_path)
    return output_path


def export_mot(
    records: Iterable[FrameRecord],
    output_path: Path,
    one_indexed_frames: bool = True,
) -> Path:
    """Save tracked boxes in MOTChallenge format:

    `frame,id,bb_left,bb_top,bb_width,bb_height,conf,-1,-1,-1`
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    offset = 1 if one_indexed_frames else 0
    lines = []
    for r in records:
        w = max(0.0, float(r.x2) - float(r.x1))
        h = max(0.0, float(r.y2) - float(r.y1))
        lines.append(
            f"{r.frame + offset},{r.track_id},{r.x1:.2f},{r.y1:.2f},"
            f"{w:.2f},{h:.2f},{r.conf:.4f},-1,-1,-1\n"
        )
    output_path.write_text("".join(lines), encoding="utf-8")
    logger.info("Saved MOTChallenge tracks (%d rows) to '%s'", len(lines), output_path)
    return output_path


def export_stats_json(stats: Dict[str, Any], output_path: Path) -> Path:
    """Save structured analytics summary to JSON."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as fh:
        json.dump(stats, fh, indent=2)
    logger.info("Saved analytics JSON to '%s'", output_path)
    return output_path
