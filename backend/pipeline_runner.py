"""Bridge between Flask job requests and the existing YOLO + ByteTrack + Re-ID pipeline."""

from __future__ import annotations

import copy
import logging
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import pandas as pd

from .config import DEFAULT_TRACKER_CONFIG, PROJECT_ROOT, SUPPORTED_SPORTS

# Ensure sports_tracker root is importable regardless of launch working directory
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from main import load_config, run_tracking  # noqa: E402

logger = logging.getLogger(__name__)


def build_pipeline_config(
    sport: str,
    settings: Dict[str, Any],
    output_dir: Path,
) -> Dict[str, Any]:
    """Build a tracker config dict using existing `config.yaml` and CLI semantics."""
    cfg = copy.deepcopy(load_config(str(DEFAULT_TRACKER_CONFIG)))

    # Resolve model weights locally if present in sports_tracker/
    model_name = settings["model_path"]
    local_model = PROJECT_ROOT / model_name
    cfg["detector"]["model_path"] = (
        str(local_model) if local_model.exists() else model_name
    )

    cfg["device"] = settings["device"]
    cfg["detector"]["conf_thresh"] = float(settings["conf_thresh"])
    cfg["reid"]["enabled"] = bool(settings["reid_enabled"])
    cfg["camera_motion"]["enabled"] = bool(settings["cmc_enabled"])

    cfg["team_classifier"]["enabled"] = bool(settings["team_classification"])
    cfg["team_classifier"]["num_teams"] = int(settings["num_teams"])

    cfg["video"]["frame_skip"] = int(settings["frame_skip"])
    cfg["video"]["resize_width"] = settings["resize_width"]
    cfg["video"]["max_frames"] = settings["max_frames"]
    # For deterministic non-blocking execution inside background worker
    cfg["video"]["threaded_reader"] = True

    sport_meta = SUPPORTED_SPORTS.get(sport, SUPPORTED_SPORTS["general"])
    cfg["analytics"]["field_preset"] = sport_meta["field_preset"]

    cfg["output"]["dir"] = str(output_dir)
    cfg["output"]["save_video"] = True
    cfg["output"]["save_csv"] = True
    cfg["output"]["save_mot"] = True
    cfg["output"]["save_json"] = True
    cfg["output"]["save_heatmaps"] = True

    return cfg


def transcode_for_browser(video_path: Path) -> bool:
    """Transcode OpenCV MP4 (`mp4v`) to H.264 (`avc1` + `faststart`) for HTML5 playback."""
    if not video_path.exists():
        return False

    try:
        import imageio_ffmpeg

        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as exc:
        logger.warning("Skipping H.264 transcoding (ffmpeg unavailable): %s", exc)
        return False

    tmp_out = video_path.with_name("annotated_h264.mp4")
    cmd = [
        ffmpeg_exe,
        "-y",
        "-i",
        str(video_path),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-preset",
        "veryfast",
        "-crf",
        "23",
        "-movflags",
        "+faststart",
        "-an",
        str(tmp_out),
    ]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=300,
            check=False,
        )
        if proc.returncode == 0 and tmp_out.exists() and tmp_out.stat().st_size > 0:
            tmp_out.replace(video_path)
            logger.info("Transcoded '%s' to browser-compatible H.264.", video_path)
            return True
        logger.warning(
            "ffmpeg H.264 transcoding failed (rc=%d): %s",
            proc.returncode,
            proc.stderr[-300:] if proc.stderr else "",
        )
        if tmp_out.exists():
            tmp_out.unlink(missing_ok=True)
        return False
    except Exception as exc:
        logger.warning("ffmpeg transcoding error: %s", exc)
        if tmp_out.exists():
            tmp_out.unlink(missing_ok=True)
        return False


def build_analytics_extras(
    output_dir: Path, summary: Dict[str, Any]
) -> Dict[str, Any]:
    """Compute real timeline & team aggregates from generated CSV/JSON files."""
    csv_path = output_dir / "tracks.csv"
    timeline: List[Dict[str, int]] = []
    total_detections = 0

    if csv_path.exists():
        try:
            df = pd.read_csv(csv_path)
            total_detections = int(len(df))
            if not df.empty:
                counts = df.groupby("frame")["id"].nunique().reset_index()
                # Downsample timeline cleanly to <= 120 points for fast UI charts
                step = max(1, len(counts) // 120)
                sampled = counts.iloc[::step]
                timeline = [
                    {"frame": int(r["frame"]), "active_players": int(r["id"])}
                    for _, r in sampled.iterrows()
                ]
        except Exception as exc:
            logger.warning("Failed to summarize tracks.csv timeline: %s", exc)

    players = list((summary.get("players") or {}).values())
    team_summary: Dict[str, Dict[str, Any]] = {}
    dist_key = f"distance_{summary.get('distance_unit', 'px')}"
    speed_unit_key = summary.get("speed_unit", "px/s").replace("/", "_per_")
    avg_speed_key = f"avg_speed_{speed_unit_key}"

    for p in players:
        tid = p.get("team_id")
        if tid is None:
            continue
        label = f"Team {int(tid) + 1}"
        entry = team_summary.setdefault(
            label,
            {"team_id": int(tid), "label": label, "player_count": 0, "total_distance": 0.0, "speeds": []},
        )
        entry["player_count"] += 1
        entry["total_distance"] += float(p.get(dist_key, 0.0))
        entry["speeds"].append(float(p.get(avg_speed_key, 0.0)))

    teams_list = []
    for label in sorted(team_summary.keys()):
        item = team_summary[label]
        avg_spd = (
            sum(item["speeds"]) / len(item["speeds"]) if item["speeds"] else 0.0
        )
        teams_list.append(
            {
                "team_id": item["team_id"],
                "label": item["label"],
                "player_count": item["player_count"],
                "total_distance": round(item["total_distance"], 2),
                "avg_speed": round(avg_spd, 2),
            }
        )

    # Collect authorized artifact filenames present on disk
    artifacts: Dict[str, Any] = {
        "video": "annotated.mp4" if (output_dir / "annotated.mp4").is_file() else None,
        "csv": "tracks.csv" if (output_dir / "tracks.csv").is_file() else None,
        "mot": "tracks_mot.txt" if (output_dir / "tracks_mot.txt").is_file() else None,
        "json": "stats.json" if (output_dir / "stats.json").is_file() else None,
        "heatmaps": [],
    }
    if (output_dir / "heatmap_all.png").is_file():
        artifacts["heatmaps"].append("heatmap_all.png")
    individual = sorted(
        [
            p.name
            for p in output_dir.glob("heatmap_*.png")
            if p.name != "heatmap_all.png"
        ],
        key=lambda n: int(n.split("_")[1].split(".")[0])
        if n.split("_")[1].split(".")[0].isdigit()
        else 999999,
    )
    artifacts["heatmaps"].extend(individual)

    return {
        "total_detections": total_detections,
        "timeline": timeline,
        "teams": teams_list,
        "artifacts": artifacts,
    }


def execute_tracking_job(
    source_path: Path,
    output_dir: Path,
    sport: str,
    settings: Dict[str, Any],
    cancel_event: threading.Event,
    on_progress: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> Dict[str, Any]:
    """Execute the real YOLO + ByteTrack + ResNet50 pipeline for one job."""
    output_dir.mkdir(parents=True, exist_ok=True)
    cfg = build_pipeline_config(sport=sport, settings=settings, output_dir=output_dir)

    last_emit = [0.0]

    def _metrics_cb(metrics: Dict[str, Any]) -> None:
        now = time.monotonic()
        total = metrics.get("total_frames")
        done = metrics.get("frames_processed", 0)
        # Throttle SQLite progress writes to ~4 Hz (plus final frame)
        if now - last_emit[0] < 0.25 and (not total or done < total):
            return
        last_emit[0] = now
        pct = round(min(95.0, 100.0 * done / total), 1) if total and total > 0 else 0.0
        if on_progress is not None:
            on_progress(
                {
                    "frames_processed": done,
                    "total_frames": total,
                    "percent": pct,
                    "processing_fps": metrics.get("processing_fps", 0.0),
                    "active_tracks": metrics.get("active_tracks", 0),
                    "unique_players": metrics.get("unique_players", 0),
                    "stage": "tracking",
                }
            )

    result = run_tracking(
        source=str(source_path),
        cfg=cfg,
        show=False,
        cancel_event=cancel_event,
        metrics_callback=_metrics_cb,
    )

    if result.get("cancelled"):
        return {
            "cancelled": True,
            "frames_processed": result.get("frames_processed", 0),
            "avg_processing_fps": result.get("avg_processing_fps", 0.0),
        }

    if on_progress is not None:
        on_progress(
            {
                "frames_processed": result.get("frames_processed", 0),
                "total_frames": result.get("frames_processed", 0),
                "percent": 97.0,
                "processing_fps": result.get("avg_processing_fps", 0.0),
                "active_tracks": 0,
                "unique_players": result.get("summary", {}).get(
                    "total_unique_players", 0
                ),
                "stage": "encoding_video",
            }
        )

    video_path = output_dir / "annotated.mp4"
    transcode_for_browser(video_path)

    summary = result.get("summary", {})
    extras = build_analytics_extras(output_dir, summary)

    return {
        "cancelled": False,
        "frames_processed": result.get("frames_processed", 0),
        "avg_processing_fps": result.get("avg_processing_fps", 0.0),
        "summary": summary,
        "total_detections": extras["total_detections"],
        "timeline": extras["timeline"],
        "teams": extras["teams"],
        "artifacts": extras["artifacts"],
    }
