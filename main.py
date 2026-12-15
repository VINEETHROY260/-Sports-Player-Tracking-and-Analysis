"""CLI entry point and end-to-end pipeline runner for Sports Person Tracking System."""

from __future__ import annotations

import argparse
import copy
import json
import logging
import random
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import cv2
import numpy as np
import torch
import yaml
from tqdm import tqdm

from tracker.analytics import SportsAnalytics
from tracker.camera_motion import CameraMotionCompensator
from tracker.detector import PersonDetector
from tracker.kalman import BoxKalmanFilter
from tracker.reid import ReIDExtractor
from tracker.team_classifier import TeamClassifier
from tracker.tracker import SportsTracker
from utils.export import FrameRecord, export_csv, export_mot, export_stats_json
from utils.video_io import VideoReader, VideoWriter
from utils.visualize import Visualizer

logger = logging.getLogger("sports_tracker")


def set_seed(seed: int) -> None:
    """Set random seeds for reproducible detection, clustering, and tracking."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def setup_logging(level_name: str = "INFO") -> None:
    """Configure root logging with timestamps and levels."""
    level = getattr(logging, level_name.upper(), logging.INFO)
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
        force=True,
    )


def load_config(config_path: Optional[str]) -> Dict[str, Any]:
    """Load YAML configuration file."""
    path = Path(config_path) if config_path else Path(__file__).parent / "config.yaml"
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    if not isinstance(cfg, dict):
        raise ValueError(f"Invalid YAML config structure in {path}")
    return cfg


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Sports Person Tracking System (YOLO + ByteTrack + ResNet50 Re-ID + CMC)"
    )
    parser.add_argument(
        "--source",
        type=str,
        required=True,
        help="Input: video file, webcam index (e.g. 0), RTSP/HTTP URL, image folder, or YouTube URL.",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=str(Path(__file__).parent / "config.yaml"),
        help="Path to YAML configuration file.",
    )
    parser.add_argument("--model", type=str, default=None, help="YOLO weights (e.g. yolo11m.pt).")
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        choices=["auto", "cuda", "mps", "cpu"],
        help="Compute device.",
    )
    parser.add_argument(
        "--teams",
        type=int,
        default=None,
        choices=[2, 3],
        help="Enable jersey team clustering (2 teams, or 3 for 2 teams + referee).",
    )
    parser.add_argument("--output-dir", type=str, default=None, help="Directory for output artifacts.")
    parser.add_argument("--show", action="store_true", help="Display annotated output live.")
    parser.add_argument(
        "--save",
        dest="save",
        action="store_true",
        default=None,
        help="Save annotated video, CSV, MOT, JSON, and heatmaps.",
    )
    parser.add_argument(
        "--no-save",
        dest="save",
        action="store_false",
        help="Disable saving output files.",
    )
    parser.add_argument("--no-reid", action="store_true", help="Disable ResNet50 Re-ID.")
    parser.add_argument("--no-cmc", action="store_true", help="Disable camera motion compensation.")
    parser.add_argument("--frame-skip", type=int, default=None, help="Process every N-th frame.")
    parser.add_argument("--max-frames", type=int, default=None, help="Maximum frames to process.")
    parser.add_argument("--resize-width", type=int, default=None, help="Resize frames to width.")
    parser.add_argument("--conf", type=float, default=None, help="Detector base confidence threshold.")
    parser.add_argument(
        "--field-preset",
        type=str,
        default=None,
        choices=["football", "soccer", "basketball", "tennis", "kabaddi", "cricket"],
        help="Field dimensions preset for calibrated metrics.",
    )
    parser.add_argument(
        "--homography-src",
        type=str,
        default=None,
        help="JSON list of 4 field corner pixel points: '[[x1,y1],[x2,y2],[x3,y3],[x4,y4]]'.",
    )
    parser.add_argument("--minimap", action="store_true", help="Overlay 2D tactical minimap.")
    parser.add_argument("--seed", type=int, default=None, help="Random seed.")
    parser.add_argument(
        "--log-level",
        type=str,
        default=None,
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging verbosity.",
    )
    return parser.parse_args(argv)


def apply_cli_overrides(cfg: Dict[str, Any], args: argparse.Namespace) -> Dict[str, Any]:
    """Merge CLI flags over YAML defaults."""
    out = copy.deepcopy(cfg)
    if args.seed is not None:
        out["seed"] = args.seed
    if args.log_level is not None:
        out["logging"]["level"] = args.log_level
    if args.device is not None:
        out["device"] = args.device
    if args.model is not None:
        out["detector"]["model_path"] = args.model
    if args.conf is not None:
        out["detector"]["conf_thresh"] = args.conf
    if args.frame_skip is not None:
        out["video"]["frame_skip"] = max(1, args.frame_skip)
    if args.max_frames is not None:
        out["video"]["max_frames"] = args.max_frames
    if args.resize_width is not None:
        out["video"]["resize_width"] = args.resize_width
    if args.no_reid:
        out["reid"]["enabled"] = False
    if args.no_cmc:
        out["camera_motion"]["enabled"] = False
    if args.teams is not None:
        out["team_classifier"]["enabled"] = True
        out["team_classifier"]["num_teams"] = args.teams
    if args.field_preset is not None:
        out["analytics"]["field_preset"] = args.field_preset
    if args.homography_src is not None:
        out["analytics"]["src_points"] = json.loads(args.homography_src)
    if args.minimap:
        out["analytics"]["minimap"]["enabled"] = True
    if args.output_dir is not None:
        out["output"]["dir"] = args.output_dir
    if args.save is not None:
        flag = bool(args.save)
        out["output"]["save_video"] = flag
        out["output"]["save_csv"] = flag
        out["output"]["save_mot"] = flag
        out["output"]["save_json"] = flag
        out["output"]["save_heatmaps"] = flag
    return out


def run_tracking(
    source: str,
    cfg: Dict[str, Any],
    show: bool = False,
    progress_callback: Optional[Callable[[int, Optional[int], np.ndarray], None]] = None,
    cancel_event: Optional[threading.Event] = None,
    metrics_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> Dict[str, Any]:
    """Run the full detection, Re-ID, tracking, team clustering, and analytics pipeline."""
    set_seed(int(cfg.get("seed", 42)))
    device_pref = str(cfg.get("device", "auto"))
    use_fp16 = bool(cfg.get("fp16", True))

    det_cfg = cfg["detector"]
    detector = PersonDetector(
        model_path=det_cfg["model_path"],
        device=device_pref,
        fp16=use_fp16,
        conf_thresh=det_cfg["conf_thresh"],
        iou_thresh=det_cfg["iou_thresh"],
        imgsz=det_cfg["imgsz"],
        classes=det_cfg.get("classes", [0]),
        min_box_width=det_cfg["min_box_width"],
        min_box_height=det_cfg["min_box_height"],
        max_box_area_ratio=det_cfg["max_box_area_ratio"],
        min_aspect_ratio=det_cfg["min_aspect_ratio"],
        max_aspect_ratio=det_cfg["max_aspect_ratio"],
        roi_polygon=det_cfg.get("roi_polygon"),
    )
    detector.warmup()

    reid_cfg = cfg["reid"]
    reid_extractor: Optional[ReIDExtractor] = None
    if reid_cfg.get("enabled", True):
        reid_extractor = ReIDExtractor(
            device=device_pref,
            fp16=use_fp16,
            pretrained=reid_cfg.get("pretrained", True),
            weights_path=reid_cfg.get("weights_path"),
            input_size=tuple(reid_cfg.get("input_size", [256, 128])),
            batch_size=reid_cfg.get("batch_size", 32),
        )

    cmc_cfg = cfg["camera_motion"]
    cmc: Optional[CameraMotionCompensator] = None
    if cmc_cfg.get("enabled", True):
        cmc = CameraMotionCompensator(
            enabled=True,
            method=cmc_cfg.get("method", "orb"),
            downscale=cmc_cfg.get("downscale", 0.5),
            max_features=cmc_cfg.get("max_features", 500),
            ransac_reproj_thresh=cmc_cfg.get("ransac_reproj_thresh", 3.0),
            ecc_iterations=cmc_cfg.get("ecc_iterations", 30),
            ecc_eps=cmc_cfg.get("ecc_eps", 1e-4),
            mask_detections=cmc_cfg.get("mask_detections", True),
        )

    kalman_cfg = cfg["kalman"]
    kf = BoxKalmanFilter(
        std_weight_position=kalman_cfg.get("std_weight_position", 0.05),
        std_weight_velocity=kalman_cfg.get("std_weight_velocity", 0.00625),
    )

    trk_cfg = cfg["tracker"]
    vis_cfg = cfg["visualization"]
    tracker = SportsTracker(
        reid_extractor=reid_extractor,
        cmc=cmc,
        kalman_filter=kf,
        high_conf_thresh=trk_cfg.get("high_conf_thresh", 0.50),
        low_conf_thresh=trk_cfg.get("low_conf_thresh", 0.15),
        max_age=trk_cfg.get("max_age", 60),
        min_hits=trk_cfg.get("min_hits", 3),
        iou_weight=trk_cfg.get("iou_weight", 0.50),
        appearance_weight=trk_cfg.get("appearance_weight", 0.50),
        stage1_cost_thresh=trk_cfg.get("stage1_cost_thresh", 0.70),
        stage2_iou_thresh=trk_cfg.get("stage2_iou_thresh", 0.30),
        lost_reid_thresh=trk_cfg.get("lost_reid_thresh", 0.35),
        gating_iou_thresh=trk_cfg.get("gating_iou_thresh", 0.10),
        gallery_size=reid_cfg.get("gallery_size", 30),
        ema_alpha=reid_cfg.get("ema_alpha", 0.90),
        min_conf_for_update=reid_cfg.get("min_conf_for_update", 0.50),
        max_occlusion_iou=reid_cfg.get("max_occlusion_iou", 0.45),
        trail_length=vis_cfg.get("trail_length", 30),
        scene_cut_detection=trk_cfg.get("scene_cut_detection", True),
        scene_cut_hist_thresh=trk_cfg.get("scene_cut_hist_thresh", 0.55),
        scene_cut_mode=trk_cfg.get("scene_cut_mode", "soft"),
    )

    team_cfg = cfg["team_classifier"]
    team_classifier = TeamClassifier(
        enabled=team_cfg.get("enabled", False),
        num_teams=team_cfg.get("num_teams", 2),
        color_space=team_cfg.get("color_space", "lab"),
        torso_y_range=team_cfg.get("torso_y_range", [0.20, 0.55]),
        torso_x_range=team_cfg.get("torso_x_range", [0.25, 0.75]),
        fit_warmup_frames=team_cfg.get("fit_warmup_frames", 15),
        refit_interval=team_cfg.get("refit_interval", 60),
        min_samples_to_fit=team_cfg.get("min_samples_to_fit", 10),
        seed=int(cfg.get("seed", 42)),
    )

    vid_cfg = cfg["video"]
    out_cfg = cfg["output"]
    out_dir = Path(out_cfg["dir"])

    records: List[FrameRecord] = []
    writer: Optional[VideoWriter] = None
    analytics: Optional[SportsAnalytics] = None
    artifacts: Dict[str, str] = {}

    with VideoReader(
        source=source,
        frame_skip=vid_cfg.get("frame_skip", 1),
        threaded=vid_cfg.get("threaded_reader", True),
        queue_size=vid_cfg.get("queue_size", 32),
        resize_width=vid_cfg.get("resize_width"),
        max_frames=vid_cfg.get("max_frames"),
    ) as reader:
        meta = reader.metadata
        logger.info(
            "Opened %s source '%s': %dx%d @ %.2f eff. FPS (total=%s)",
            meta.source_type,
            source,
            meta.width,
            meta.height,
            meta.fps,
            meta.total_frames if meta.total_frames is not None else "live",
        )

        ana_cfg = cfg["analytics"]
        analytics = SportsAnalytics(
            fps=meta.fps,
            frame_size=(meta.height, meta.width),
            field_preset=ana_cfg.get("field_preset"),
            src_points=ana_cfg.get("src_points"),
            dst_points=ana_cfg.get("dst_points"),
            min_speed_ms=ana_cfg.get("min_speed_ms", 0.20),
            max_human_speed_ms=ana_cfg.get("max_human_speed_ms", 12.5),
            heatmap_sigma=ana_cfg.get("heatmap_sigma", 15.0),
            heatmap_resolution=tuple(ana_cfg.get("heatmap_resolution", [360, 640])),
        )
        speed_unit = "km/h" if analytics.is_calibrated else "px/s"
        roi_poly = detector.get_roi_pixel_polygon((meta.height, meta.width))

        visualizer = Visualizer(
            box_thickness=vis_cfg.get("box_thickness", 2),
            font_scale=vis_cfg.get("font_scale", 0.55),
            show_conf=vis_cfg.get("show_conf", True),
            show_team=vis_cfg.get("show_team", True),
            show_speed=vis_cfg.get("show_speed", True),
            show_fps=vis_cfg.get("show_fps", True),
            show_trails=vis_cfg.get("show_trails", True),
            show_roi=vis_cfg.get("show_roi", True),
        )

        if out_cfg.get("save_video", True):
            video_path = out_dir / "annotated.mp4"
            writer = VideoWriter(
                output_path=video_path,
                fps=meta.fps,
                frame_size=(meta.width, meta.height),
                codec=out_cfg.get("video_codec", "mp4v"),
            )
            artifacts["video"] = str(video_path)

        total_expected = (
            ((meta.total_frames + reader.frame_skip - 1) // reader.frame_skip)
            if meta.total_frames is not None
            else None
        )
        if vid_cfg.get("max_frames") and total_expected is not None:
            total_expected = min(total_expected, int(vid_cfg["max_frames"]))

        pbar = tqdm(total=total_expected, desc="Tracking", unit="frame")
        fps_ema = 0.0
        processed_count = 0
        cancelled = False

        try:
            for frame_idx, frame in reader:
                if cancel_event is not None and cancel_event.is_set():
                    cancelled = True
                    logger.info("Tracking cancelled at frame %d.", frame_idx)
                    break

                t0 = time.perf_counter()

                det_res = detector.detect(frame)
                tracks = tracker.update(frame, det_res.boxes, det_res.scores)

                team_colors = None
                if team_classifier.enabled:
                    team_classifier.update_and_predict(frame, tracks)
                    team_colors = {
                        tid: team_classifier.get_team_color(tid)
                        for tid in range(team_classifier.num_teams)
                    }

                speeds = analytics.update(frame_idx, tracks)

                for trk in tracks:
                    x1, y1, x2, y2 = trk.bbox
                    records.append(
                        FrameRecord(
                            frame=frame_idx,
                            track_id=trk.track_id,
                            x1=float(x1),
                            y1=float(y1),
                            x2=float(x2),
                            y2=float(y2),
                            conf=trk.conf,
                            team=trk.team_id,
                        )
                    )

                elapsed = max(time.perf_counter() - t0, 1e-6)
                inst_fps = 1.0 / elapsed
                fps_ema = inst_fps if fps_ema == 0.0 else 0.9 * fps_ema + 0.1 * inst_fps

                minimap_img = None
                minimap_cfg = ana_cfg.get("minimap", {})
                if minimap_cfg.get("enabled", False):
                    minimap_img = analytics.render_minimap(
                        tracks,
                        width=int(minimap_cfg.get("width", 360)),
                        height=int(minimap_cfg.get("height", 220)),
                        team_colors=team_colors,
                    )

                annotated = visualizer.draw(
                    frame_bgr=frame,
                    tracks=tracks,
                    fps=fps_ema,
                    speeds=speeds,
                    speed_unit=speed_unit,
                    team_colors=team_colors,
                    roi_polygon=roi_poly,
                    minimap_img=minimap_img,
                )

                if writer is not None:
                    writer.write(annotated)

                processed_count += 1
                pbar.update(1)
                pbar.set_postfix(fps=f"{fps_ema:.1f}", tracks=len(tracks))

                if progress_callback is not None:
                    progress_callback(processed_count, total_expected, annotated)

                if metrics_callback is not None:
                    metrics_callback(
                        {
                            "frames_processed": processed_count,
                            "total_frames": total_expected,
                            "processing_fps": round(fps_ema, 2),
                            "active_tracks": len(tracks),
                            "unique_players": len(analytics._players) if analytics else 0,
                        }
                    )

                if show:
                    cv2.imshow("Sports Person Tracking System", annotated)
                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord("q"), 27):
                        logger.info("Stopped by user keypress.")
                        break
        except KeyboardInterrupt:
            logger.warning("Interrupted by user; flushing saved outputs.")
        finally:
            pbar.close()
            if writer is not None:
                writer.release()
            if show:
                cv2.destroyAllWindows()

    summary = analytics.get_summary() if analytics is not None else {}

    if out_cfg.get("save_csv", True):
        csv_path = export_csv(records, out_dir / "tracks.csv")
        artifacts["csv"] = str(csv_path)

    if out_cfg.get("save_mot", True):
        mot_path = export_mot(records, out_dir / "tracks_mot.txt")
        artifacts["mot"] = str(mot_path)

    if out_cfg.get("save_json", True):
        json_path = export_stats_json(summary, out_dir / "stats.json")
        artifacts["json"] = str(json_path)

    if out_cfg.get("save_heatmaps", True) and analytics is not None:
        hm_paths = analytics.save_heatmaps(
            out_dir, max_individual=int(out_cfg.get("max_individual_heatmaps", 50))
        )
        artifacts["heatmaps"] = [str(p) for p in hm_paths]

    return {
        "summary": summary,
        "artifacts": artifacts,
        "frames_processed": processed_count,
        "avg_processing_fps": round(fps_ema, 2),
        "cancelled": cancelled,
    }


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    cfg = load_config(args.config)
    cfg = apply_cli_overrides(cfg, args)
    setup_logging(cfg.get("logging", {}).get("level", "INFO"))

    try:
        result = run_tracking(source=args.source, cfg=cfg, show=args.show)
        logger.info(
            "Done! Processed %d frames, tracked %d unique players.",
            result["frames_processed"],
            result["summary"].get("total_unique_players", 0),
        )
        return 0
    except Exception as exc:
        logger.error("Tracking pipeline failed: %s", exc, exc_info=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
