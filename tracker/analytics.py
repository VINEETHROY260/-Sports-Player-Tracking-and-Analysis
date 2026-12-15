"""Player analytics: calibration homography, distance, speed, heatmaps, and minimap."""

from __future__ import annotations

import logging
from collections import Counter, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Deque, Dict, List, Optional, Sequence, Tuple

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter

from .track import Track

logger = logging.getLogger(__name__)

# Standard playing surface dimensions in meters: (length_x, width_y)
FIELD_PRESETS: Dict[str, Tuple[float, float]] = {
    "football": (105.0, 68.0),
    "soccer": (105.0, 68.0),
    "basketball": (28.0, 15.0),
    "tennis": (23.77, 10.97),
    "kabaddi": (13.0, 10.0),
    "cricket": (140.0, 140.0),
}


@dataclass
class PlayerStats:
    """Per-player trajectory and movement statistics."""

    track_id: int
    frames_seen: int = 0
    total_distance: float = 0.0
    speeds: List[float] = field(default_factory=list)
    positions: List[Tuple[float, float]] = field(default_factory=list)
    frame_indices: List[int] = field(default_factory=list)
    team_votes: List[int] = field(default_factory=list)
    _recent_points: Deque[Tuple[int, float, float]] = field(
        default_factory=lambda: deque(maxlen=6)
    )


class SportsAnalytics:
    """Computes trajectory, distance, speed, heatmaps, and 2D minimap projections."""

    def __init__(
        self,
        fps: float,
        frame_size: Tuple[int, int],
        field_preset: Optional[str] = None,
        src_points: Optional[Sequence[Sequence[float]]] = None,
        dst_points: Optional[Sequence[Sequence[float]]] = None,
        min_speed_ms: float = 0.20,
        max_human_speed_ms: float = 12.5,
        heatmap_sigma: float = 15.0,
        heatmap_resolution: Tuple[int, int] = (360, 640),
    ) -> None:
        self.fps = max(float(fps), 1.0)
        self.frame_h, self.frame_w = int(frame_size[0]), int(frame_size[1])
        self.min_speed_ms = float(min_speed_ms)
        self.max_human_speed_ms = float(max_human_speed_ms)
        self.heatmap_sigma = float(heatmap_sigma)
        self.heatmap_h = int(heatmap_resolution[0])
        self.heatmap_w = int(heatmap_resolution[1])

        self.field_preset = field_preset.lower() if field_preset else None
        self.field_dims: Optional[Tuple[float, float]] = (
            FIELD_PRESETS.get(self.field_preset) if self.field_preset else None
        )
        self.homography: Optional[np.ndarray] = self._build_homography(
            src_points, dst_points
        )
        self.is_calibrated = self.homography is not None
        self._players: Dict[int, PlayerStats] = {}

    def _build_homography(
        self,
        src_points: Optional[Sequence[Sequence[float]]],
        dst_points: Optional[Sequence[Sequence[float]]],
    ) -> Optional[np.ndarray]:
        if src_points is None:
            return None

        src = np.asarray(src_points, dtype=np.float32)
        if src.shape != (4, 2):
            logger.warning(
                "Invalid homography src_points shape %s; expected (4, 2).", src.shape
            )
            return None

        if dst_points is not None:
            dst = np.asarray(dst_points, dtype=np.float32)
            if dst.shape != (4, 2):
                logger.warning(
                    "Invalid homography dst_points shape %s; expected (4, 2).",
                    dst.shape,
                )
                return None
        elif self.field_dims is not None:
            fw, fh = self.field_dims
            dst = np.array(
                [[0.0, 0.0], [fw, 0.0], [fw, fh], [0.0, fh]], dtype=np.float32
            )
        else:
            logger.warning(
                "src_points provided without dst_points or field_preset; falling back to pixel units."
            )
            return None

        h_mat = cv2.getPerspectiveTransform(src, dst)
        logger.info(
            "Field homography calibrated (preset=%s, dims=%s).",
            self.field_preset,
            self.field_dims,
        )
        return h_mat

    def pixel_to_world(self, pt_xy: Tuple[float, float]) -> Tuple[float, float]:
        """Project image pixel `(x, y)` to world meters `(X, Y)` if calibrated."""
        if self.homography is None:
            return float(pt_xy[0]), float(pt_xy[1])
        arr = np.array([[[pt_xy[0], pt_xy[1]]]], dtype=np.float32)
        mapped = cv2.perspectiveTransform(arr, self.homography)[0, 0]
        return float(mapped[0]), float(mapped[1])

    def update(self, frame_idx: int, tracks: List[Track]) -> Dict[int, float]:
        """Update player trajectories and return current speed (`km/h` or `px/s`) per track."""
        current_speeds: Dict[int, float] = {}

        for trk in tracks:
            foot = trk.foot_point
            wx, wy = self.pixel_to_world(foot)

            stats = self._players.get(trk.track_id)
            if stats is None:
                stats = PlayerStats(track_id=trk.track_id)
                self._players[trk.track_id] = stats

            stats.frames_seen += 1
            if trk.team_id is not None:
                stats.team_votes.append(int(trk.team_id))

            if stats.positions:
                prev_f = stats.frame_indices[-1]
                prev_x, prev_y = stats.positions[-1]
                dt = max((frame_idx - prev_f) / self.fps, 1.0 / self.fps)
                step_dist = float(np.hypot(wx - prev_x, wy - prev_y))
                inst_speed_raw = step_dist / dt

                if self.is_calibrated:
                    if inst_speed_raw < self.min_speed_ms:
                        step_dist = 0.0
                    elif inst_speed_raw > self.max_human_speed_ms:
                        step_dist = self.max_human_speed_ms * dt
                stats.total_distance += step_dist

            stats.positions.append((wx, wy))
            stats.frame_indices.append(frame_idx)
            stats._recent_points.append((frame_idx, wx, wy))

            # Smooth speed over recent window to suppress single-frame box jitter
            if len(stats._recent_points) >= 2:
                f0, x0, y0 = stats._recent_points[0]
                f1, x1, y1 = stats._recent_points[-1]
                win_dt = max((f1 - f0) / self.fps, 1.0 / self.fps)
                win_dist = float(np.hypot(x1 - x0, y1 - y0))
                speed_unit_s = win_dist / win_dt
                if self.is_calibrated:
                    if speed_unit_s < self.min_speed_ms:
                        speed_unit_s = 0.0
                    speed_unit_s = min(speed_unit_s, self.max_human_speed_ms)
                    speed_display = speed_unit_s * 3.6  # km/h
                else:
                    speed_display = speed_unit_s  # px/s
            else:
                speed_display = 0.0

            stats.speeds.append(speed_display)
            current_speeds[trk.track_id] = speed_display

        return current_speeds

    def get_summary(self) -> Dict[str, object]:
        """Compile structured analytics summary dictionary."""
        unit_dist = "m" if self.is_calibrated else "px"
        unit_speed = "km/h" if self.is_calibrated else "px/s"

        players_out: Dict[str, Dict[str, object]] = {}
        for tid in sorted(self._players.keys()):
            st = self._players[tid]
            team_id = (
                Counter(st.team_votes).most_common(1)[0][0]
                if st.team_votes
                else None
            )
            avg_spd = float(np.mean(st.speeds)) if st.speeds else 0.0
            max_spd = float(np.max(st.speeds)) if st.speeds else 0.0
            players_out[str(tid)] = {
                "track_id": tid,
                "team_id": team_id,
                "frames_seen": st.frames_seen,
                "time_on_screen_sec": round(st.frames_seen / self.fps, 2),
                f"distance_{unit_dist}": round(st.total_distance, 2),
                f"avg_speed_{unit_speed.replace('/', '_per_')}": round(avg_spd, 2),
                f"max_speed_{unit_speed.replace('/', '_per_')}": round(max_spd, 2),
                "trajectory_points": len(st.positions),
            }

        return {
            "calibrated": self.is_calibrated,
            "field_preset": self.field_preset,
            "distance_unit": unit_dist,
            "speed_unit": unit_speed,
            "fps": round(self.fps, 2),
            "total_unique_players": len(players_out),
            "players": players_out,
        }

    def _render_single_heatmap(
        self,
        positions: List[Tuple[float, float]],
        out_path: Path,
        title: str,
    ) -> None:
        if not positions:
            return

        if self.is_calibrated and self.field_dims is not None:
            x_max, y_max = self.field_dims
        else:
            x_max, y_max = float(self.frame_w), float(self.frame_h)

        xs = np.clip([p[0] for p in positions], 0.0, max(x_max - 1e-3, 1.0))
        ys = np.clip([p[1] for p in positions], 0.0, max(y_max - 1e-3, 1.0))

        grid, _, _ = np.histogram2d(
            ys,
            xs,
            bins=[self.heatmap_h, self.heatmap_w],
            range=[[0.0, max(y_max, 1.0)], [0.0, max(x_max, 1.0)]],
        )
        blurred = gaussian_filter(grid.astype(np.float32), sigma=self.heatmap_sigma)
        if np.max(blurred) > 0:
            blurred = blurred / np.max(blurred)

        fig, ax = plt.subplots(figsize=(8, 5), dpi=120)
        ax.set_facecolor("#143d1d")
        im = ax.imshow(
            blurred,
            cmap="inferno",
            aspect="auto",
            origin="upper",
            extent=[0.0, x_max, y_max, 0.0],
        )
        cbar = fig.colorbar(im, ax=ax, fraction=0.036, pad=0.04)
        cbar.set_label("Relative Occupancy")
        unit_label = "m" if self.is_calibrated else "px"
        ax.set_xlabel(f"X ({unit_label})")
        ax.set_ylabel(f"Y ({unit_label})")
        ax.set_title(title)
        fig.tight_layout()
        fig.savefig(str(out_path))
        plt.close(fig)

    def save_heatmaps(
        self, output_dir: Path, max_individual: int = 50
    ) -> List[Path]:
        """Save all-player heatmap and per-player heatmaps into `output_dir`."""
        output_dir.mkdir(parents=True, exist_ok=True)
        saved: List[Path] = []

        all_positions: List[Tuple[float, float]] = []
        for st in self._players.values():
            all_positions.extend(st.positions)

        if all_positions:
            all_path = output_dir / "heatmap_all.png"
            self._render_single_heatmap(
                all_positions, all_path, "All Players Spatial Heatmap"
            )
            saved.append(all_path)

        sorted_players = sorted(
            self._players.values(), key=lambda s: s.frames_seen, reverse=True
        )[: max(0, int(max_individual))]

        for st in sorted_players:
            if len(st.positions) < 2:
                continue
            p_path = output_dir / f"heatmap_{st.track_id}.png"
            self._render_single_heatmap(
                st.positions,
                p_path,
                f"Player ID {st.track_id} Heatmap ({st.frames_seen} frames)",
            )
            saved.append(p_path)

        return saved

    def render_minimap(
        self,
        tracks: List[Track],
        width: int = 360,
        height: int = 220,
        team_colors: Optional[Dict[int, Tuple[int, int, int]]] = None,
    ) -> np.ndarray:
        """Draw a top-down 2D tactical minimap image (BGR)."""
        canvas = np.full((height, width, 3), (26, 94, 42), dtype=np.uint8)
        pad = 14
        inner_w = max(width - 2 * pad, 10)
        inner_h = max(height - 2 * pad, 10)

        # Draw pitch border & halfway line
        cv2.rectangle(
            canvas, (pad, pad), (width - pad, height - pad), (235, 235, 235), 2
        )
        mid_x = width // 2
        mid_y = height // 2
        cv2.line(canvas, (mid_x, pad), (mid_x, height - pad), (215, 215, 215), 1)
        cv2.circle(canvas, (mid_x, mid_y), max(12, inner_h // 6), (215, 215, 215), 1)

        if self.is_calibrated and self.field_dims is not None:
            x_max, y_max = self.field_dims
        else:
            x_max, y_max = float(self.frame_w), float(self.frame_h)

        for trk in tracks:
            wx, wy = self.pixel_to_world(trk.foot_point)
            nx = float(np.clip(wx / max(x_max, 1e-3), 0.0, 1.0))
            ny = float(np.clip(wy / max(y_max, 1e-3), 0.0, 1.0))
            px = int(pad + nx * inner_w)
            py = int(pad + ny * inner_h)

            if team_colors and trk.team_id is not None and trk.team_id in team_colors:
                color = team_colors[trk.team_id]
            else:
                color = (0, 215, 255)

            cv2.circle(canvas, (px, py), 6, color, -1, cv2.LINE_AA)
            cv2.circle(canvas, (px, py), 6, (20, 20, 20), 1, cv2.LINE_AA)
            cv2.putText(
                canvas,
                str(trk.track_id),
                (px + 7, py + 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.35,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )

        return canvas
