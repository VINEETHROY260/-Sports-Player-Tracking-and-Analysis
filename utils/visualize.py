"""Visualization overlays for tracked players, teams, trails, FPS, and minimap."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from tracker.track import Track


def get_id_color(track_id: int) -> Tuple[int, int, int]:
    """Generate deterministic vivid BGR color per track ID using golden-ratio hue."""
    hue = int((track_id * 0.618033988749895 % 1.0) * 180.0)
    hsv = np.uint8([[[hue, 225, 245]]])
    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0]
    return int(bgr[0]), int(bgr[1]), int(bgr[2])


class Visualizer:
    """Draws bounding boxes, IDs, team colors, motion trails, HUD, and minimap."""

    def __init__(
        self,
        box_thickness: int = 2,
        font_scale: float = 0.55,
        show_conf: bool = True,
        show_team: bool = True,
        show_speed: bool = True,
        show_fps: bool = True,
        show_trails: bool = True,
        show_roi: bool = True,
    ) -> None:
        self.box_thickness = int(box_thickness)
        self.font_scale = float(font_scale)
        self.show_conf = bool(show_conf)
        self.show_team = bool(show_team)
        self.show_speed = bool(show_speed)
        self.show_fps = bool(show_fps)
        self.show_trails = bool(show_trails)
        self.show_roi = bool(show_roi)

    def draw(
        self,
        frame_bgr: np.ndarray,
        tracks: List[Track],
        fps: float = 0.0,
        speeds: Optional[Dict[int, float]] = None,
        speed_unit: str = "km/h",
        team_colors: Optional[Dict[int, Tuple[int, int, int]]] = None,
        roi_polygon: Optional[np.ndarray] = None,
        minimap_img: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Render all annotations onto a copy of `frame_bgr`."""
        canvas = frame_bgr.copy()
        h, w = canvas.shape[:2]

        if self.show_roi and roi_polygon is not None and len(roi_polygon) >= 3:
            cv2.polylines(
                canvas,
                [roi_polygon.reshape((-1, 1, 2))],
                isClosed=True,
                color=(0, 255, 180),
                thickness=2,
                lineType=cv2.LINE_AA,
            )

        for trk in tracks:
            if (
                team_colors is not None
                and trk.team_id is not None
                and trk.team_id in team_colors
            ):
                color = team_colors[trk.team_id]
            else:
                color = get_id_color(trk.track_id)

            x1, y1, x2, y2 = [int(round(v)) for v in trk.bbox]
            x1 = max(0, min(w - 1, x1))
            y1 = max(0, min(h - 1, y1))
            x2 = max(0, min(w - 1, x2))
            y2 = max(0, min(h - 1, y2))

            # Draw motion trail first so box/label stay crisp on top
            if self.show_trails and len(trk.history) >= 2:
                pts = list(trk.history)
                n_pts = len(pts)
                for idx in range(1, n_pts):
                    alpha = idx / float(n_pts)
                    thickness = max(1, int(round(1 + 2 * alpha)))
                    p1 = (int(round(pts[idx - 1][0])), int(round(pts[idx - 1][1])))
                    p2 = (int(round(pts[idx][0])), int(round(pts[idx][1])))
                    cv2.line(canvas, p1, p2, color, thickness, cv2.LINE_AA)

            # Bounding box
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, self.box_thickness)

            # Label text
            parts = [f"ID {trk.track_id}"]
            if self.show_team and trk.team_id is not None:
                parts.append(f"T{trk.team_id + 1}")
            if self.show_conf:
                parts.append(f"{trk.conf:.2f}")
            if self.show_speed and speeds and trk.track_id in speeds:
                spd = speeds[trk.track_id]
                parts.append(f"{spd:.1f}{speed_unit}")

            label = " | ".join(parts)
            (tw, th), baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, self.font_scale, 1
            )
            label_y1 = max(0, y1 - th - baseline - 6)
            label_y2 = max(th + baseline + 6, y1)
            label_x2 = min(w - 1, x1 + tw + 8)

            cv2.rectangle(canvas, (x1, label_y1), (label_x2, label_y2), color, -1)
            brightness = 0.299 * color[2] + 0.587 * color[1] + 0.114 * color[0]
            text_color = (15, 15, 15) if brightness > 155 else (255, 255, 255)
            cv2.putText(
                canvas,
                label,
                (x1 + 4, label_y2 - baseline - 3),
                cv2.FONT_HERSHEY_SIMPLEX,
                self.font_scale,
                text_color,
                1,
                cv2.LINE_AA,
            )

        # HUD overlay (FPS and active count)
        if self.show_fps:
            hud = f"FPS: {fps:.1f}  |  Active: {len(tracks)}"
            (hw, hh), _ = cv2.getTextSize(hud, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
            cv2.rectangle(canvas, (10, 10), (24 + hw, 24 + hh), (20, 20, 20), -1)
            cv2.putText(
                canvas,
                hud,
                (17, 17 + hh),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (80, 255, 120),
                2,
                cv2.LINE_AA,
            )

        # Optional 2D minimap in bottom-right corner
        if minimap_img is not None:
            mh, mw = minimap_img.shape[:2]
            margin = 14
            if mh + 2 * margin < h and mw + 2 * margin < w:
                y_start = h - mh - margin
                x_start = w - mw - margin
                roi = canvas[y_start : y_start + mh, x_start : x_start + mw]
                blended = cv2.addWeighted(minimap_img, 0.85, roi, 0.15, 0.0)
                canvas[y_start : y_start + mh, x_start : x_start + mw] = blended

        return canvas
