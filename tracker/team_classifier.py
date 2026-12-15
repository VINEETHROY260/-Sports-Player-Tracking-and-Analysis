"""Jersey colour KMeans clustering for sports team and referee classification."""

from __future__ import annotations

import logging
from collections import Counter, deque
from typing import Deque, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from sklearn.cluster import KMeans

from .track import Track

logger = logging.getLogger(__name__)

DEFAULT_TEAM_COLORS_BGR: Dict[int, Tuple[int, int, int]] = {
    0: (255, 110, 40),   # Blue-ish
    1: (40, 70, 255),    # Red-ish
    2: (40, 220, 255),   # Yellow (referee)
}


class TeamClassifier:
    """Clusters players into teams (and optionally referees) by jersey colour."""

    def __init__(
        self,
        enabled: bool = False,
        num_teams: int = 2,
        color_space: str = "lab",
        torso_y_range: Sequence[float] = (0.20, 0.55),
        torso_x_range: Sequence[float] = (0.25, 0.75),
        fit_warmup_frames: int = 15,
        refit_interval: int = 60,
        min_samples_to_fit: int = 10,
        seed: int = 42,
    ) -> None:
        self.enabled = bool(enabled)
        self.num_teams = max(2, min(3, int(num_teams)))
        self.color_space = color_space.lower()
        self.torso_y_range = (float(torso_y_range[0]), float(torso_y_range[1]))
        self.torso_x_range = (float(torso_x_range[0]), float(torso_x_range[1]))
        self.fit_warmup_frames = int(fit_warmup_frames)
        self.refit_interval = max(1, int(refit_interval))
        self.min_samples_to_fit = max(self.num_teams, int(min_samples_to_fit))
        self.seed = int(seed)

        self._kmeans: Optional[KMeans] = None
        self._sample_features: Deque[np.ndarray] = deque(maxlen=2000)
        self._track_votes: Dict[int, Deque[int]] = {}
        self._team_colors_bgr: Dict[int, Tuple[int, int, int]] = dict(
            DEFAULT_TEAM_COLORS_BGR
        )
        self._frame_idx = 0

    def _extract_torso_feature(
        self, frame_bgr: np.ndarray, bbox: np.ndarray
    ) -> Optional[np.ndarray]:
        """Extract median LAB or HSV feature vector from the player's torso crop."""
        h, w = frame_bgr.shape[:2]
        x1, y1, x2, y2 = bbox
        bw = x2 - x1
        bh = y2 - y1
        if bw < 6 or bh < 10:
            return None

        tx1 = max(0, int(x1 + self.torso_x_range[0] * bw))
        tx2 = min(w, int(x1 + self.torso_x_range[1] * bw))
        ty1 = max(0, int(y1 + self.torso_y_range[0] * bh))
        ty2 = min(h, int(y1 + self.torso_y_range[1] * bh))

        if tx2 - tx1 < 2 or ty2 - ty1 < 2:
            return None

        patch = frame_bgr[ty1:ty2, tx1:tx2]
        if patch.size == 0:
            return None

        if self.color_space == "hsv":
            converted = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
        else:
            converted = cv2.cvtColor(patch, cv2.COLOR_BGR2LAB)

        pixels = converted.reshape(-1, 3).astype(np.float32)
        feat = np.median(pixels, axis=0)
        return feat

    def _fit_kmeans(self) -> None:
        if len(self._sample_features) < self.min_samples_to_fit:
            return

        data = np.vstack(list(self._sample_features))
        # Preserve cluster ID stability across refits when possible
        init_arg = "k-means++"
        n_init_arg: object = 10
        if self._kmeans is not None:
            init_arg = self._kmeans.cluster_centers_
            n_init_arg = 1

        try:
            km = KMeans(
                n_clusters=self.num_teams,
                init=init_arg,
                n_init=n_init_arg,
                random_state=self.seed,
            )
            km.fit(data)
            self._kmeans = km
            self._update_team_palette(km.cluster_centers_)
        except Exception as exc:
            logger.debug("Team KMeans fitting skipped: %s", exc)

    def _update_team_palette(self, centers: np.ndarray) -> None:
        """Convert cluster centroids back to vivid BGR colors for visualization."""
        for idx, center in enumerate(centers):
            pixel = np.clip(center, 0, 255).astype(np.uint8).reshape(1, 1, 3)
            if self.color_space == "hsv":
                bgr = cv2.cvtColor(pixel, cv2.COLOR_HSV2BGR)[0, 0]
            else:
                bgr = cv2.cvtColor(pixel, cv2.COLOR_LAB2BGR)[0, 0]
            self._team_colors_bgr[idx] = (int(bgr[0]), int(bgr[1]), int(bgr[2]))

    def get_team_color(self, team_id: Optional[int]) -> Tuple[int, int, int]:
        """Return representative BGR color for a team cluster ID."""
        if team_id is None:
            return (180, 180, 180)
        return self._team_colors_bgr.get(
            int(team_id),
            DEFAULT_TEAM_COLORS_BGR.get(int(team_id) % 3, (255, 255, 255)),
        )

    def update_and_predict(
        self, frame_bgr: np.ndarray, tracks: List[Track]
    ) -> Dict[int, Optional[int]]:
        """Assign smoothed `team_id` to each active track and update `track.team_id`."""
        if not self.enabled or frame_bgr is None or frame_bgr.size == 0:
            return {}

        self._frame_idx += 1
        feats_by_track: List[Tuple[Track, np.ndarray]] = []

        for trk in tracks:
            feat = self._extract_torso_feature(frame_bgr, trk.bbox)
            if feat is not None:
                self._sample_features.append(feat)
                feats_by_track.append((trk, feat))

        should_fit = (
            self._kmeans is None and len(self._sample_features) >= self.min_samples_to_fit
        ) or (
            self._frame_idx >= self.fit_warmup_frames
            and self._frame_idx % self.refit_interval == 0
        )
        if should_fit:
            self._fit_kmeans()

        assignments: Dict[int, Optional[int]] = {}
        if self._kmeans is None or not feats_by_track:
            for trk in tracks:
                assignments[trk.track_id] = trk.team_id
            return assignments

        feat_mat = np.vstack([f for _, f in feats_by_track])
        preds = self._kmeans.predict(feat_mat)

        for (trk, _), pred_team in zip(feats_by_track, preds):
            votes = self._track_votes.setdefault(trk.track_id, deque(maxlen=25))
            votes.append(int(pred_team))
            majority_team = Counter(votes).most_common(1)[0][0]
            trk.team_id = int(majority_team)
            assignments[trk.track_id] = trk.team_id

        return assignments
