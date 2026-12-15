"""Track state representation with Kalman state and Re-ID embedding gallery."""

from __future__ import annotations

from collections import deque
from enum import IntEnum
from typing import Deque, Optional, Tuple

import numpy as np

from .kalman import BoxKalmanFilter, z_to_xyxy


class TrackState(IntEnum):
    """Lifecycle states of a tracked person."""

    TENTATIVE = 1
    CONFIRMED = 2
    LOST = 3


class Track:
    """Represents a single tracked person across video frames."""

    def __init__(
        self,
        track_id: int,
        mean: np.ndarray,
        covariance: np.ndarray,
        conf: float,
        min_hits: int = 3,
        gallery_size: int = 30,
        ema_alpha: float = 0.9,
        trail_length: int = 30,
        embedding: Optional[np.ndarray] = None,
    ) -> None:
        self.track_id = track_id
        self.mean = mean
        self.covariance = covariance
        self.conf = float(conf)
        self.min_hits = max(1, int(min_hits))
        self.ema_alpha = float(ema_alpha)

        self.hits = 1
        self.age = 1
        self.time_since_update = 0
        self.state = (
            TrackState.CONFIRMED if self.hits >= self.min_hits else TrackState.TENTATIVE
        )

        self.team_id: Optional[int] = None
        self.ema_embedding: Optional[np.ndarray] = None
        self.gallery: Deque[np.ndarray] = deque(maxlen=max(1, int(gallery_size)))
        self.history: Deque[Tuple[float, float]] = deque(
            maxlen=max(1, int(trail_length))
        )

        # Record initial foot-center position
        bbox = self.bbox
        self.history.append((0.5 * (float(bbox[0]) + float(bbox[2])), float(bbox[3])))

        if embedding is not None:
            self._add_embedding(embedding)

    @property
    def bbox(self) -> np.ndarray:
        """Current `[x1, y1, x2, y2]` bounding box estimated by the Kalman state."""
        return z_to_xyxy(self.mean[:4])

    @property
    def foot_point(self) -> Tuple[float, float]:
        """Bottom-center `(x, y)` coordinate representing ground contact."""
        b = self.bbox
        return (0.5 * (float(b[0]) + float(b[2])), float(b[3]))

    def is_tentative(self) -> bool:
        return self.state == TrackState.TENTATIVE

    def is_confirmed(self) -> bool:
        return self.state == TrackState.CONFIRMED

    def is_lost(self) -> bool:
        return self.state == TrackState.LOST

    def predict(self, kf: BoxKalmanFilter) -> None:
        """Advance Kalman state by one frame."""
        self.mean, self.covariance = kf.predict(self.mean, self.covariance)
        self.age += 1
        self.time_since_update += 1

    def compensate_motion(
        self, kf: BoxKalmanFilter, warp_matrix: np.ndarray
    ) -> None:
        """Compensate global camera pan/tilt/zoom before prediction."""
        self.mean, self.covariance = kf.apply_affine(
            self.mean, self.covariance, warp_matrix
        )

    def update(
        self,
        kf: BoxKalmanFilter,
        bbox: np.ndarray,
        conf: float,
        embedding: Optional[np.ndarray] = None,
        update_embedding: bool = True,
    ) -> None:
        """Update track state with a matched detection."""
        self.mean, self.covariance = kf.update(self.mean, self.covariance, bbox)
        self.conf = float(conf)
        self.hits += 1
        self.time_since_update = 0

        if self.state == TrackState.TENTATIVE and self.hits >= self.min_hits:
            self.state = TrackState.CONFIRMED
        elif self.state == TrackState.LOST:
            self.state = TrackState.CONFIRMED

        b = self.bbox
        self.history.append((0.5 * (float(b[0]) + float(b[2])), float(b[3])))

        if update_embedding and embedding is not None:
            self._add_embedding(embedding)

    def mark_lost(self) -> None:
        """Transition an unmatched confirmed track to LOST."""
        if self.state == TrackState.CONFIRMED:
            self.state = TrackState.LOST

    def _add_embedding(self, embedding: np.ndarray) -> None:
        """Normalize and append embedding to gallery and update EMA."""
        norm = float(np.linalg.norm(embedding))
        if norm < 1e-6:
            return
        emb = (embedding / norm).astype(np.float32)
        self.gallery.append(emb)

        if self.ema_embedding is None:
            self.ema_embedding = emb.copy()
        else:
            blended = (
                self.ema_alpha * self.ema_embedding + (1.0 - self.ema_alpha) * emb
            )
            b_norm = float(np.linalg.norm(blended))
            if b_norm > 1e-6:
                self.ema_embedding = (blended / b_norm).astype(np.float32)

    def get_gallery_matrix(self) -> Optional[np.ndarray]:
        """Return `(K, D)` matrix of gallery embeddings (including EMA) or None."""
        if not self.gallery and self.ema_embedding is None:
            return None
        items = list(self.gallery)
        if self.ema_embedding is not None:
            items.append(self.ema_embedding)
        return np.vstack(items).astype(np.float32)
