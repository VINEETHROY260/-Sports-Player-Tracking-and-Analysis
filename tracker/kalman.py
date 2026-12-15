"""Kalman filter for 2D bounding box tracking with camera motion compensation."""

from __future__ import annotations

from typing import Tuple

import numpy as np
import scipy.linalg


def xyxy_to_z(bbox: np.ndarray) -> np.ndarray:
    """Convert `[x1, y1, x2, y2]` bounding box to `[cx, cy, aspect_ratio, height]`."""
    x1, y1, x2, y2 = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
    w = max(x2 - x1, 1.0)
    h = max(y2 - y1, 1.0)
    cx = x1 + 0.5 * w
    cy = y1 + 0.5 * h
    aspect = w / h
    return np.array([cx, cy, aspect, h], dtype=np.float64)


def z_to_xyxy(z: np.ndarray) -> np.ndarray:
    """Convert `[cx, cy, aspect_ratio, height]` state vector to `[x1, y1, x2, y2]`."""
    cx, cy, aspect, h = float(z[0]), float(z[1]), float(z[2]), float(z[3])
    h = max(h, 1.0)
    aspect = max(aspect, 1e-3)
    w = aspect * h
    x1 = cx - 0.5 * w
    y1 = cy - 0.5 * h
    x2 = cx + 0.5 * w
    y2 = cy + 0.5 * h
    return np.array([x1, y1, x2, y2], dtype=np.float32)


class BoxKalmanFilter:
    """8-state constant-velocity Kalman filter in `[cx, cy, a, h, vx, vy, va, vh]` space.

    Noise standard deviations are scaled proportionally to the bounding box height `h`
    (DeepSORT / BoT-SORT formulation), which adapts naturally across camera zoom levels
    and sports field depths.
    """

    def __init__(
        self,
        std_weight_position: float = 0.05,
        std_weight_velocity: float = 0.00625,
    ) -> None:
        self.std_weight_position = std_weight_position
        self.std_weight_velocity = std_weight_velocity

        ndim = 4
        dt = 1.0
        self._motion_mat = np.eye(2 * ndim, dtype=np.float64)
        for i in range(ndim):
            self._motion_mat[i, ndim + i] = dt
        self._update_mat = np.eye(ndim, 2 * ndim, dtype=np.float64)

    def initiate(self, measurement_xyxy: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Create an initial state mean (8,) and covariance (8, 8) from `[x1, y1, x2, y2]`."""
        z = xyxy_to_z(measurement_xyxy)
        mean_pos = z
        mean_vel = np.zeros_like(mean_pos)
        mean = np.r_[mean_pos, mean_vel]

        h = max(z[3], 1.0)
        std = [
            2.0 * self.std_weight_position * h,
            2.0 * self.std_weight_position * h,
            1e-2,
            2.0 * self.std_weight_position * h,
            10.0 * self.std_weight_velocity * h,
            10.0 * self.std_weight_velocity * h,
            1e-5,
            10.0 * self.std_weight_velocity * h,
        ]
        covariance = np.diag(np.square(std))
        return mean, covariance

    def predict(
        self,
        mean: np.ndarray,
        covariance: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Run Kalman filter prediction step."""
        h = max(float(mean[3]), 1.0)
        std_pos = [
            self.std_weight_position * h,
            self.std_weight_position * h,
            1e-2,
            self.std_weight_position * h,
        ]
        std_vel = [
            self.std_weight_velocity * h,
            self.std_weight_velocity * h,
            1e-5,
            self.std_weight_velocity * h,
        ]
        motion_cov = np.diag(np.square(np.r_[std_pos, std_vel]))

        next_mean = self._motion_mat @ mean
        next_cov = self._motion_mat @ covariance @ self._motion_mat.T + motion_cov
        # Keep height and aspect ratio strictly positive
        next_mean[2] = max(next_mean[2], 1e-3)
        next_mean[3] = max(next_mean[3], 1.0)
        return next_mean, next_cov

    def project(
        self,
        mean: np.ndarray,
        covariance: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Project state distribution `(mean, covariance)` into measurement space."""
        h = max(float(mean[3]), 1.0)
        std = [
            self.std_weight_position * h,
            self.std_weight_position * h,
            1e-1,
            self.std_weight_position * h,
        ]
        innovation_cov = np.diag(np.square(std))
        projected_mean = self._update_mat @ mean
        projected_cov = self._update_mat @ covariance @ self._update_mat.T + innovation_cov
        return projected_mean, projected_cov

    def update(
        self,
        mean: np.ndarray,
        covariance: np.ndarray,
        measurement_xyxy: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Run Kalman filter measurement correction step with `[x1, y1, x2, y2]`."""
        measurement = xyxy_to_z(measurement_xyxy)
        projected_mean, projected_cov = self.project(mean, covariance)

        chol_factor, lower = scipy.linalg.cho_factor(
            projected_cov, lower=True, check_finite=False
        )
        kalman_gain = scipy.linalg.cho_solve(
            (chol_factor, lower),
            (covariance @ self._update_mat.T).T,
            check_finite=False,
        ).T

        innovation = measurement - projected_mean
        new_mean = mean + kalman_gain @ innovation
        new_cov = covariance - kalman_gain @ projected_cov @ kalman_gain.T
        new_cov = 0.5 * (new_cov + new_cov.T)

        new_mean[2] = max(new_mean[2], 1e-3)
        new_mean[3] = max(new_mean[3], 1.0)
        return new_mean, new_cov

    def apply_affine(
        self,
        mean: np.ndarray,
        covariance: np.ndarray,
        warp_matrix: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Warp Kalman state and covariance using a 2x3 global camera motion affine matrix.

        Args:
            mean: State vector `(8,)`.
            covariance: State covariance `(8, 8)`.
            warp_matrix: `(2, 3)` affine matrix mapping previous frame -> current frame.

        Returns:
            Transformed `(mean, covariance)`.
        """
        rot = warp_matrix[:2, :2].astype(np.float64)
        trans = warp_matrix[:2, 2].astype(np.float64)
        scale = float(np.sqrt(max(abs(np.linalg.det(rot)), 1e-6)))

        a_mat = np.eye(8, dtype=np.float64)
        a_mat[0:2, 0:2] = rot
        a_mat[3, 3] = scale
        a_mat[4:6, 4:6] = rot
        a_mat[7, 7] = scale

        new_mean = a_mat @ mean
        new_mean[0:2] += trans
        new_cov = a_mat @ covariance @ a_mat.T
        new_cov = 0.5 * (new_cov + new_cov.T)
        new_mean[3] = max(new_mean[3], 1.0)
        return new_mean, new_cov

    def gating_distance(
        self,
        mean: np.ndarray,
        covariance: np.ndarray,
        measurements_xyxy: np.ndarray,
        only_position: bool = False,
    ) -> np.ndarray:
        """Compute squared Mahalanobis distance between predicted state and detections."""
        if len(measurements_xyxy) == 0:
            return np.empty((0,), dtype=np.float64)

        projected_mean, projected_cov = self.project(mean, covariance)
        measurements_z = np.asarray(
            [xyxy_to_z(b) for b in measurements_xyxy], dtype=np.float64
        )
        if only_position:
            projected_mean = projected_mean[:2]
            projected_cov = projected_cov[:2, :2]
            measurements_z = measurements_z[:, :2]

        cholesky_factor = np.linalg.cholesky(projected_cov)
        diff = measurements_z - projected_mean
        z = scipy.linalg.solve_triangular(
            cholesky_factor, diff.T, lower=True, check_finite=False
        )
        return np.sum(z * z, axis=0)
