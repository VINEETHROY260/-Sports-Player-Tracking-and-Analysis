"""Unit tests for BoxKalmanFilter."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tracker.kalman import BoxKalmanFilter, xyxy_to_z, z_to_xyxy


def test_xyxy_z_roundtrip() -> None:
    box = np.array([100.0, 50.0, 160.0, 200.0], dtype=np.float32)
    z = xyxy_to_z(box)
    assert z.shape == (4,)
    assert np.isclose(z[0], 130.0)
    assert np.isclose(z[1], 125.0)
    assert np.isclose(z[2], 60.0 / 150.0)
    assert np.isclose(z[3], 150.0)

    recovered = z_to_xyxy(z)
    assert np.allclose(recovered, box, atol=1e-4)


def test_kalman_constant_velocity_prediction_and_update() -> None:
    kf = BoxKalmanFilter()
    mean, cov = kf.initiate(np.array([10.0, 20.0, 50.0, 120.0]))
    assert mean.shape == (8,)
    assert cov.shape == (8, 8)

    # Feed rightward moving detections (+5 px per frame)
    for step in range(1, 8):
        mean, cov = kf.predict(mean, cov)
        meas = np.array([10.0 + 5.0 * step, 20.0, 50.0 + 5.0 * step, 120.0])
        mean, cov = kf.update(mean, cov, meas)

    # Next prediction should move ~ +5 px along x
    pred_mean, _ = kf.predict(mean, cov)
    pred_box = z_to_xyxy(pred_mean[:4])
    assert pred_box[0] > 45.0
    assert pred_mean[4] > 3.0  # Positive horizontal velocity learned


def test_kalman_apply_affine_camera_pan() -> None:
    kf = BoxKalmanFilter()
    mean, cov = kf.initiate(np.array([100.0, 100.0, 140.0, 220.0]))
    # Pure translation warp: camera panned so points shifted +25 in x, -10 in y
    warp = np.array([[1.0, 0.0, 25.0], [0.0, 1.0, -10.0]], dtype=np.float32)
    warped_mean, warped_cov = kf.apply_affine(mean, cov, warp)

    assert np.isclose(warped_mean[0], mean[0] + 25.0)
    assert np.isclose(warped_mean[1], mean[1] - 10.0)
    assert np.allclose(warped_cov, warped_cov.T)


def test_kalman_gating_distance() -> None:
    kf = BoxKalmanFilter()
    mean, cov = kf.initiate(np.array([100.0, 100.0, 150.0, 220.0]))
    near_box = np.array([[102.0, 101.0, 152.0, 221.0]], dtype=np.float32)
    far_box = np.array([[500.0, 400.0, 550.0, 520.0]], dtype=np.float32)

    d_near = kf.gating_distance(mean, cov, near_box)[0]
    d_far = kf.gating_distance(mean, cov, far_box)[0]
    assert d_near < d_far
    assert d_near < 1.0
    assert d_far > 20.0
