"""Unit tests for IoU, cosine distance, cost fusion, and Hungarian assignment."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tracker.kalman import BoxKalmanFilter
from tracker.matcher import (
    INVALID_COST,
    compute_cosine_distance_matrix,
    compute_iou_matrix,
    compute_track_appearance_distance,
    fuse_cost_matrices,
    linear_assignment,
)
from tracker.track import Track


def test_compute_iou_matrix() -> None:
    a = np.array([[0, 0, 10, 10], [20, 20, 30, 30]], dtype=np.float32)
    b = np.array([[0, 0, 10, 10], [5, 5, 15, 15]], dtype=np.float32)
    iou = compute_iou_matrix(a, b)
    assert iou.shape == (2, 2)
    assert np.isclose(iou[0, 0], 1.0)
    assert np.isclose(iou[0, 1], 25.0 / 175.0, atol=1e-4)
    assert np.isclose(iou[1, 0], 0.0)


def test_compute_iou_empty() -> None:
    empty = np.empty((0, 4), dtype=np.float32)
    b = np.array([[0, 0, 10, 10]], dtype=np.float32)
    assert compute_iou_matrix(empty, b).shape == (0, 1)
    assert compute_iou_matrix(b, empty).shape == (1, 0)


def test_cosine_distance_matrix() -> None:
    e1 = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    e2 = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    dist = compute_cosine_distance_matrix(e1, e2)
    assert dist.shape == (2, 2)
    assert np.isclose(dist[0, 0], 0.0)
    assert np.isclose(dist[0, 1], 1.0)
    assert np.isclose(dist[1, 0], 1.0)


def test_fuse_cost_and_hungarian_assignment() -> None:
    iou = np.array([[0.85, 0.02], [0.05, 0.80]], dtype=np.float32)
    app = np.array([[0.10, 0.90], [0.85, 0.15]], dtype=np.float32)
    has_emb = np.array([True, True])

    cost = fuse_cost_matrices(
        iou_matrix=iou,
        app_dist_matrix=app,
        has_valid_emb=has_emb,
        iou_weight=0.5,
        appearance_weight=0.5,
        gating_iou_thresh=0.1,
    )
    # Off-diagonals gated out
    assert cost[0, 1] == INVALID_COST
    assert cost[1, 0] == INVALID_COST

    matches, un_r, un_c = linear_assignment(cost, cost_threshold=0.7)
    assert sorted(matches) == [(0, 0), (1, 1)]
    assert un_r == []
    assert un_c == []


def test_linear_assignment_rejects_above_threshold() -> None:
    cost = np.array([[0.9, 0.85], [0.88, 0.25]], dtype=np.float32)
    matches, un_r, un_c = linear_assignment(cost, cost_threshold=0.5)
    assert matches == [(1, 1)]
    assert un_r == [0]
    assert un_c == [0]


def test_track_appearance_distance_gallery() -> None:
    kf = BoxKalmanFilter()
    emb1 = np.zeros(2048, dtype=np.float32)
    emb1[0] = 1.0
    m, c = kf.initiate(np.array([0, 0, 50, 100]))
    trk = Track(track_id=1, mean=m, covariance=c, conf=0.9, embedding=emb1)

    det_embs = np.zeros((2, 2048), dtype=np.float32)
    det_embs[0, 0] = 1.0  # Identical
    det_embs[1, 1] = 1.0  # Orthogonal

    dist_mat, valid = compute_track_appearance_distance([trk], det_embs)
    assert valid.tolist() == [True]
    assert dist_mat is not None
    assert np.isclose(dist_mat[0, 0], 0.0, atol=1e-5)
    assert np.isclose(dist_mat[0, 1], 1.0, atol=1e-5)
