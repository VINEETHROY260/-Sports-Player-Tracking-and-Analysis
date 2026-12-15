"""Cost matrix computation (IoU + cosine appearance) and Hungarian assignment."""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

from .track import Track

INVALID_COST = 1e5


def compute_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Compute pairwise IoU matrix between `(N, 4)` and `(M, 4)` `[x1, y1, x2, y2]` boxes."""
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.empty((len(boxes_a), len(boxes_b)), dtype=np.float32)

    a = np.asarray(boxes_a, dtype=np.float32)
    b = np.asarray(boxes_b, dtype=np.float32)

    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])

    inter_w = np.maximum(0.0, x2 - x1)
    inter_h = np.maximum(0.0, y2 - y1)
    inter_area = inter_w * inter_h

    area_a = np.maximum(0.0, a[:, 2] - a[:, 0]) * np.maximum(0.0, a[:, 3] - a[:, 1])
    area_b = np.maximum(0.0, b[:, 2] - b[:, 0]) * np.maximum(0.0, b[:, 3] - b[:, 1])

    union = area_a[:, None] + area_b[None, :] - inter_area
    iou = np.where(union > 1e-6, inter_area / np.maximum(union, 1e-6), 0.0)
    return iou.astype(np.float32)


def compute_cosine_distance_matrix(
    embeddings_a: np.ndarray,
    embeddings_b: np.ndarray,
) -> np.ndarray:
    """Compute pairwise cosine distance `1 - cos_sim` clipped to `[0, 1]`."""
    if len(embeddings_a) == 0 or len(embeddings_b) == 0:
        return np.empty((len(embeddings_a), len(embeddings_b)), dtype=np.float32)

    a = np.asarray(embeddings_a, dtype=np.float32)
    b = np.asarray(embeddings_b, dtype=np.float32)

    norms_a = np.linalg.norm(a, axis=1, keepdims=True)
    norms_b = np.linalg.norm(b, axis=1, keepdims=True)
    a_norm = np.where(norms_a > 1e-6, a / np.maximum(norms_a, 1e-6), 0.0)
    b_norm = np.where(norms_b > 1e-6, b / np.maximum(norms_b, 1e-6), 0.0)

    sim = a_norm @ b_norm.T
    dist = np.clip(1.0 - sim, 0.0, 1.0)
    return dist.astype(np.float32)


def compute_track_appearance_distance(
    tracks: Sequence[Track],
    det_embeddings: Optional[np.ndarray],
    use_gallery_min: bool = True,
) -> Tuple[Optional[np.ndarray], np.ndarray]:
    """Compute `(N_tracks, N_dets)` cosine distance matrix and valid-embedding mask.

    Returns:
        `(dist_matrix, has_valid_emb)` where `has_valid_emb` has shape `(N_tracks,)`
        indicating which tracks actually have stored Re-ID embeddings.
    """
    n_tracks = len(tracks)
    n_dets = 0 if det_embeddings is None else len(det_embeddings)
    if det_embeddings is None or n_tracks == 0 or n_dets == 0:
        return None, np.zeros((n_tracks,), dtype=bool)

    det_norms = np.linalg.norm(det_embeddings, axis=1)
    valid_dets = det_norms > 1e-6

    dist_matrix = np.ones((n_tracks, n_dets), dtype=np.float32)
    has_valid_emb = np.zeros((n_tracks,), dtype=bool)

    for i, trk in enumerate(tracks):
        if use_gallery_min:
            gal = trk.get_gallery_matrix()
            if gal is None:
                continue
            has_valid_emb[i] = True
            gal_dists = compute_cosine_distance_matrix(gal, det_embeddings)
            dist_matrix[i] = np.min(gal_dists, axis=0)
        else:
            if trk.ema_embedding is None:
                continue
            has_valid_emb[i] = True
            dist_matrix[i] = compute_cosine_distance_matrix(
                trk.ema_embedding[None, :], det_embeddings
            )[0]
        dist_matrix[i, ~valid_dets] = 1.0

    return dist_matrix, has_valid_emb


def fuse_cost_matrices(
    iou_matrix: np.ndarray,
    app_dist_matrix: Optional[np.ndarray],
    has_valid_emb: Optional[np.ndarray],
    iou_weight: float = 0.5,
    appearance_weight: float = 0.5,
    gating_iou_thresh: float = 0.1,
) -> np.ndarray:
    """Combine IoU distance (`1 - IoU`) and cosine appearance distance with IoU gating."""
    n_tracks, n_dets = iou_matrix.shape
    if n_tracks == 0 or n_dets == 0:
        return np.empty((n_tracks, n_dets), dtype=np.float32)

    iou_dist = 1.0 - iou_matrix

    if app_dist_matrix is None or has_valid_emb is None or appearance_weight <= 0.0:
        cost = iou_dist.copy()
    else:
        total_w = max(iou_weight + appearance_weight, 1e-6)
        w_iou = iou_weight / total_w
        w_app = appearance_weight / total_w

        cost = iou_dist.copy()
        valid_rows = np.asarray(has_valid_emb, dtype=bool)
        if np.any(valid_rows):
            cost[valid_rows] = (
                w_iou * iou_dist[valid_rows] + w_app * app_dist_matrix[valid_rows]
            )

    # Apply spatial IoU gate to prevent physically impossible jumps in Stage 1
    if gating_iou_thresh > 0.0:
        cost[iou_matrix < gating_iou_thresh] = INVALID_COST

    return cost.astype(np.float32)


def linear_assignment(
    cost_matrix: np.ndarray,
    cost_threshold: float,
) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
    """Solve optimal bipartite assignment via Hungarian algorithm (`linear_sum_assignment`).

    Pairs whose cost exceeds `cost_threshold` are rejected and returned as unmatched.
    """
    n_rows, n_cols = cost_matrix.shape
    if n_rows == 0 or n_cols == 0:
        return [], list(range(n_rows)), list(range(n_cols))

    safe_cost = np.where(np.isfinite(cost_matrix), cost_matrix, INVALID_COST)
    row_ind, col_ind = linear_sum_assignment(safe_cost)

    matches: List[Tuple[int, int]] = []
    matched_rows = set()
    matched_cols = set()

    for r, c in zip(row_ind, col_ind):
        if safe_cost[r, c] <= cost_threshold:
            matches.append((int(r), int(c)))
            matched_rows.add(int(r))
            matched_cols.add(int(c))

    unmatched_rows = [r for r in range(n_rows) if r not in matched_rows]
    unmatched_cols = [c for c in range(n_cols) if c not in matched_cols]
    return matches, unmatched_rows, unmatched_cols
