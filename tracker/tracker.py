"""Main multi-object sports tracker combining ByteTrack, Kalman/CMC, and ResNet Re-ID."""

from __future__ import annotations

import logging
from typing import Dict, List, Optional

import cv2
import numpy as np

from .camera_motion import CameraMotionCompensator
from .kalman import BoxKalmanFilter
from .matcher import (
    INVALID_COST,
    compute_iou_matrix,
    compute_track_appearance_distance,
    fuse_cost_matrices,
    linear_assignment,
)
from .reid import ReIDExtractor
from .track import Track

logger = logging.getLogger(__name__)


class SportsTracker:
    """Two-stage ByteTrack + Re-ID hybrid tracker with CMC and scene-cut handling."""

    def __init__(
        self,
        reid_extractor: Optional[ReIDExtractor] = None,
        cmc: Optional[CameraMotionCompensator] = None,
        kalman_filter: Optional[BoxKalmanFilter] = None,
        high_conf_thresh: float = 0.50,
        low_conf_thresh: float = 0.15,
        max_age: int = 60,
        min_hits: int = 3,
        iou_weight: float = 0.50,
        appearance_weight: float = 0.50,
        stage1_cost_thresh: float = 0.70,
        stage2_iou_thresh: float = 0.30,
        lost_reid_thresh: float = 0.35,
        gating_iou_thresh: float = 0.10,
        gallery_size: int = 30,
        ema_alpha: float = 0.90,
        min_conf_for_update: float = 0.50,
        max_occlusion_iou: float = 0.45,
        trail_length: int = 30,
        scene_cut_detection: bool = True,
        scene_cut_hist_thresh: float = 0.55,
        scene_cut_mode: str = "soft",
    ) -> None:
        self.reid_extractor = reid_extractor
        self.cmc = cmc
        self.kf = kalman_filter or BoxKalmanFilter()

        self.high_conf_thresh = float(high_conf_thresh)
        self.low_conf_thresh = float(low_conf_thresh)
        self.max_age = int(max_age)
        self.min_hits = max(1, int(min_hits))
        self.iou_weight = float(iou_weight)
        self.appearance_weight = float(appearance_weight)
        self.stage1_cost_thresh = float(stage1_cost_thresh)
        self.stage2_iou_thresh = float(stage2_iou_thresh)
        self.lost_reid_thresh = float(lost_reid_thresh)
        self.gating_iou_thresh = float(gating_iou_thresh)
        self.gallery_size = int(gallery_size)
        self.ema_alpha = float(ema_alpha)
        self.min_conf_for_update = float(min_conf_for_update)
        self.max_occlusion_iou = float(max_occlusion_iou)
        self.trail_length = int(trail_length)

        self.scene_cut_detection = bool(scene_cut_detection)
        self.scene_cut_hist_thresh = float(scene_cut_hist_thresh)
        self.scene_cut_mode = scene_cut_mode.lower()

        self.tracks: List[Track] = []
        self._next_id = 1
        self._prev_hist: Optional[np.ndarray] = None
        self.frame_count = 0

    def reset(self) -> None:
        """Reset all tracker state."""
        self.tracks.clear()
        self._next_id = 1
        self._prev_hist = None
        self.frame_count = 0
        if self.cmc is not None:
            self.cmc.reset()

    def _detect_scene_cut(self, frame_bgr: np.ndarray) -> bool:
        """Detect broadcast camera cut via HSV histogram Bhattacharyya distance."""
        if not self.scene_cut_detection or frame_bgr is None or frame_bgr.size == 0:
            return False

        small = cv2.resize(frame_bgr, (160, 90), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [32, 32], [0, 180, 0, 256])
        cv2.normalize(hist, hist, alpha=1.0, beta=0.0, norm_type=cv2.NORM_L1)

        is_cut = False
        if self._prev_hist is not None:
            dist = float(
                cv2.compareHist(self._prev_hist, hist, cv2.HISTCMP_BHATTACHARYYA)
            )
            if dist > self.scene_cut_hist_thresh:
                is_cut = True
                logger.info(
                    "Scene cut detected at frame %d (hist_dist=%.3f > %.3f, mode=%s)",
                    self.frame_count,
                    dist,
                    self.scene_cut_hist_thresh,
                    self.scene_cut_mode,
                )
        self._prev_hist = hist
        return is_cut

    def _handle_scene_cut(self) -> None:
        if self.cmc is not None:
            self.cmc.reset()
        if self.scene_cut_mode == "hard":
            self.tracks.clear()
        else:
            # Soft reset: drop tentative tracks, mark confirmed tracks LOST and zero velocities
            kept: List[Track] = []
            for trk in self.tracks:
                if trk.is_tentative():
                    continue
                trk.mark_lost()
                trk.mean[4:] = 0.0
                kept.append(trk)
            self.tracks = kept

    def _compute_embedding_update_mask(
        self,
        high_boxes: np.ndarray,
        high_scores: np.ndarray,
        all_boxes: np.ndarray,
    ) -> np.ndarray:
        """Skip Re-ID updates for low-confidence or heavily occluded boxes."""
        n_high = len(high_boxes)
        if n_high == 0:
            return np.zeros((0,), dtype=bool)

        valid = high_scores >= self.min_conf_for_update
        if len(all_boxes) > 1:
            iou_all = compute_iou_matrix(high_boxes, all_boxes)
            # Exclude self-IoU by inspecting overlap with any other distinct box
            for i in range(n_high):
                if not valid[i]:
                    continue
                # Find max IoU against all boxes except exact match with high_boxes[i]
                row = iou_all[i]
                # Mask out diagonal-equivalent (box identical to itself)
                diffs = np.max(np.abs(all_boxes - high_boxes[i]), axis=1)
                other_mask = diffs > 1e-3
                if np.any(other_mask):
                    max_other_iou = float(np.max(row[other_mask]))
                    if max_other_iou > self.max_occlusion_iou:
                        valid[i] = False
        return valid

    def _spawn_track(
        self,
        bbox: np.ndarray,
        conf: float,
        embedding: Optional[np.ndarray],
    ) -> Track:
        mean, cov = self.kf.initiate(bbox)
        trk = Track(
            track_id=self._next_id,
            mean=mean,
            covariance=cov,
            conf=conf,
            min_hits=self.min_hits,
            gallery_size=self.gallery_size,
            ema_alpha=self.ema_alpha,
            trail_length=self.trail_length,
            embedding=embedding,
        )
        self._next_id += 1
        return trk

    def update(
        self,
        frame_bgr: np.ndarray,
        boxes: np.ndarray,
        scores: np.ndarray,
    ) -> List[Track]:
        """Advance tracker by one frame and return confirmed active tracks."""
        self.frame_count += 1

        boxes_arr = (
            np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
            if boxes is not None and len(boxes) > 0
            else np.empty((0, 4), dtype=np.float32)
        )
        scores_arr = (
            np.asarray(scores, dtype=np.float32).reshape(-1)
            if scores is not None and len(scores) > 0
            else np.empty((0,), dtype=np.float32)
        )

        # 1. Scene-cut check
        if self._detect_scene_cut(frame_bgr):
            self._handle_scene_cut()

        # 2. Camera motion compensation + Kalman prediction
        warp = None
        if self.cmc is not None:
            warp = self.cmc.estimate(frame_bgr, boxes_arr)

        for trk in self.tracks:
            if warp is not None:
                trk.compensate_motion(self.kf, warp)
            trk.predict(self.kf)

        # 3. Partition detections into high-confidence and low-confidence tiers
        high_mask = scores_arr >= self.high_conf_thresh
        low_mask = (scores_arr >= self.low_conf_thresh) & (~high_mask)

        high_boxes = boxes_arr[high_mask]
        high_scores = scores_arr[high_mask]
        low_boxes = boxes_arr[low_mask]
        low_scores = scores_arr[low_mask]

        # 4. Extract Re-ID appearance embeddings for high-confidence detections
        high_embs: Optional[np.ndarray] = None
        if self.reid_extractor is not None and len(high_boxes) > 0:
            high_embs = self.reid_extractor.extract(frame_bgr, high_boxes)

        emb_update_mask = self._compute_embedding_update_mask(
            high_boxes, high_scores, boxes_arr
        )

        active_tracks = [t for t in self.tracks if not t.is_lost()]
        lost_tracks = [t for t in self.tracks if t.is_lost()]

        # 5. Stage 1: Active tracks vs high-confidence detections (IoU + Appearance)
        if active_tracks and len(high_boxes) > 0:
            active_boxes = np.stack([t.bbox for t in active_tracks], axis=0)
            iou_s1 = compute_iou_matrix(active_boxes, high_boxes)
            app_dist, has_emb = compute_track_appearance_distance(
                active_tracks, high_embs, use_gallery_min=False
            )
            cost_s1 = fuse_cost_matrices(
                iou_matrix=iou_s1,
                app_dist_matrix=app_dist,
                has_valid_emb=has_emb,
                iou_weight=self.iou_weight,
                appearance_weight=self.appearance_weight,
                gating_iou_thresh=self.gating_iou_thresh,
            )
            matches_s1, unmatched_active_idx, unmatched_high_idx = linear_assignment(
                cost_s1, self.stage1_cost_thresh
            )
        else:
            matches_s1 = []
            unmatched_active_idx = list(range(len(active_tracks)))
            unmatched_high_idx = list(range(len(high_boxes)))

        for trk_i, det_i in matches_s1:
            emb = high_embs[det_i] if high_embs is not None else None
            active_tracks[trk_i].update(
                self.kf,
                high_boxes[det_i],
                float(high_scores[det_i]),
                embedding=emb,
                update_embedding=bool(emb_update_mask[det_i]),
            )

        # 6. Stage 2: Remaining active CONFIRMED tracks vs low-confidence detections (IoU only)
        rem_confirmed_idx = [
            i for i in unmatched_active_idx if active_tracks[i].is_confirmed()
        ]
        still_unmatched_active_idx = [
            i for i in unmatched_active_idx if not active_tracks[i].is_confirmed()
        ]

        if rem_confirmed_idx and len(low_boxes) > 0:
            rem_tracks = [active_tracks[i] for i in rem_confirmed_idx]
            rem_boxes = np.stack([t.bbox for t in rem_tracks], axis=0)
            iou_s2 = compute_iou_matrix(rem_boxes, low_boxes)
            cost_s2 = 1.0 - iou_s2
            matches_s2, unmatched_s2_local, _ = linear_assignment(
                cost_s2, 1.0 - self.stage2_iou_thresh
            )
            for local_ti, det_i in matches_s2:
                trk = rem_tracks[local_ti]
                trk.update(
                    self.kf,
                    low_boxes[det_i],
                    float(low_scores[det_i]),
                    embedding=None,
                    update_embedding=False,
                )
            for local_ti in unmatched_s2_local:
                still_unmatched_active_idx.append(rem_confirmed_idx[local_ti])
        else:
            still_unmatched_active_idx.extend(rem_confirmed_idx)

        # 7. Stage 3: Lost-track recovery via Re-ID appearance matching
        if lost_tracks and unmatched_high_idx:
            rem_high_boxes = high_boxes[unmatched_high_idx]
            if high_embs is not None:
                rem_high_embs = high_embs[unmatched_high_idx]
                app_lost, has_lost_emb = compute_track_appearance_distance(
                    lost_tracks, rem_high_embs, use_gallery_min=True
                )
                if app_lost is not None and np.any(has_lost_emb):
                    app_lost[~has_lost_emb] = INVALID_COST
                    matches_lost, unmatched_lost_idx, unmatched_rem_high_local = (
                        linear_assignment(app_lost, self.lost_reid_thresh)
                    )
                else:
                    matches_lost = []
                    unmatched_lost_idx = list(range(len(lost_tracks)))
                    unmatched_rem_high_local = list(range(len(unmatched_high_idx)))
            else:
                # Fallback IoU recovery when Re-ID is disabled
                lost_boxes = np.stack([t.bbox for t in lost_tracks], axis=0)
                iou_lost = compute_iou_matrix(lost_boxes, rem_high_boxes)
                matches_lost, unmatched_lost_idx, unmatched_rem_high_local = (
                    linear_assignment(1.0 - iou_lost, 0.5)
                )

            for lost_i, local_det_i in matches_lost:
                orig_det_i = unmatched_high_idx[local_det_i]
                emb = high_embs[orig_det_i] if high_embs is not None else None
                lost_tracks[lost_i].update(
                    self.kf,
                    high_boxes[orig_det_i],
                    float(high_scores[orig_det_i]),
                    embedding=emb,
                    update_embedding=bool(emb_update_mask[orig_det_i]),
                )

            unmatched_high_idx = [
                unmatched_high_idx[idx] for idx in unmatched_rem_high_local
            ]
        else:
            unmatched_lost_idx = list(range(len(lost_tracks)))

        # 8. Lifecycle transitions and pruning
        next_tracks: List[Track] = []
        matched_or_kept_ids = set()

        for trk_i in range(len(active_tracks)):
            trk = active_tracks[trk_i]
            if trk_i in still_unmatched_active_idx:
                if trk.is_tentative():
                    continue  # Drop unconfirmed tentative tracks immediately
                trk.mark_lost()
            if trk.time_since_update <= self.max_age:
                next_tracks.append(trk)
                matched_or_kept_ids.add(trk.track_id)

        for lost_i, trk in enumerate(lost_tracks):
            if trk.track_id in matched_or_kept_ids:
                continue
            if lost_i not in unmatched_lost_idx:
                # Recovered in Stage 3
                next_tracks.append(trk)
            elif trk.time_since_update <= self.max_age:
                next_tracks.append(trk)

        # 9. Spawn new tentative tracks from remaining unmatched high-confidence detections
        for det_i in unmatched_high_idx:
            emb = (
                high_embs[det_i]
                if (high_embs is not None and emb_update_mask[det_i])
                else None
            )
            new_trk = self._spawn_track(
                high_boxes[det_i], float(high_scores[det_i]), emb
            )
            next_tracks.append(new_trk)

        self.tracks = next_tracks

        confirmed = [
            t for t in self.tracks if t.is_confirmed() and t.time_since_update == 0
        ]
        confirmed.sort(key=lambda t: t.track_id)
        return confirmed
