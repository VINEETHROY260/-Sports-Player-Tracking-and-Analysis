"""Global camera motion compensation using ORB keypoints or ECC alignment."""

from __future__ import annotations

import logging
from typing import Optional

import cv2
import numpy as np

logger = logging.getLogger(__name__)


class CameraMotionCompensator:
    """Estimates frame-to-frame global 2D affine camera motion for broadcast sports.

    Masks out detected foreground players so athlete movement does not corrupt
    background field/crowd motion estimation.
    """

    def __init__(
        self,
        enabled: bool = True,
        method: str = "orb",
        downscale: float = 0.5,
        max_features: int = 500,
        ransac_reproj_thresh: float = 3.0,
        ecc_iterations: int = 30,
        ecc_eps: float = 1e-4,
        mask_detections: bool = True,
    ) -> None:
        self.enabled = enabled
        self.method = method.lower()
        self.downscale = float(np.clip(downscale, 0.1, 1.0))
        self.max_features = int(max_features)
        self.ransac_reproj_thresh = float(ransac_reproj_thresh)
        self.ecc_iterations = int(ecc_iterations)
        self.ecc_eps = float(ecc_eps)
        self.mask_detections = mask_detections

        if self.method not in {"orb", "ecc"}:
            logger.warning("Unknown CMC method '%s'; defaulting to 'orb'.", self.method)
            self.method = "orb"

        self._orb = cv2.ORB_create(nfeatures=self.max_features)
        self._matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)

        self._prev_gray: Optional[np.ndarray] = None
        self._prev_kp = None
        self._prev_des: Optional[np.ndarray] = None
        self._prev_mask: Optional[np.ndarray] = None

    def reset(self) -> None:
        """Clear previous frame state (e.g., on camera cut)."""
        self._prev_gray = None
        self._prev_kp = None
        self._prev_des = None
        self._prev_mask = None

    @staticmethod
    def _identity_warp() -> np.ndarray:
        return np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)

    def _build_background_mask(
        self,
        shape_hw: tuple[int, int],
        det_boxes: Optional[np.ndarray],
        scale: float,
    ) -> Optional[np.ndarray]:
        if not self.mask_detections or det_boxes is None or len(det_boxes) == 0:
            return None
        h, w = shape_hw
        mask = np.full((h, w), 255, dtype=np.uint8)
        pad = max(2, int(8 * scale))
        for box in det_boxes:
            x1 = max(0, int(box[0] * scale) - pad)
            y1 = max(0, int(box[1] * scale) - pad)
            x2 = min(w, int(box[2] * scale) + pad)
            y2 = min(h, int(box[3] * scale) + pad)
            if x2 > x1 and y2 > y1:
                mask[y1:y2, x1:x2] = 0
        return mask

    def _is_valid_warp(self, warp: np.ndarray, orig_w: int, orig_h: int) -> bool:
        if warp.shape != (2, 3) or not np.all(np.isfinite(warp)):
            return False
        det = float(np.linalg.det(warp[:2, :2]))
        if det < 0.7 or det > 1.4:
            return False
        tx, ty = float(warp[0, 2]), float(warp[1, 2])
        if abs(tx) > 0.35 * orig_w or abs(ty) > 0.35 * orig_h:
            return False
        return True

    def estimate(
        self,
        frame_bgr: np.ndarray,
        det_boxes: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Estimate `(2, 3)` affine warp mapping previous frame -> current frame."""
        if not self.enabled or frame_bgr is None or frame_bgr.size == 0:
            return self._identity_warp()

        orig_h, orig_w = frame_bgr.shape[:2]
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        if self.downscale < 1.0:
            new_w = max(32, int(orig_w * self.downscale))
            new_h = max(32, int(orig_h * self.downscale))
            gray_small = cv2.resize(
                gray, (new_w, new_h), interpolation=cv2.INTER_AREA
            )
            scale_x = new_w / float(orig_w)
            scale_y = new_h / float(orig_h)
        else:
            gray_small = gray
            scale_x = 1.0
            scale_y = 1.0

        mask = self._build_background_mask(
            gray_small.shape[:2], det_boxes, 0.5 * (scale_x + scale_y)
        )

        if self.method == "ecc":
            return self._estimate_ecc(gray_small, mask, scale_x, scale_y, orig_w, orig_h)
        return self._estimate_orb(gray_small, mask, scale_x, scale_y, orig_w, orig_h)

    def _estimate_orb(
        self,
        gray_small: np.ndarray,
        mask: Optional[np.ndarray],
        scale_x: float,
        scale_y: float,
        orig_w: int,
        orig_h: int,
    ) -> np.ndarray:
        kp, des = self._orb.detectAndCompute(gray_small, mask)
        warp = self._identity_warp()

        if (
            self._prev_des is not None
            and des is not None
            and len(self._prev_kp) >= 8
            and len(kp) >= 8
        ):
            matches = self._matcher.match(self._prev_des, des)
            if len(matches) >= 8:
                matches = sorted(matches, key=lambda m: m.distance)
                keep = matches[: max(12, int(len(matches) * 0.7))]
                src_pts = np.float32(
                    [self._prev_kp[m.queryIdx].pt for m in keep]
                ).reshape(-1, 1, 2)
                dst_pts = np.float32([kp[m.trainIdx].pt for m in keep]).reshape(
                    -1, 1, 2
                )

                m_small, _ = cv2.estimateAffinePartial2D(
                    src_pts,
                    dst_pts,
                    method=cv2.RANSAC,
                    ransacReprojThreshold=self.ransac_reproj_thresh,
                )
                if m_small is not None:
                    candidate = m_small.astype(np.float32)
                    candidate[0, 2] /= scale_x
                    candidate[1, 2] /= scale_y
                    if self._is_valid_warp(candidate, orig_w, orig_h):
                        warp = candidate

        self._prev_gray = gray_small
        self._prev_kp = kp
        self._prev_des = des
        self._prev_mask = mask
        return warp

    def _estimate_ecc(
        self,
        gray_small: np.ndarray,
        mask: Optional[np.ndarray],
        scale_x: float,
        scale_y: float,
        orig_w: int,
        orig_h: int,
    ) -> np.ndarray:
        warp = self._identity_warp()
        if self._prev_gray is not None and self._prev_gray.shape == gray_small.shape:
            m_small = np.eye(2, 3, dtype=np.float32)
            criteria = (
                cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
                self.ecc_iterations,
                self.ecc_eps,
            )
            try:
                _, m_small = cv2.findTransformECC(
                    self._prev_gray,
                    gray_small,
                    m_small,
                    cv2.MOTION_AFFINE,
                    criteria,
                    inputMask=mask,
                )
                candidate = m_small.astype(np.float32)
                candidate[0, 2] /= scale_x
                candidate[1, 2] /= scale_y
                if self._is_valid_warp(candidate, orig_w, orig_h):
                    warp = candidate
            except cv2.error:
                warp = self._identity_warp()

        self._prev_gray = gray_small
        self._prev_mask = mask
        return warp
