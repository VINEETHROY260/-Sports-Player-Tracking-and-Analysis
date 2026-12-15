"""YOLO person detector wrapper with size filtering, ROI masking, batching, and FP16."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch

logger = logging.getLogger(__name__)


def select_device(preferred: str = "auto") -> str:
    """Select computation device in priority CUDA -> Apple MPS -> CPU."""
    pref = (preferred or "auto").strip().lower()

    if pref == "auto":
        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        return "cpu"

    if pref.startswith("cuda"):
        if torch.cuda.is_available():
            return pref
        logger.warning("CUDA requested (%s) but unavailable; falling back to CPU.", pref)
        return "cpu"

    if pref == "mps":
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        logger.warning("Apple MPS requested but unavailable; falling back to CPU.")
        return "cpu"

    if pref == "cpu":
        return "cpu"

    logger.warning("Unrecognized device '%s'; auto-selecting.", preferred)
    return select_device("auto")


@dataclass
class DetectionResult:
    """Container for per-frame person detections."""

    boxes: np.ndarray      # (N, 4) float32 [x1, y1, x2, y2]
    scores: np.ndarray     # (N,) float32
    class_ids: np.ndarray  # (N,) int32

    @classmethod
    def empty(cls) -> "DetectionResult":
        return cls(
            boxes=np.empty((0, 4), dtype=np.float32),
            scores=np.empty((0,), dtype=np.float32),
            class_ids=np.empty((0,), dtype=np.int32),
        )


class PersonDetector:
    """Ultralytics YOLO detector configured for sports person detection."""

    def __init__(
        self,
        model_path: str = "yolo11m.pt",
        device: str = "auto",
        fp16: bool = True,
        conf_thresh: float = 0.15,
        iou_thresh: float = 0.45,
        imgsz: int = 640,
        classes: Optional[Sequence[int]] = (0,),
        min_box_width: float = 14.0,
        min_box_height: float = 28.0,
        max_box_area_ratio: float = 0.45,
        min_aspect_ratio: float = 0.15,
        max_aspect_ratio: float = 1.60,
        roi_polygon: Optional[Sequence[Sequence[float]]] = None,
    ) -> None:
        self.model_path = model_path
        self.device = select_device(device)
        self.use_fp16 = bool(fp16 and self.device.startswith("cuda"))
        self.conf_thresh = float(conf_thresh)
        self.iou_thresh = float(iou_thresh)
        self.imgsz = int(imgsz)
        self.classes = list(classes) if classes is not None else [0]

        self.min_box_width = float(min_box_width)
        self.min_box_height = float(min_box_height)
        self.max_box_area_ratio = float(max_box_area_ratio)
        self.min_aspect_ratio = float(min_aspect_ratio)
        self.max_aspect_ratio = float(max_aspect_ratio)
        self.roi_polygon = (
            np.asarray(roi_polygon, dtype=np.float32)
            if roi_polygon is not None and len(roi_polygon) >= 3
            else None
        )

        self.model = self._load_model(model_path)

    def _load_model(self, model_path: str):
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise ImportError(
                "ultralytics is required for PersonDetector. "
                "Install it with: pip install ultralytics"
            ) from exc

        try:
            logger.info(
                "Loading YOLO model '%s' on device '%s' (fp16=%s)",
                model_path,
                self.device,
                self.use_fp16,
            )
            model = YOLO(model_path)
            model.to(self.device)
            return model
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load YOLO model '{model_path}' on device '{self.device}': {exc}"
            ) from exc

    def warmup(self, imgsz: Optional[int] = None) -> None:
        """Run a synthetic forward pass to warm up model kernels."""
        sz = int(imgsz or self.imgsz)
        dummy = np.zeros((sz, sz, 3), dtype=np.uint8)
        try:
            self.detect(dummy)
        except Exception as exc:
            logger.debug("Detector warmup failed safely: %s", exc)

    def get_roi_pixel_polygon(self, frame_shape: Tuple[int, int]) -> Optional[np.ndarray]:
        """Convert normalized or pixel ROI polygon to `int32` `(K, 2)` pixel coordinates."""
        if self.roi_polygon is None:
            return None
        h, w = frame_shape[:2]
        poly = self.roi_polygon.copy()
        if np.max(poly) <= 1.0:
            poly[:, 0] *= float(w)
            poly[:, 1] *= float(h)
        return np.round(poly).astype(np.int32)

    def _filter_detections(
        self,
        boxes: np.ndarray,
        scores: np.ndarray,
        class_ids: np.ndarray,
        frame_shape: Tuple[int, int],
    ) -> DetectionResult:
        if len(boxes) == 0:
            return DetectionResult.empty()

        h, w = frame_shape[:2]
        frame_area = float(max(h * w, 1))

        # Clamp boxes to frame boundaries
        boxes = boxes.copy()
        boxes[:, 0] = np.clip(boxes[:, 0], 0.0, float(w))
        boxes[:, 1] = np.clip(boxes[:, 1], 0.0, float(h))
        boxes[:, 2] = np.clip(boxes[:, 2], 0.0, float(w))
        boxes[:, 3] = np.clip(boxes[:, 3], 0.0, float(h))

        widths = boxes[:, 2] - boxes[:, 0]
        heights = boxes[:, 3] - boxes[:, 1]
        areas = widths * heights
        aspect_ratios = widths / np.maximum(heights, 1e-6)

        keep = (
            (widths >= self.min_box_width)
            & (heights >= self.min_box_height)
            & (areas <= self.max_box_area_ratio * frame_area)
            & (aspect_ratios >= self.min_aspect_ratio)
            & (aspect_ratios <= self.max_aspect_ratio)
        )

        roi_poly = self.get_roi_pixel_polygon(frame_shape)
        if roi_poly is not None and np.any(keep):
            roi_contour = roi_poly.reshape((-1, 1, 2))
            for idx in np.where(keep)[0]:
                foot_x = float(0.5 * (boxes[idx, 0] + boxes[idx, 2]))
                foot_y = float(boxes[idx, 3])
                if cv2.pointPolygonTest(roi_contour, (foot_x, foot_y), False) < 0:
                    keep[idx] = False

        if not np.any(keep):
            return DetectionResult.empty()

        return DetectionResult(
            boxes=boxes[keep].astype(np.float32),
            scores=scores[keep].astype(np.float32),
            class_ids=class_ids[keep].astype(np.int32),
        )

    def detect(self, frame_bgr: np.ndarray) -> DetectionResult:
        """Detect persons in a single BGR image."""
        if frame_bgr is None or frame_bgr.size == 0:
            return DetectionResult.empty()
        return self.detect_batch([frame_bgr])[0]

    def detect_batch(self, frames_bgr: List[np.ndarray]) -> List[DetectionResult]:
        """Detect persons in a batch of BGR frames."""
        if not frames_bgr:
            return []

        valid_indices = [
            i for i, f in enumerate(frames_bgr) if f is not None and f.size > 0
        ]
        outputs: List[DetectionResult] = [
            DetectionResult.empty() for _ in range(len(frames_bgr))
        ]
        if not valid_indices:
            return outputs

        valid_frames = [frames_bgr[i] for i in valid_indices]
        try:
            results = self.model.predict(
                source=valid_frames,
                conf=self.conf_thresh,
                iou=self.iou_thresh,
                imgsz=self.imgsz,
                classes=self.classes,
                half=self.use_fp16,
                device=self.device,
                verbose=False,
            )
        except Exception as exc:
            if self.use_fp16:
                logger.warning(
                    "FP16 YOLO inference failed (%s); retrying in FP32.", exc
                )
                self.use_fp16 = False
                results = self.model.predict(
                    source=valid_frames,
                    conf=self.conf_thresh,
                    iou=self.iou_thresh,
                    imgsz=self.imgsz,
                    classes=self.classes,
                    half=False,
                    device=self.device,
                    verbose=False,
                )
            else:
                raise RuntimeError(f"YOLO inference error: {exc}") from exc

        for out_idx, res in zip(valid_indices, results):
            frame_shape = frames_bgr[out_idx].shape[:2]
            if res.boxes is None or len(res.boxes) == 0:
                outputs[out_idx] = DetectionResult.empty()
                continue

            boxes = res.boxes.xyxy.detach().cpu().numpy().astype(np.float32)
            scores = res.boxes.conf.detach().cpu().numpy().astype(np.float32)
            cls_ids = res.boxes.cls.detach().cpu().numpy().astype(np.int32)
            outputs[out_idx] = self._filter_detections(
                boxes, scores, cls_ids, frame_shape
            )

        return outputs
