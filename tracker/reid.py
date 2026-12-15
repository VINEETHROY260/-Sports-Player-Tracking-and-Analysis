"""ResNet50 appearance embedding extractor for person re-identification."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import ResNet50_Weights, resnet50

from .detector import select_device

logger = logging.getLogger(__name__)

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def build_resnet50_backbone(
    pretrained: bool = True,
    weights_path: Optional[str] = None,
) -> nn.Module:
    """Create a ResNet50 feature extractor outputting 2048-d embeddings.

    Args:
        pretrained: Load torchvision ImageNet pretrained weights when `weights_path` is None.
        weights_path: Optional checkpoint path from custom fine-tuning.
    """
    try:
        weights = ResNet50_Weights.DEFAULT if (pretrained and not weights_path) else None
        model = resnet50(weights=weights)
    except Exception as exc:
        if pretrained and not weights_path:
            logger.warning(
                "Could not load ImageNet weights (%s); initializing random ResNet50.",
                exc,
            )
            model = resnet50(weights=None)
        else:
            raise

    model.fc = nn.Identity()

    if weights_path:
        ckpt_file = Path(weights_path)
        if not ckpt_file.exists():
            raise FileNotFoundError(f"Re-ID weights file not found: {weights_path}")
        checkpoint = torch.load(str(ckpt_file), map_location="cpu", weights_only=True)
        if isinstance(checkpoint, dict):
            state_dict = (
                checkpoint.get("model_state_dict")
                or checkpoint.get("state_dict")
                or checkpoint
            )
        else:
            state_dict = checkpoint

        cleaned = {}
        for k, v in state_dict.items():
            name = k
            for prefix in ("module.", "backbone."):
                if name.startswith(prefix):
                    name = name[len(prefix) :]
            if not name.startswith("fc.") and not name.startswith("classifier."):
                cleaned[name] = v

        missing, unexpected = model.load_state_dict(cleaned, strict=False)
        logger.info(
            "Loaded Re-ID weights from '%s' (missing=%d, unexpected=%d)",
            weights_path,
            len(missing),
            len(unexpected),
        )

    return model


class ReIDExtractor:
    """Extracts 2048-d L2-normalised appearance embeddings from bounding box crops."""

    EMBEDDING_DIM = 2048

    def __init__(
        self,
        device: str = "auto",
        fp16: bool = True,
        pretrained: bool = True,
        weights_path: Optional[str] = None,
        input_size: Tuple[int, int] = (256, 128),
        batch_size: int = 32,
    ) -> None:
        self.device = select_device(device)
        self.use_fp16 = bool(fp16 and self.device.startswith("cuda"))
        self.input_h = int(input_size[0])
        self.input_w = int(input_size[1])
        self.batch_size = max(1, int(batch_size))

        try:
            self.model = build_resnet50_backbone(
                pretrained=pretrained, weights_path=weights_path
            )
            self.model.eval()
            self.model.to(self.device)
            if self.use_fp16:
                self.model.half()
        except Exception as exc:
            raise RuntimeError(f"Failed to initialize ReIDExtractor: {exc}") from exc

        logger.info(
            "ReIDExtractor ready (backbone=resnet50, device=%s, fp16=%s, size=%dx%d)",
            self.device,
            self.use_fp16,
            self.input_h,
            self.input_w,
        )

    def _preprocess_crop(self, crop_bgr: np.ndarray) -> np.ndarray:
        """Resize, BGR->RGB convert, and ImageNet-normalise a single crop to CHW float32."""
        resized = cv2.resize(
            crop_bgr,
            (self.input_w, self.input_h),
            interpolation=cv2.INTER_LINEAR,
        )
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        normed = (rgb - IMAGENET_MEAN) / IMAGENET_STD
        return np.transpose(normed, (2, 0, 1)).astype(np.float32)

    @torch.inference_mode()
    def extract(self, frame_bgr: np.ndarray, boxes: np.ndarray) -> np.ndarray:
        """Extract `(N, 2048)` L2-normalised embeddings for `[x1, y1, x2, y2]` boxes."""
        n_boxes = 0 if boxes is None else len(boxes)
        if n_boxes == 0 or frame_bgr is None or frame_bgr.size == 0:
            return np.empty((n_boxes, self.EMBEDDING_DIM), dtype=np.float32)

        h, w = frame_bgr.shape[:2]
        embeddings = np.zeros((n_boxes, self.EMBEDDING_DIM), dtype=np.float32)

        valid_indices: List[int] = []
        preprocessed: List[np.ndarray] = []

        for idx, box in enumerate(boxes):
            x1 = max(0, int(np.floor(box[0])))
            y1 = max(0, int(np.floor(box[1])))
            x2 = min(w, int(np.ceil(box[2])))
            y2 = min(h, int(np.ceil(box[3])))
            if x2 - x1 < 2 or y2 - y1 < 2:
                continue
            crop = frame_bgr[y1:y2, x1:x2]
            if crop.size == 0:
                continue
            preprocessed.append(self._preprocess_crop(crop))
            valid_indices.append(idx)

        if not preprocessed:
            return embeddings

        for start in range(0, len(preprocessed), self.batch_size):
            batch_np = np.stack(preprocessed[start : start + self.batch_size], axis=0)
            tensor = torch.from_numpy(batch_np).to(self.device, non_blocking=True)
            if self.use_fp16:
                tensor = tensor.half()

            feats = self.model(tensor)
            feats = F.normalize(feats.float(), p=2, dim=1)
            feats_np = feats.detach().cpu().numpy().astype(np.float32)

            batch_indices = valid_indices[start : start + self.batch_size]
            for local_i, orig_i in enumerate(batch_indices):
                embeddings[orig_i] = feats_np[local_i]

        return embeddings
