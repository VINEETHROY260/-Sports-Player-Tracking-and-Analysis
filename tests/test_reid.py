"""Unit tests for ResNet50 ReIDExtractor."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tracker.reid import ReIDExtractor


def test_reid_extractor_shape_and_l2_normalization() -> None:
    extractor = ReIDExtractor(
        device="cpu",
        fp16=False,
        pretrained=False,
        input_size=(256, 128),
        batch_size=2,
    )
    rng = np.random.default_rng(0)
    frame = rng.integers(0, 255, size=(480, 640, 3), dtype=np.uint8)
    boxes = np.array(
        [
            [50, 50, 110, 200],
            [200, 100, 270, 280],
            [400, 80, 460, 240],
        ],
        dtype=np.float32,
    )

    embs = extractor.extract(frame, boxes)
    assert embs.shape == (3, 2048)
    assert embs.dtype == np.float32
    norms = np.linalg.norm(embs, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-4)

    # Identical crop should produce identical embedding (cosine similarity ~ 1.0)
    embs_repeat = extractor.extract(frame, boxes[:1])
    cos_sim = float(np.dot(embs[0], embs_repeat[0]))
    assert np.isclose(cos_sim, 1.0, atol=1e-5)


def test_reid_extractor_empty_and_degenerate_boxes() -> None:
    extractor = ReIDExtractor(
        device="cpu",
        fp16=False,
        pretrained=False,
    )
    frame = np.zeros((240, 320, 3), dtype=np.uint8)

    empty = extractor.extract(frame, np.empty((0, 4), dtype=np.float32))
    assert empty.shape == (0, 2048)

    # One degenerate zero-width box + one valid box
    boxes = np.array([[10, 10, 10, 50], [20, 20, 80, 160]], dtype=np.float32)
    embs = extractor.extract(frame, boxes)
    assert embs.shape == (2, 2048)
    assert np.isclose(np.linalg.norm(embs[0]), 0.0)
    assert np.isclose(np.linalg.norm(embs[1]), 1.0, atol=1e-4)
