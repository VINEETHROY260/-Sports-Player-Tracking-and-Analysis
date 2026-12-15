"""Unit tests for unified video I/O handling."""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.video_io import VideoReader, VideoWriter, detect_source_type


def test_detect_source_type(tmp_path: Path) -> None:
    assert detect_source_type(0) == "webcam"
    assert detect_source_type("0") == "webcam"
    assert detect_source_type("https://www.youtube.com/watch?v=dQw4w9WgXcQ") == "youtube"
    assert detect_source_type("https://youtu.be/dQw4w9WgXcQ") == "youtube"
    assert detect_source_type("rtsp://192.168.1.10:554/stream") == "stream"
    assert detect_source_type("http://example.com/live.m3u8") == "stream"
    assert detect_source_type(str(tmp_path)) == "image_folder"
    assert detect_source_type(str(tmp_path / "match.mp4")) == "video_file"


def test_image_folder_reader_and_corrupt_skip(tmp_path: Path) -> None:
    for i in range(6):
        img = np.full((120, 160, 3), i * 30, dtype=np.uint8)
        cv2.imwrite(str(tmp_path / f"frame_{i:02d}.png"), img)
    # Write a corrupt image file that should be skipped gracefully
    (tmp_path / "frame_99_corrupt.png").write_bytes(b"not-a-valid-png")

    with VideoReader(str(tmp_path), frame_skip=2, threaded=False) as reader:
        assert reader.metadata.source_type == "image_folder"
        assert reader.metadata.width == 160
        assert reader.metadata.height == 120
        frames = list(reader)

    # Indices 0, 2, 4 (frame_skip=2); corrupt index 6 skipped
    assert [idx for idx, _ in frames] == [0, 2, 4]


def test_video_writer_and_reader_roundtrip(tmp_path: Path) -> None:
    video_path = tmp_path / "synthetic.avi"
    with VideoWriter(video_path, fps=15.0, frame_size=(160, 120), codec="XVID") as writer:
        for i in range(5):
            frame = np.full((120, 160, 3), i * 40, dtype=np.uint8)
            writer.write(frame)

    assert video_path.exists()
    with VideoReader(str(video_path), threaded=True) as reader:
        assert reader.metadata.source_type == "video_file"
        frames = list(reader)

    assert len(frames) == 5
    assert frames[0][1].shape == (120, 160, 3)
