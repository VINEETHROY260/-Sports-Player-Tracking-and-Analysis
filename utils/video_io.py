
"""Unified video input/output handling for files, webcams, streams, folders, and YouTube."""

from __future__ import annotations

import logging
import queue
import re
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, List, Optional, Tuple, Union

import cv2
import numpy as np

logger = logging.getLogger(__name__)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def _natural_sort_key(path: Path) -> List[object]:
    parts = re.split(r"(\d+)", path.name)
    return [int(p) if p.isdigit() else p.lower() for p in parts]


def detect_source_type(source: Union[str, int]) -> str:
    """Identify input source category."""
    if isinstance(source, int):
        return "webcam"

    src = str(source).strip()

    if src.isdigit():
        return "webcam"

    lower = src.lower()

    if "youtube.com/" in lower or "youtu.be/" in lower:
        return "youtube"

    if lower.startswith(("rtsp://", "rtmp://", "http://", "https://")):
        return "stream"

    path = Path(src)

    if path.is_dir():
        return "image_folder"

    return "video_file"


def resolve_youtube_url(url: str) -> str:
    """Resolve a direct playable stream URL using yt-dlp."""
    try:
        import yt_dlp
    except ImportError as exc:
        raise ImportError(
            "yt-dlp is required for YouTube inputs. "
            "Install with: pip install yt-dlp"
        ) from exc

    ydl_opts = {
        "format": "best[ext=mp4][protocol^=http]/best[ext=mp4]/best",
        "quiet": True,
        "no_warnings": True,
        "noplaylist": True,
    }

    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=False)

            if not info:
                raise RuntimeError("No stream metadata returned by yt-dlp.")

            stream_url = info.get("url")

            if not stream_url and "formats" in info:
                for fmt in reversed(info["formats"]):
                    if fmt.get("url") and fmt.get("vcodec") != "none":
                        stream_url = fmt["url"]
                        break

            if not stream_url:
                raise RuntimeError("Could not locate a video stream URL.")

            return str(stream_url)

    except Exception as exc:
        raise RuntimeError(
            f"Failed to resolve YouTube URL '{url}': {exc}"
        ) from exc


@dataclass
class VideoMetadata:
    """Metadata describing the resolved video source."""

    source_type: str
    width: int
    height: int
    fps: float
    total_frames: Optional[int]
    rotation: int = 0
    is_live: bool = False


class VideoReader:
    """Unified, resilient frame reader."""

    def __init__(
        self,
        source: Union[str, int],
        frame_skip: int = 1,
        threaded: bool = True,
        queue_size: int = 32,
        resize_width: Optional[int] = None,
        max_frames: Optional[int] = None,
        default_fps: float = 30.0,
    ) -> None:

        self.raw_source = source
        self.frame_skip = max(1, int(frame_skip))
        self.threaded = bool(threaded)
        self.queue_size = max(2, int(queue_size))
        self.resize_width = int(resize_width) if resize_width else None
        self.max_frames = int(max_frames) if max_frames else None
        self.default_fps = float(default_fps)

        self.source_type = detect_source_type(source)

        self._cap: Optional[cv2.VideoCapture] = None
        self._image_paths: List[Path] = []

        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

        self._queue: queue.Queue[Optional[Tuple[int, np.ndarray]]] = (
            queue.Queue(maxsize=self.queue_size)
        )

        self.metadata = self._open()

    def _open(self) -> VideoMetadata:
        """Open the selected source and read its metadata."""

        # IMAGE FOLDER INPUT
        if self.source_type == "image_folder":

            folder = Path(str(self.raw_source))

            if not folder.exists():
                raise FileNotFoundError(
                    f"Image folder not found: {folder}"
                )

            if not folder.is_dir():
                raise NotADirectoryError(
                    f"Image source is not a folder: {folder}"
                )

            image_candidates = sorted(
                [
                    path for path in folder.iterdir()
                    if path.is_file()
                    and path.suffix.lower() in IMAGE_EXTENSIONS
                ],
                key=_natural_sort_key,
            )

            if not image_candidates:
                raise ValueError(
                    f"No image files found in folder: {folder}"
                )

            # Keep only images that OpenCV can successfully decode.
            valid_images = []
            first = None

            for path in image_candidates:
                image = cv2.imread(str(path))

                if image is None or image.size == 0:
                    logger.warning("Skipping corrupt image: %s", path)
                    continue

                valid_images.append(path)

                if first is None:
                    first = image

            if first is None or not valid_images:
                raise RuntimeError(
                    f"All images in folder '{folder}' failed to decode."
                )

            self._image_paths = valid_images

            # OpenCV image shape is (height, width, channels).
            height, width = first.shape[:2]

            # Apply optional resizing. This returns (width, height).
            width, height = self._target_dimensions(width, height)

            return VideoMetadata(
                source_type="image_folder",
                width=width,
                height=height,
                fps=self.default_fps / self.frame_skip,
                total_frames=len(self._image_paths),
                rotation=0,
                is_live=False,
            )

        # VIDEO / WEBCAM / STREAM INPUT
        capture_target: Union[str, int]
        is_live = False

        if self.source_type == "webcam":
            capture_target = int(str(self.raw_source))
            is_live = True

        elif self.source_type == "youtube":
            capture_target = resolve_youtube_url(str(self.raw_source))

        elif self.source_type == "stream":
            capture_target = str(self.raw_source)
            is_live = True

        else:
            path = Path(str(self.raw_source))

            if not path.exists():
                raise FileNotFoundError(
                    f"Video file not found: {path}"
                )

            capture_target = str(path)

        cap = cv2.VideoCapture(capture_target)

        if not cap.isOpened():
            cap.release()
            raise RuntimeError(
                f"Unable to open video source: {self.raw_source}"
            )

        self._cap = cap

        raw_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1280
        raw_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 720

        fps = float(cap.get(cv2.CAP_PROP_FPS))

        if not np.isfinite(fps) or fps <= 1.0 or fps > 240.0:
            fps = self.default_fps

        rotation = 0

        if hasattr(cv2, "CAP_PROP_ORIENTATION_META"):
            try:
                rot = int(cap.get(cv2.CAP_PROP_ORIENTATION_META))

                if rot in (90, 180, 270):
                    rotation = rot

            except Exception:
                rotation = 0

        if rotation in (90, 270):
            raw_w, raw_h = raw_h, raw_w

        width, height = self._target_dimensions(raw_w, raw_h)

        raw_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        total_frames = (
            None if (is_live or raw_total <= 0) else raw_total
        )

        return VideoMetadata(
            source_type=self.source_type,
            width=width,
            height=height,
            fps=fps / self.frame_skip,
            total_frames=total_frames,
            rotation=rotation,
            is_live=is_live,
        )

    def _target_dimensions(
        self,
        width: int,
        height: int,
    ) -> Tuple[int, int]:
        """Calculate output dimensions while preserving aspect ratio."""

        if (
            self.resize_width
            and width > 0
            and self.resize_width != width
        ):
            scale = self.resize_width / float(width)

            new_w = max(
                2,
                int(round(width * scale)) // 2 * 2
            )

            new_h = max(
                2,
                int(round(height * scale)) // 2 * 2
            )

            return new_w, new_h

        return max(2, width), max(2, height)

    def _transform_frame(self, frame: np.ndarray) -> np.ndarray:
        """Apply rotation and resizing to a frame."""

        if self.metadata.rotation == 90:
            frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)

        elif self.metadata.rotation == 180:
            frame = cv2.rotate(frame, cv2.ROTATE_180)

        elif self.metadata.rotation == 270:
            frame = cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)

        target_w = self.metadata.width
        target_h = self.metadata.height

        if (
            frame.shape[1] != target_w
            or frame.shape[0] != target_h
        ):
            frame = cv2.resize(
                frame,
                (target_w, target_h),
                interpolation=cv2.INTER_LINEAR,
            )

        return frame

    def _reader_worker(self) -> None:
        """Background worker for threaded video reading."""

        assert self._cap is not None

        raw_idx = 0
        yielded = 0
        consecutive_errors = 0
        max_errors = 30

        try:
            while not self._stop_event.is_set():

                ok, frame = self._cap.read()

                if not ok or frame is None or frame.size == 0:
                    consecutive_errors += 1

                    if (
                        not self.metadata.is_live
                        and consecutive_errors >= 3
                    ):
                        break

                    if consecutive_errors >= max_errors:
                        logger.warning(
                            "Stopping stream after %d consecutive corrupt/empty frames.",
                            consecutive_errors,
                        )
                        break

                    continue

                consecutive_errors = 0

                if raw_idx % self.frame_skip == 0:
                    processed = self._transform_frame(frame)

                    while not self._stop_event.is_set():
                        try:
                            self._queue.put(
                                (raw_idx, processed),
                                timeout=0.1,
                            )
                            break
                        except queue.Full:
                            continue

                    yielded += 1

                    if self.max_frames and yielded >= self.max_frames:
                        break

                raw_idx += 1

        finally:
            while not self._stop_event.is_set():
                try:
                    self._queue.put(None, timeout=0.1)
                    break
                except queue.Full:
                    continue

    def __iter__(self) -> Iterator[Tuple[int, np.ndarray]]:
        """Yield frame index and processed frame."""

        # IMAGE FOLDER READING
        if self.source_type == "image_folder":

            yielded = 0

            for idx, img_path in enumerate(self._image_paths):

                if self._stop_event.is_set():
                    break

                if idx % self.frame_skip != 0:
                    continue

                frame = cv2.imread(str(img_path))

                if frame is None or frame.size == 0:
                    logger.warning(
                        "Skipping corrupt image: %s",
                        img_path,
                    )
                    continue

                yield idx, self._transform_frame(frame)

                yielded += 1

                if self.max_frames and yielded >= self.max_frames:
                    break

            return

        # THREADED VIDEO READING
        if self.threaded:
            self._thread = threading.Thread(
                target=self._reader_worker,
                daemon=True,
            )
            self._thread.start()

            while True:
                item = self._queue.get()

                if item is None:
                    break

                yield item

            return

        # NON-THREADED VIDEO READING
        assert self._cap is not None

        raw_idx = 0
        yielded = 0
        consecutive_errors = 0

        while not self._stop_event.is_set():

            ok, frame = self._cap.read()

            if not ok or frame is None or frame.size == 0:
                consecutive_errors += 1

                if (
                    not self.metadata.is_live
                    and consecutive_errors >= 3
                ):
                    break

                if consecutive_errors >= 30:
                    break

                continue

            consecutive_errors = 0

            if raw_idx % self.frame_skip == 0:
                yield raw_idx, self._transform_frame(frame)

                yielded += 1

                if self.max_frames and yielded >= self.max_frames:
                    break

            raw_idx += 1

    def release(self) -> None:
        """Stop reader thread and release OpenCV capture handle."""

        self._stop_event.set()

        if (
            self._thread is not None
            and self._thread.is_alive()
        ):
            self._thread.join(timeout=2.0)

        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def __enter__(self) -> "VideoReader":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.release()


class VideoWriter:
    """Resilient OpenCV video writer with codec fallback."""

    def __init__(
        self,
        output_path: Union[str, Path],
        fps: float,
        frame_size: Tuple[int, int],
        codec: str = "mp4v",
    ) -> None:

        self.output_path = Path(output_path)

        self.output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.fps = max(float(fps), 1.0)

        self.width = int(frame_size[0])
        self.height = int(frame_size[1])

        if self.width <= 0 or self.height <= 0:
            raise ValueError("Video frame width and height must be positive.")

        self._writer: Optional[cv2.VideoWriter] = None

        for candidate in dict.fromkeys((codec, "mp4v", "avc1", "XVID")):

            fourcc = cv2.VideoWriter_fourcc(*candidate)

            writer = cv2.VideoWriter(
                str(self.output_path),
                fourcc,
                self.fps,
                (self.width, self.height),
            )

            if writer.isOpened():
                self._writer = writer

                logger.info(
                    "Writing annotated video to '%s' (%dx%d @ %.2f FPS, codec=%s)",
                    self.output_path,
                    self.width,
                    self.height,
                    self.fps,
                    candidate,
                )

                break

            writer.release()

        if self._writer is None:
            raise RuntimeError(
                f"Failed to initialize VideoWriter for '{self.output_path}'."
            )

    def write(self, frame_bgr: np.ndarray) -> None:
        """Write a frame, resizing it when necessary."""

        if self._writer is None:
            return

        if (
            frame_bgr.shape[1] != self.width
            or frame_bgr.shape[0] != self.height
        ):
            frame_bgr = cv2.resize(
                frame_bgr,
                (self.width, self.height),
            )

        self._writer.write(frame_bgr)

    def release(self) -> None:
        """Release the output video writer."""

        if self._writer is not None:
            self._writer.release()
            self._writer = None

    def __enter__(self) -> "VideoWriter":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.release()
