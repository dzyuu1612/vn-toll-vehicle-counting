"""Live camera stream ingestion (`RTSP`/`RTMP`/`HTTP`/`Webcam`) and deterministic local video reader.

Key guarantees:
- Live streams (`rtsp://`, `rtsps://`, `rtmp://`, `rtmps://`, `http://`, `https://`, `webcam://0..8`)
  use a dedicated daemon thread that continuously drains the capture device and keeps only the
  single newest frame in a locked slot (zero lag buildup over 24/7 operation).
- Automatic disconnect recovery with exponential backoff (`1s -> 2s -> 4s -> ... -> 15s`).
- Local video files (`.mp4`, `.avi`, `.mov`, `.mkv`, etc.) read sequentially and deterministically
  without dropping frames so offline counting and tests stay 100% reproducible.
"""

from __future__ import annotations

import logging
import math
import os
import re
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import cv2
import numpy as np

logger = logging.getLogger(__name__)

LIVE_STREAM_SCHEMES: tuple[str, ...] = (
    "rtsp://",
    "rtsps://",
    "rtmp://",
    "rtmps://",
    "http://",
    "https://",
    "webcam://",
)
MAX_WEBCAM_INDEX: int = 8
_WEBCAM_PREFIX_RE = re.compile(r"^webcam://(.*)$", re.IGNORECASE)


def parse_webcam_index(source: str) -> int | None:
    """Parse ``webcam://0``..``webcam://8`` (case-insensitive) into an integer index.

    Returns ``None`` if ``source`` is not a ``webcam://`` URI.
    Raises ``ValueError`` if it is a ``webcam://`` URI with an invalid or out-of-range index.
    """
    raw = str(source).strip()
    match = _WEBCAM_PREFIX_RE.match(raw)
    if match is None:
        return None

    idx_str = match.group(1).strip()
    if not idx_str or not re.fullmatch(r"[+-]?\d+", idx_str):
        raise ValueError(
            f"Invalid webcam source '{source}': expected 'webcam://<index>' with integer 0..{MAX_WEBCAM_INDEX}."
        )

    idx = int(idx_str)
    if idx < 0 or idx > MAX_WEBCAM_INDEX:
        raise ValueError(
            f"Webcam index {idx} out of range for '{source}': must be between 0 and {MAX_WEBCAM_INDEX}."
        )
    return idx


def is_live_stream_source(source: str | Path) -> bool:
    """Return ``True`` for live network/webcam URIs, ``False`` for local video files."""
    normalized = str(source).strip().lower()
    return normalized.startswith(LIVE_STREAM_SCHEMES)


def resize_for_preview(frame_bgr: np.ndarray, max_width: int = 1280) -> np.ndarray:
    """Downscale a BGR frame to at most ``max_width`` while preserving aspect ratio.

    Frames whose width is already ``<= max_width`` are returned unchanged (no upscaling).
    """
    if max_width <= 0:
        raise ValueError(f"max_width must be positive, got {max_width}.")
    if frame_bgr is None or frame_bgr.ndim < 2 or frame_bgr.size == 0:
        raise ValueError("frame_bgr must be a non-empty image array.")

    height, width = frame_bgr.shape[:2]
    if width <= max_width:
        return frame_bgr

    scale = float(max_width) / float(width)
    target_w = int(max_width)
    target_h = max(1, int(round(height * scale)))
    return cv2.resize(frame_bgr, (target_w, target_h), interpolation=cv2.INTER_AREA)


def _safe_cap_prop(cap: Any, prop_id: int, default: float = 0.0) -> float:
    """Read an OpenCV VideoCapture property safely from real or mock captures."""
    getter = getattr(cap, "get", None)
    if not callable(getter):
        return default
    try:
        value = float(getter(prop_id))
    except Exception:
        return default
    if not math.isfinite(value) or value < 0.0:
        return default
    return value


def _safe_cap_release(cap: Any) -> None:
    """Release a VideoCapture safely without raising."""
    if cap is None:
        return
    releaser = getattr(cap, "release", None)
    if callable(releaser):
        try:
            releaser()
        except Exception:
            pass


class LatestFrameCameraReader:
    """Unified camera/video reader with latest-frame daemon thread for live streams.

    - Live streams (``rtsp://``, ``rtsps://``, ``rtmp://``, ``rtmps://``, ``http(s)://``,
      ``webcam://0..8``): a background daemon thread continuously reads frames and overwrites
      a single latest-frame slot (counting ``dropped_frames`` on overwrite) and auto-reconnects
      with exponential backoff on read error or disconnect.
    - Local video files: sequential deterministic ``cv2.VideoCapture`` reads with zero dropping.
    """

    def __init__(
        self,
        source: str | Path,
        *,
        capture_factory: Callable[[Any], Any] | None = None,
        backoff_initial_s: float = 1.0,
        backoff_max_s: float = 15.0,
        rtsp_buffer_size: int = 1,
        read_timeout_s: float = 2.0,
    ) -> None:
        if backoff_initial_s <= 0.0:
            raise ValueError(f"backoff_initial_s must be > 0, got {backoff_initial_s}.")
        if backoff_max_s < backoff_initial_s:
            raise ValueError(
                f"backoff_max_s ({backoff_max_s}) must be >= backoff_initial_s ({backoff_initial_s})."
            )

        self._source: str = str(source).strip()
        if not self._source:
            raise ValueError("Video/camera source must be non-empty.")

        self._webcam_index: int | None = parse_webcam_index(self._source)
        self._is_live: bool = is_live_stream_source(self._source)
        self._capture_factory = capture_factory
        self._backoff_initial_s = float(backoff_initial_s)
        self._backoff_max_s = float(backoff_max_s)
        self._rtsp_buffer_size = max(1, int(rtsp_buffer_size))
        self._default_timeout_s = max(0.0, float(read_timeout_s))

        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._stop_event = threading.Event()
        self._initial_attempt_done = threading.Event()

        self._thread: threading.Thread | None = None
        self._cap: Any = None
        self._opened: bool = False

        self._latest_frame: np.ndarray | None = None
        self._has_unread_frame: bool = False

        self._width: int = 0
        self._height: int = 0
        self._fps: float = 0.0
        self._total_frames: int = 0
        self._dropped_frames: int = 0
        self._reconnect_count: int = 0
        self._connected: bool = False

    # ------------------------------------------------------------------
    # Properties & Stats
    # ------------------------------------------------------------------
    @property
    def source(self) -> str:
        return self._source

    @property
    def is_live(self) -> bool:
        return self._is_live

    @property
    def width(self) -> int:
        with self._lock:
            return self._width

    @property
    def height(self) -> int:
        with self._lock:
            return self._height

    @property
    def fps(self) -> float:
        with self._lock:
            return self._fps

    @property
    def total_frames(self) -> int:
        with self._lock:
            return self._total_frames

    @property
    def dropped_frames(self) -> int:
        with self._lock:
            return self._dropped_frames

    @property
    def reconnect_count(self) -> int:
        with self._lock:
            return self._reconnect_count

    @property
    def connected(self) -> bool:
        with self._lock:
            return self._connected

    def stats(self) -> dict[str, Any]:
        """Return a thread-safe snapshot of reader metrics."""
        with self._lock:
            return {
                "source": self._source,
                "is_live": self._is_live,
                "connected": self._connected,
                "width": self._width,
                "height": self._height,
                "fps": self._fps,
                "total_frames": self._total_frames,
                "dropped_frames": self._dropped_frames,
                "reconnect_count": self._reconnect_count,
            }

    # ------------------------------------------------------------------
    # Context manager & Lifecycle
    # ------------------------------------------------------------------
    def __enter__(self) -> LatestFrameCameraReader:
        return self.open()

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.release()

    def _create_capture(self) -> Any:
        """Instantiate and configure an OpenCV capture (or custom capture_factory)."""
        target: Any = self._webcam_index if self._webcam_index is not None else self._source
        if self._capture_factory is not None:
            return self._capture_factory(target)

        if self._webcam_index is not None:
            if os.name == "nt":
                cap = cv2.VideoCapture(self._webcam_index, cv2.CAP_DSHOW)
                if cap is not None and cap.isOpened():
                    return cap
                _safe_cap_release(cap)
            return cv2.VideoCapture(self._webcam_index)

        cap = cv2.VideoCapture(self._source)
        if self._source.lower().startswith(("rtsp://", "rtsps://")) and cap is not None:
            try:
                cap.set(cv2.CAP_PROP_BUFFERSIZE, float(self._rtsp_buffer_size))
            except Exception:
                pass
        return cap

    def _update_metadata_from_cap(self, cap: Any) -> None:
        width = int(round(_safe_cap_prop(cap, cv2.CAP_PROP_FRAME_WIDTH, 0.0)))
        height = int(round(_safe_cap_prop(cap, cv2.CAP_PROP_FRAME_HEIGHT, 0.0)))
        fps = _safe_cap_prop(cap, cv2.CAP_PROP_FPS, 0.0)
        total = (
            0
            if self._is_live
            else int(round(_safe_cap_prop(cap, cv2.CAP_PROP_FRAME_COUNT, 0.0)))
        )
        with self._lock:
            if width > 0:
                self._width = width
            if height > 0:
                self._height = height
            if fps > 0.0:
                self._fps = fps
            if not self._is_live:
                self._total_frames = total

    def open(self) -> LatestFrameCameraReader:
        """Open the capture device (or start the live daemon reader thread)."""
        with self._lock:
            if self._opened:
                return self
            self._opened = True

        if not self._is_live:
            cap = self._create_capture()
            if cap is None or not cap.isOpened():
                _safe_cap_release(cap)
                with self._lock:
                    self._opened = False
                    self._connected = False
                raise RuntimeError(f"Cannot open video source: {self._source}")
            self._cap = cap
            self._update_metadata_from_cap(cap)
            with self._lock:
                self._connected = True
            return self

        self._stop_event.clear()
        self._initial_attempt_done.clear()
        thread_name = f"vn-camera-reader-{abs(hash(self._source)) % 10000:04d}"
        self._thread = threading.Thread(
            target=self._live_reader_loop,
            name=thread_name,
            daemon=True,
        )
        self._thread.start()
        self._initial_attempt_done.wait(timeout=min(2.0, max(0.2, self._default_timeout_s)))
        return self

    def _open_live_capture_once(self) -> Any:
        try:
            cap = self._create_capture()
        except Exception as exc:
            logger.warning("Failed to create capture for %s: %s", self._source, exc)
            return None

        if cap is None or not cap.isOpened():
            _safe_cap_release(cap)
            return None

        self._update_metadata_from_cap(cap)
        return cap

    def _live_reader_loop(self) -> None:
        """Continuously drain live stream into a single latest-frame slot with auto-reconnect."""
        backoff_s = self._backoff_initial_s
        cap = self._open_live_capture_once()
        with self._lock:
            self._connected = cap is not None
        self._initial_attempt_done.set()

        try:
            while not self._stop_event.is_set():
                if cap is None or not cap.isOpened():
                    _safe_cap_release(cap)
                    cap = None
                    with self._lock:
                        self._connected = False
                    if self._stop_event.wait(backoff_s):
                        break
                    with self._lock:
                        self._reconnect_count += 1
                    backoff_s = min(self._backoff_max_s, backoff_s * 2.0)
                    cap = self._open_live_capture_once()
                    continue

                try:
                    ok, frame = cap.read()
                except Exception as exc:
                    logger.warning("Capture read error on %s: %s", self._source, exc)
                    ok, frame = False, None

                if not ok or frame is None:
                    _safe_cap_release(cap)
                    cap = None
                    with self._lock:
                        self._connected = False
                    if self._stop_event.wait(backoff_s):
                        break
                    with self._lock:
                        self._reconnect_count += 1
                    backoff_s = min(self._backoff_max_s, backoff_s * 2.0)
                    cap = self._open_live_capture_once()
                    continue

                backoff_s = self._backoff_initial_s
                frame_h, frame_w = frame.shape[:2]
                with self._cond:
                    if self._has_unread_frame:
                        self._dropped_frames += 1
                    self._latest_frame = frame
                    self._has_unread_frame = True
                    self._connected = True
                    if self._width == 0:
                        self._width = int(frame_w)
                    if self._height == 0:
                        self._height = int(frame_h)
                    self._cond.notify_all()
        finally:
            _safe_cap_release(cap)
            with self._cond:
                self._connected = False
                self._cond.notify_all()

    def read(self, timeout_s: float = 2.0) -> tuple[bool, np.ndarray | None]:
        """Read the next frame (sequential for local files; latest-only for live streams)."""
        if not self._opened:
            self.open()

        if not self._is_live:
            if self._cap is None:
                return False, None
            ok, frame = self._cap.read()
            if not ok or frame is None:
                with self._lock:
                    self._connected = False
                return False, None
            frame_h, frame_w = frame.shape[:2]
            with self._lock:
                if self._width == 0:
                    self._width = int(frame_w)
                if self._height == 0:
                    self._height = int(frame_h)
            return True, frame

        deadline = time.monotonic() + max(0.0, float(timeout_s))
        with self._cond:
            while not self._has_unread_frame and not self._stop_event.is_set():
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    break
                self._cond.wait(timeout=remaining)

            if self._has_unread_frame and self._latest_frame is not None:
                frame = self._latest_frame
                self._has_unread_frame = False
                return True, frame
            return False, None

    def release(self) -> None:
        """Stop the background reader (if live) and release all capture resources."""
        self._stop_event.set()
        with self._cond:
            self._cond.notify_all()

        thread = self._thread
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=3.0)
        self._thread = None

        if self._cap is not None:
            _safe_cap_release(self._cap)
            self._cap = None

        with self._cond:
            self._latest_frame = None
            self._has_unread_frame = False
            self._connected = False
            self._opened = False
            self._cond.notify_all()


__all__ = [
    "LIVE_STREAM_SCHEMES",
    "LatestFrameCameraReader",
    "MAX_WEBCAM_INDEX",
    "is_live_stream_source",
    "parse_webcam_index",
    "resize_for_preview",
]
