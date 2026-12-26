"""Live stream utilities: live-source detection, RTSP reconnect backoff, drop old frames."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable

import cv2
import numpy as np

logger = logging.getLogger(__name__)


def is_live_source(source: str | int) -> bool:
    """Return True only for real-time sources (camera index or RTSP/RTMP/HTTP stream)."""
    if isinstance(source, int):
        return True
    s = str(source).strip().lower()
    if s.isdigit():
        return True
    return s.startswith(("rtsp://", "rtsps://", "rtmp://", "http://", "https://"))


def compute_backoff_seconds(
    attempt: int,
    *,
    initial_backoff: float = 0.5,
    max_backoff: float = 30.0,
) -> float:
    """Exponential reconnect backoff capped at `max_backoff`."""
    return min(max_backoff, initial_backoff * (2.0 ** max(0, attempt)))


class ResilientVideoCapture:
    """Wraps cv2.VideoCapture with RTSP reconnect backoff and stale-frame dropping."""

    def __init__(
        self,
        source: str | int,
        *,
        max_reconnects: int = 5,
        initial_backoff: float = 0.5,
        max_backoff: float = 15.0,
        drop_stale_grabs: int = 2,
        sleep_fn: Callable[[float], None] = time.sleep,
        clock_fn: Callable[[], float] = time.perf_counter,
    ) -> None:
        self.source = int(source) if isinstance(source, str) and source.isdigit() else source
        self.is_live = is_live_source(self.source)
        self.max_reconnects = max_reconnects
        self.initial_backoff = initial_backoff
        self.max_backoff = max_backoff
        self.drop_stale_grabs = drop_stale_grabs
        self._sleep = sleep_fn
        self._clock = clock_fn
        self._start_wall = self._clock()
        self.cap = self._open()
        self.fps = float(self.cap.get(cv2.CAP_PROP_FPS) or 30.0)
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        self.dropped_frames = 0
        self.reconnect_count = 0
        self.last_timestamp_sec = 0.0
        self._frame_count = 0

    def _open(self) -> cv2.VideoCapture:
        cap = cv2.VideoCapture(self.source)
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video source: {self.source}")
        if self.is_live:
            # Minimize internal OpenCV buffer so old frames are dropped instead of lagging
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    def _update_timestamp(self) -> None:
        self._frame_count += 1
        if self.is_live:
            self.last_timestamp_sec = max(0.0, self._clock() - self._start_wall)
            return
        pos_msec = float(self.cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0)
        pts_sec = pos_msec / 1000.0
        if pts_sec > 0.0 and pts_sec >= self.last_timestamp_sec:
            self.last_timestamp_sec = pts_sec
        else:
            step = 1.0 / max(self.fps, 1.0)
            self.last_timestamp_sec = round(self._frame_count * step, 6)

    def read(self) -> tuple[bool, np.ndarray | None]:
        if self.is_live:
            # Drop buffered old frames before retrieving latest live frame
            for _ in range(max(0, self.drop_stale_grabs)):
                if self.cap.grab():
                    self.dropped_frames += 1
            ok, frame = self.cap.read()
            if ok:
                self._update_timestamp()
                return True, frame
            return self._reconnect_and_read()
        ok, frame = self.cap.read()
        if ok:
            self._update_timestamp()
        return ok, frame

    def _reconnect_and_read(self) -> tuple[bool, np.ndarray | None]:
        self.cap.release()
        for attempt in range(self.max_reconnects):
            delay = compute_backoff_seconds(
                attempt,
                initial_backoff=self.initial_backoff,
                max_backoff=self.max_backoff,
            )
            logger.warning(
                "Stream disconnected (%s). Reconnecting attempt %d/%d in %.2fs...",
                self.source,
                attempt + 1,
                self.max_reconnects,
                delay,
            )
            self._sleep(delay)
            try:
                self.cap = self._open()
                ok, frame = self.cap.read()
                if ok:
                    self.reconnect_count += 1
                    self._update_timestamp()
                    return True, frame
            except RuntimeError as exc:
                logger.warning("Reconnect attempt %d failed: %s", attempt + 1, exc)
        return False, None

    def release(self) -> None:
        self.cap.release()
