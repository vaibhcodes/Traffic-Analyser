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
    ) -> None:
        self.source = int(source) if isinstance(source, str) and source.isdigit() else source
        self.is_live = is_live_source(self.source)
        self.max_reconnects = max_reconnects
        self.initial_backoff = initial_backoff
        self.max_backoff = max_backoff
        self.drop_stale_grabs = drop_stale_grabs
        self._sleep = sleep_fn
        self.cap = self._open()
        self.fps = float(self.cap.get(cv2.CAP_PROP_FPS) or 30.0)

    def _open(self) -> cv2.VideoCapture:
        cap = cv2.VideoCapture(self.source)
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video source: {self.source}")
        if self.is_live:
            # Minimize internal OpenCV buffer so old frames are dropped instead of lagging
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    def read(self) -> tuple[bool, np.ndarray | None]:
        if self.is_live:
            # Drop buffered old frames before retrieving latest live frame
            for _ in range(max(0, self.drop_stale_grabs)):
                self.cap.grab()
            ok, frame = self.cap.read()
            if ok:
                return True, frame
            return self._reconnect_and_read()
        return self.cap.read()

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
                    return True, frame
            except RuntimeError as exc:
                logger.warning("Reconnect attempt %d failed: %s", attempt + 1, exc)
        return False, None

    def release(self) -> None:
        self.cap.release()
