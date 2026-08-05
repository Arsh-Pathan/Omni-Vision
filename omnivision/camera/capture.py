"""Threaded webcam capture.

The grab loop runs on its own thread and always keeps only the newest frame.
That decoupling matters: a dimension that takes 80 ms to render must not stall
``VideoCapture.read()``, or the driver's internal buffer fills and every frame
arrives progressively later. The consumer simply asks for "whatever is current".

The camera also self-heals — if the device is unplugged or a read fails
repeatedly, a background reconnect kicks in while the app keeps running.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from enum import Enum
from types import TracebackType
from typing import Final

import cv2
import numpy as np

from omnivision.config.settings import CameraConfig
from omnivision.utils.image import mirror_horizontal
from omnivision.utils.logger import get_logger
from omnivision.utils.timing import FpsMeter
from omnivision.utils.types import Frame

logger = get_logger(__name__)

#: Consecutive failed reads before the feed is declared lost.
_FAILURE_THRESHOLD: Final = 15

#: Backend name -> OpenCV capture API preference.
_BACKENDS: Final[dict[str, int]] = {
    "auto": cv2.CAP_ANY,
    "any": cv2.CAP_ANY,
    "dshow": cv2.CAP_DSHOW,
    "msmf": cv2.CAP_MSMF,
    "v4l2": cv2.CAP_V4L2,
    "avfoundation": cv2.CAP_AVFOUNDATION,
    "gstreamer": cv2.CAP_GSTREAMER,
    "ffmpeg": cv2.CAP_FFMPEG,
}


class CameraState(str, Enum):
    """Lifecycle state of the capture device, surfaced in the HUD."""

    IDLE = "idle"
    CONNECTING = "connecting"
    LIVE = "live"
    RECONNECTING = "reconnecting"
    FAILED = "failed"
    STOPPED = "stopped"

    @property
    def is_healthy(self) -> bool:
        return self is CameraState.LIVE


class CameraError(RuntimeError):
    """Raised when the camera cannot be opened at all."""


@dataclass(slots=True)
class CameraStats:
    """Point-in-time snapshot of capture health, safe to read from any thread."""

    state: CameraState = CameraState.IDLE
    fps: float = 0.0
    frames_delivered: int = 0
    frames_dropped: int = 0
    reconnects: int = 0
    resolution: tuple[int, int] = (0, 0)
    backend: str = ""


class Camera:
    """Non-blocking webcam reader.

    Use as a context manager, or call :meth:`start` / :meth:`release` directly::

        with Camera(config) as cam:
            frame = cam.read()

    All public methods are thread-safe.
    """

    def __init__(self, config: CameraConfig | None = None) -> None:
        self._config = config or CameraConfig()
        self._capture: cv2.VideoCapture | None = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        #: Set once the first frame lands, so `start()` can wait for readiness.
        self._first_frame = threading.Event()
        self._lock = threading.Lock()
        self._frame: Frame | None = None
        #: Monotonic counter; lets consumers detect a genuinely new frame.
        self._frame_id = 0
        self._last_consumed_id = -1
        self._state = CameraState.IDLE
        self._fps_meter = FpsMeter(window=30)
        self._stats = CameraStats()

    # ------------------------------------------------------------------ #
    # Lifecycle
    # ------------------------------------------------------------------ #

    def start(self, *, timeout: float = 5.0) -> "Camera":
        """Open the device and begin grabbing frames.

        Args:
            timeout: Seconds to wait for the first frame. Startup continues in
                the background if it takes longer, so a slow camera does not
                block the UI.

        Raises:
            CameraError: if the device cannot be opened.
        """
        if self._thread is not None and self._thread.is_alive():
            logger.debug("Camera already running")
            return self

        self._set_state(CameraState.CONNECTING)
        self._stop.clear()
        self._first_frame.clear()

        self._capture = self._open_device()
        self._log_device_properties()

        self._thread = threading.Thread(
            target=self._grab_loop, name="omnivision-camera", daemon=True
        )
        self._thread.start()

        if self._first_frame.wait(timeout):
            self._set_state(CameraState.LIVE)
            logger.info(
                "Camera %d live at %dx%d (%s)",
                self._config.index,
                self._stats.resolution[0],
                self._stats.resolution[1],
                self._stats.backend,
            )
        else:
            logger.warning(
                "Camera %d opened but produced no frame within %.1fs; "
                "continuing in background",
                self._config.index,
                timeout,
            )
        return self

    def _open_device(self) -> cv2.VideoCapture:
        """Open the capture device, trying the configured backend then fallbacks."""
        requested = self._config.backend.lower()
        candidates: list[tuple[str, int]] = []

        if requested in _BACKENDS and requested not in {"auto", "any"}:
            candidates.append((requested, _BACKENDS[requested]))
        elif requested not in _BACKENDS:
            logger.warning("Unknown camera backend '%s'; using auto", requested)

        # Platform-preferred order. On Windows DirectShow is generally the most
        # reliable for consumer webcams, so try it before falling back to ANY.
        import sys

        if sys.platform == "win32":
            candidates += [("dshow", cv2.CAP_DSHOW), ("msmf", cv2.CAP_MSMF)]
        elif sys.platform == "darwin":
            candidates.append(("avfoundation", cv2.CAP_AVFOUNDATION))
        else:
            candidates.append(("v4l2", cv2.CAP_V4L2))
        candidates.append(("auto", cv2.CAP_ANY))

        seen: set[int] = set()
        errors: list[str] = []
        for name, api in candidates:
            if api in seen:
                continue
            seen.add(api)
            capture = cv2.VideoCapture(self._config.index, api)
            if capture.isOpened():
                self._stats.backend = name
                self._configure_device(capture)
                ok, test_frame = capture.read()
                if ok and test_frame is not None and test_frame.size > 0:
                    logger.debug("Opened camera %d via %s", self._config.index, name)
                    return capture

                # If requested configuration failed, try without custom resolution/fps
                capture.release()
                capture = cv2.VideoCapture(self._config.index, api)
                if capture.isOpened():
                    ok, test_frame = capture.read()
                    if ok and test_frame is not None and test_frame.size > 0:
                        self._stats.backend = name
                        logger.debug("Opened camera %d via %s (default settings)", self._config.index, name)
                        return capture
                capture.release()
            errors.append(name)

        # If requested index failed, attempt to find any working camera index (0..3)
        for fallback_idx in range(4):
            if fallback_idx == self._config.index:
                continue
            for name, api in candidates:
                capture = cv2.VideoCapture(fallback_idx, api)
                if capture.isOpened():
                    ok, test_frame = capture.read()
                    if ok and test_frame is not None and test_frame.size > 0:
                        logger.info(
                            "Camera index %d unavailable; auto-switched to working camera index %d via %s",
                            self._config.index,
                            fallback_idx,
                            name,
                        )
                        self._stats.backend = name
                        return capture
                    capture.release()

        self._set_state(CameraState.FAILED)
        raise CameraError(
            f"Cannot open camera index {self._config.index}. "
            f"Tried backends: {', '.join(errors)}. "
            "Check the device is connected, not in use by another application, "
            "and that camera permissions are granted."
        )

    def _configure_device(self, capture: cv2.VideoCapture) -> None:
        """Request resolution, FPS and a shallow driver buffer.

        Cameras routinely ignore these; the actual values are read back and
        logged rather than trusted.
        """
        width, height = self._config.resolution.as_tuple
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        capture.set(cv2.CAP_PROP_FPS, self._config.target_fps)
        # A 1-frame buffer keeps latency low; unsupported on some backends.
        capture.set(cv2.CAP_PROP_BUFFERSIZE, max(1, self._config.buffer_size))

    def _log_device_properties(self) -> None:
        """Record what the driver actually granted versus what we asked for."""
        if self._capture is None:
            return
        actual_w = int(self._capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_h = int(self._capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        actual_fps = self._capture.get(cv2.CAP_PROP_FPS)
        self._stats.resolution = (actual_w, actual_h)

        requested = self._config.resolution
        if (actual_w, actual_h) != requested.as_tuple:
            logger.info(
                "Camera negotiated %dx%d (requested %s)",
                actual_w,
                actual_h,
                requested,
            )
        logger.debug("Camera reports %.1f FPS", actual_fps)

    def release(self) -> None:
        """Stop the grab thread and close the device. Safe to call twice."""
        if self._thread is None and self._capture is None:
            return

        self._stop.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)
            if self._thread.is_alive():  # pragma: no cover - driver hang
                logger.warning("Camera thread did not stop cleanly")
        self._thread = None

        if self._capture is not None:
            self._capture.release()
            self._capture = None

        self._set_state(CameraState.STOPPED)
        logger.info(
            "Camera released after %d frames (%d dropped, %d reconnects)",
            self._stats.frames_delivered,
            self._stats.frames_dropped,
            self._stats.reconnects,
        )

    def __enter__(self) -> "Camera":
        return self.start()

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.release()

    # ------------------------------------------------------------------ #
    # Frame access
    # ------------------------------------------------------------------ #

    def read(self) -> Frame | None:
        """Return the most recent frame, or ``None`` if none is available yet.

        Never blocks. Returns a copy, so callers may mutate the result freely.
        """
        with self._lock:
            if self._frame is None:
                return None
            self._last_consumed_id = self._frame_id
            return self._frame.copy()

    def read_new(self) -> Frame | None:
        """Like :meth:`read`, but ``None`` when the frame was already consumed.

        Useful for skipping redundant processing when the render loop outpaces
        the camera.
        """
        with self._lock:
            if self._frame is None or self._frame_id == self._last_consumed_id:
                return None
            self._last_consumed_id = self._frame_id
            return self._frame.copy()

    @property
    def state(self) -> CameraState:
        """Current lifecycle state."""
        with self._lock:
            return self._state

    @property
    def is_live(self) -> bool:
        """True when frames are actively arriving."""
        return self.state is CameraState.LIVE

    @property
    def stats(self) -> CameraStats:
        """A snapshot of capture statistics."""
        with self._lock:
            return CameraStats(
                state=self._state,
                fps=self._fps_meter.fps,
                frames_delivered=self._stats.frames_delivered,
                frames_dropped=self._stats.frames_dropped,
                reconnects=self._stats.reconnects,
                resolution=self._stats.resolution,
                backend=self._stats.backend,
            )

    @property
    def resolution(self) -> tuple[int, int]:
        """Actual ``(width, height)`` being delivered."""
        with self._lock:
            return self._stats.resolution

    # ------------------------------------------------------------------ #
    # Grab thread
    # ------------------------------------------------------------------ #

    def _grab_loop(self) -> None:
        """Continuously pull frames until stopped, reconnecting as needed."""
        failures = 0
        # Cap the loop slightly above target FPS so we never spin the CPU on a
        # camera that delivers faster than we need.
        min_interval = 1.0 / (self._config.target_fps * 1.5)

        while not self._stop.is_set():
            started = time.perf_counter()
            capture = self._capture

            if capture is None or not capture.isOpened():
                if not self._reconnect():
                    break
                continue

            try:
                ok, frame = capture.read()
            except cv2.error as exc:  # pragma: no cover - driver-level failure
                logger.error("Camera read raised: %s", exc)
                ok, frame = False, None

            if not ok or frame is None or frame.size == 0:
                failures += 1
                self._stats.frames_dropped += 1
                if failures >= _FAILURE_THRESHOLD:
                    logger.warning(
                        "Camera produced %d consecutive bad reads; reconnecting",
                        failures,
                    )
                    if not self._reconnect():
                        break
                    failures = 0
                else:
                    # Brief backoff so a transient hiccup does not busy-spin.
                    time.sleep(0.01)
                continue

            failures = 0
            self._publish(frame)

            # Pace the loop to avoid needless CPU burn.
            elapsed = time.perf_counter() - started
            if elapsed < min_interval:
                time.sleep(min_interval - elapsed)

        logger.debug("Camera grab loop exited")

    def _publish(self, frame: Frame) -> None:
        """Mirror the frame if configured and make it the current one."""
        if self._config.mirror:
            frame = mirror_horizontal(frame)
        # Guarantee a contiguous BGR uint8 buffer for downstream effects.
        if frame.dtype != np.uint8:
            frame = np.clip(frame, 0, 255).astype(np.uint8)

        with self._lock:
            self._frame = frame
            self._frame_id += 1
            self._stats.frames_delivered += 1
            self._stats.resolution = (frame.shape[1], frame.shape[0])
            self._fps_meter.tick()
            if self._state is not CameraState.LIVE:
                self._state = CameraState.LIVE
        self._first_frame.set()

    def _reconnect(self) -> bool:
        """Attempt to reopen the device.

        Returns:
            True if the device is usable again, False if reconnection was
            abandoned (attempt limit reached or shutdown requested).
        """
        self._set_state(CameraState.RECONNECTING)
        if self._capture is not None:
            self._capture.release()
            self._capture = None

        attempt = 0
        limit = self._config.max_reconnect_attempts
        while not self._stop.is_set():
            attempt += 1
            self._stats.reconnects += 1
            logger.info(
                "Reconnecting to camera %d (attempt %d%s)",
                self._config.index,
                attempt,
                f"/{limit}" if limit else "",
            )
            try:
                self._capture = self._open_device()
                self._log_device_properties()
                logger.info("Camera %d reconnected", self._config.index)
                return True
            except CameraError as exc:
                logger.warning("Reconnect failed: %s", exc)

            if limit and attempt >= limit:
                logger.error(
                    "Giving up on camera %d after %d attempts",
                    self._config.index,
                    attempt,
                )
                self._set_state(CameraState.FAILED)
                return False

            # Interruptible sleep so shutdown stays responsive.
            if self._stop.wait(self._config.reconnect_delay):
                break
        return False

    def _set_state(self, state: CameraState) -> None:
        with self._lock:
            if self._state is not state:
                logger.debug("Camera state: %s -> %s", self._state.value, state.value)
                self._state = state
                self._stats.state = state


def list_available_cameras(max_index: int = 8) -> list[int]:
    """Probe indices ``0..max_index-1`` and return those that open.

    Handy for the ``--list-cameras`` CLI flag when the default device is wrong.
    Opening cameras is slow, so this is not used on the hot path.
    """
    found: list[int] = []
    for index in range(max_index):
        capture = cv2.VideoCapture(index, cv2.CAP_ANY)
        try:
            if capture.isOpened() and capture.read()[0]:
                found.append(index)
        finally:
            capture.release()
    return found
