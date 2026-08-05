"""Alternative frame sources sharing the :class:`Camera` interface.

These exist so OmniVision can run — and be tested — with no webcam attached:
CI, headless servers, and dimension development all use them. Because they
expose the same ``read`` / ``start`` / ``release`` surface as
:class:`~omnivision.camera.capture.Camera`, the rest of the app is unaware of
the difference (dependency injection at the source boundary).
"""

from __future__ import annotations

import time
from pathlib import Path
from types import TracebackType

import cv2
import numpy as np

from omnivision.camera.capture import CameraError, CameraState, CameraStats
from omnivision.config.settings import CameraConfig
from omnivision.utils.image import mirror_horizontal
from omnivision.utils.logger import get_logger
from omnivision.utils.timing import FpsMeter
from omnivision.utils.types import Frame

logger = get_logger(__name__)


class SyntheticCamera:
    """Generates an animated test pattern instead of reading a device.

    The pattern deliberately contains smooth gradients, saturated colour, hard
    geometric edges and fine detail, because those are exactly the features that
    reveal whether a dimension's effect is working.
    """

    def __init__(self, config: CameraConfig | None = None) -> None:
        self._config = config or CameraConfig()
        self._fps_meter = FpsMeter(window=30)
        self._state = CameraState.IDLE
        self._frames = 0
        self._started = 0.0
        self._backdrop: Frame | None = None

    def start(self, *, timeout: float = 0.0) -> "SyntheticCamera":
        """Begin generating frames."""
        self._state = CameraState.LIVE
        self._started = time.perf_counter()
        width, height = self._config.resolution.as_tuple
        self._backdrop = self._build_backdrop(width, height)
        logger.info("Synthetic camera active at %s", self._config.resolution)
        return self

    def release(self) -> None:
        """Stop generating frames."""
        self._state = CameraState.STOPPED
        self._backdrop = None

    def __enter__(self) -> "SyntheticCamera":
        return self.start()

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.release()

    def read(self) -> Frame | None:
        """Return the next generated frame."""
        if self._state is not CameraState.LIVE or self._backdrop is None:
            return None

        elapsed = time.perf_counter() - self._started
        frame = self._backdrop.copy()
        self._animate(frame, elapsed)

        if self._config.mirror:
            frame = mirror_horizontal(frame)

        self._frames += 1
        self._fps_meter.tick()
        return frame

    def read_new(self) -> Frame | None:
        """Alias of :meth:`read`; every generated frame is new by definition."""
        return self.read()

    @staticmethod
    def _build_backdrop(width: int, height: int) -> Frame:
        """Render the static part of the pattern once, at startup."""
        frame = np.zeros((height, width, 3), dtype=np.uint8)

        # Vertical hue sweep gives every dimension some colour to work with.
        hue = np.linspace(0, 179, width, dtype=np.uint8)
        hsv = np.zeros((height, width, 3), dtype=np.uint8)
        hsv[:, :, 0] = hue[np.newaxis, :]
        hsv[:, :, 1] = 180
        hsv[:, :, 2] = np.linspace(60, 255, height, dtype=np.uint8)[:, np.newaxis]
        frame[:] = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

        # A checkerboard supplies hard edges for sketch/wireframe dimensions.
        tile = max(16, width // 24)
        ys, xs = np.mgrid[0:height, 0:width]
        checker = (((xs // tile) + (ys // tile)) % 2).astype(bool)
        frame[checker] = (frame[checker] * 0.55).astype(np.uint8)

        # Fine gradient strip exercises posterise/quantise dimensions.
        strip = slice(int(height * 0.86), int(height * 0.94))
        frame[strip] = np.linspace(0, 255, width, dtype=np.uint8)[np.newaxis, :, np.newaxis]

        return frame

    @staticmethod
    def _animate(frame: Frame, elapsed: float) -> None:
        """Draw the moving elements for this instant, in place."""
        height, width = frame.shape[:2]
        center_x = int(width * (0.5 + 0.32 * np.sin(elapsed * 0.9)))
        center_y = int(height * (0.5 + 0.22 * np.cos(elapsed * 1.3)))
        radius = max(24, int(min(width, height) * 0.16))

        # A bright disc: gives glow/thermal dimensions a clear hotspot.
        cv2.circle(frame, (center_x, center_y), radius, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(
            frame, (center_x, center_y), radius, (30, 30, 30), max(2, radius // 12), cv2.LINE_AA
        )

        # Rotating spokes read clearly through heavy stylisation.
        for index in range(6):
            angle = elapsed * 1.1 + index * (np.pi / 3)
            tip = (
                int(center_x + radius * 2.1 * np.cos(angle)),
                int(center_y + radius * 2.1 * np.sin(angle)),
            )
            cv2.line(frame, (center_x, center_y), tip, (20, 220, 255), 2, cv2.LINE_AA)

        cv2.putText(
            frame,
            "OMNIVISION TEST PATTERN",
            (int(width * 0.04), int(height * 0.1)),
            cv2.FONT_HERSHEY_DUPLEX,
            max(0.5, width / 1600),
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

    @property
    def state(self) -> CameraState:
        return self._state

    @property
    def is_live(self) -> bool:
        return self._state is CameraState.LIVE

    @property
    def resolution(self) -> tuple[int, int]:
        return self._config.resolution.as_tuple

    @property
    def stats(self) -> CameraStats:
        return CameraStats(
            state=self._state,
            fps=self._fps_meter.fps,
            frames_delivered=self._frames,
            resolution=self.resolution,
            backend="synthetic",
        )


class VideoFileCamera:
    """Replays a video file, looping forever.

    Lets a dimension be tuned against consistent footage rather than whatever
    the webcam happens to see — useful when comparing two implementations.
    """

    def __init__(self, path: str | Path, config: CameraConfig | None = None) -> None:
        self._path = Path(path)
        self._config = config or CameraConfig()
        self._capture: cv2.VideoCapture | None = None
        self._fps_meter = FpsMeter(window=30)
        self._state = CameraState.IDLE
        self._frames = 0
        self._resolution = (0, 0)

    def start(self, *, timeout: float = 5.0) -> "VideoFileCamera":
        """Open the video file.

        Raises:
            CameraError: if the file is missing or cannot be decoded.
        """
        if not self._path.exists():
            self._state = CameraState.FAILED
            raise CameraError(f"Video file not found: {self._path}")

        capture = cv2.VideoCapture(str(self._path))
        if not capture.isOpened():
            capture.release()
            self._state = CameraState.FAILED
            raise CameraError(f"Cannot decode video file: {self._path}")

        self._capture = capture
        self._resolution = (
            int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        )
        self._state = CameraState.LIVE
        logger.info(
            "Video source %s open at %dx%d", self._path.name, *self._resolution
        )
        return self

    def release(self) -> None:
        """Close the video file."""
        if self._capture is not None:
            self._capture.release()
            self._capture = None
        self._state = CameraState.STOPPED

    def __enter__(self) -> "VideoFileCamera":
        return self.start()

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.release()

    def read(self) -> Frame | None:
        """Return the next frame, rewinding to the start at end of file."""
        if self._capture is None or self._state is not CameraState.LIVE:
            return None

        ok, frame = self._capture.read()
        if not ok or frame is None:
            # Loop back to the beginning.
            self._capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = self._capture.read()
            if not ok or frame is None:
                logger.error("Video source %s yielded no frames", self._path.name)
                self._state = CameraState.FAILED
                return None

        if self._config.mirror:
            frame = mirror_horizontal(frame)
        self._frames += 1
        self._fps_meter.tick()
        return frame

    def read_new(self) -> Frame | None:
        """Alias of :meth:`read`."""
        return self.read()

    @property
    def state(self) -> CameraState:
        return self._state

    @property
    def is_live(self) -> bool:
        return self._state is CameraState.LIVE

    @property
    def resolution(self) -> tuple[int, int]:
        return self._resolution

    @property
    def stats(self) -> CameraStats:
        return CameraStats(
            state=self._state,
            fps=self._fps_meter.fps,
            frames_delivered=self._frames,
            resolution=self._resolution,
            backend="video-file",
        )
