"""Frame sources: live webcam, synthetic pattern and video file playback."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from omnivision.camera.capture import (
    Camera,
    CameraError,
    CameraState,
    CameraStats,
    list_available_cameras,
)
from omnivision.camera.sources import SyntheticCamera, VideoFileCamera
from omnivision.utils.types import Frame

__all__ = [
    "Camera",
    "CameraError",
    "CameraState",
    "CameraStats",
    "FrameSource",
    "SyntheticCamera",
    "VideoFileCamera",
    "list_available_cameras",
]


@runtime_checkable
class FrameSource(Protocol):
    """The contract every frame source satisfies.

    The application depends on this protocol rather than a concrete class, so a
    webcam, a test pattern or a video file are interchangeable. Future sources
    (network streams, multiple cameras, VR passthrough) only need to match it.
    """

    def start(self, *, timeout: float = ...) -> "FrameSource":
        """Begin producing frames and return self."""
        ...

    def release(self) -> None:
        """Release underlying resources. Must be safe to call twice."""
        ...

    def read(self) -> Frame | None:
        """Return the current frame, or ``None`` if unavailable."""
        ...

    def read_new(self) -> Frame | None:
        """Return the frame only if it has not been consumed yet."""
        ...

    @property
    def is_live(self) -> bool:
        """True while frames are actively arriving."""
        ...

    @property
    def state(self) -> CameraState:
        """Current lifecycle state."""
        ...

    @property
    def stats(self) -> CameraStats:
        """Snapshot of source statistics."""
        ...

    @property
    def resolution(self) -> tuple[int, int]:
        """Actual ``(width, height)`` being produced."""
        ...
