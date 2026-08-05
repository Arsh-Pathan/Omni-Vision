"""Shared type aliases and protocols.

Keeping these in one leaf module (no OmniVision imports of its own) lets every
other package depend on it without creating cycles.
"""

from __future__ import annotations

from typing import Protocol, TypeAlias, runtime_checkable

import numpy as np

#: A BGR ``uint8`` image of shape ``(H, W, 3)`` — the currency of the pipeline.
Frame: TypeAlias = np.ndarray

#: A single-channel ``float32`` mask in ``[0, 1]``, shape ``(H, W)``.
Mask: TypeAlias = np.ndarray

#: An OpenCV colour, ordered blue-green-red.
BGRColor: TypeAlias = tuple[int, int, int]

#: ``(width, height)`` in pixels, matching OpenCV's argument order.
Size: TypeAlias = tuple[int, int]


@runtime_checkable
class FrameProcessor(Protocol):
    """Anything that maps a frame to a frame.

    Both dimensions and effect callables satisfy this, which is what lets the
    pipeline treat them interchangeably.
    """

    def process(self, frame: Frame) -> Frame:
        """Transform *frame* and return the result."""
        ...


@runtime_checkable
class Disposable(Protocol):
    """An object holding resources that must be released explicitly."""

    def release(self) -> None:
        """Free any held resources. Must be safe to call twice."""
        ...
