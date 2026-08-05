"""Matrix Code - digital stream of falling glyphs and green phosphor glow."""

from __future__ import annotations

import random
from typing import Any, Mapping

import cv2
import numpy as np

from omnivision.dimensions.base import Dimension, DimensionCategory, DimensionMeta
from omnivision.utils.image import ensure_bgr
from omnivision.utils.types import Frame


class MatrixCodeDimension(Dimension):
    """The Matrix - green digital stream and glowing edge code rain."""

    meta = DimensionMeta(
        slug="matrix_code",
        name="Matrix Code",
        description="Green digital data stream with edge matrix rain",
        category=DimensionCategory.DIGITAL,
        work_scale=0.75,
        tags=("matrix", "cyber", "green", "code"),
    )

    def __init__(self, **kwargs: Any) -> None:
        self._glow_strength = 1.6
        self._speed = 1.2
        super().__init__(**kwargs)

    def configure(self, options: Mapping[str, Any]) -> None:
        self._glow_strength = float(options.get("glow_strength", self._glow_strength))
        self._speed = float(options.get("speed", self._speed))

    def render(self, frame: Frame, elapsed: float) -> Frame:
        frame_bgr = ensure_bgr(frame)
        height, width = frame_bgr.shape[:2]

        # Convert to grayscale for edge and intensity extraction
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 40, 120)

        # Build green matrix phosphor channel
        matrix = np.zeros_like(frame_bgr)
        # Green channel gets edges + brightness boost
        matrix[:, :, 1] = cv2.add(gray, edges)
        matrix[:, :, 0] = (gray * 0.15).astype(np.uint8)  # slight blue tint
        matrix[:, :, 2] = (gray * 0.10).astype(np.uint8)  # minimal red

        # Add animated vertical digital rain scanlines
        y_coords = np.arange(height)[:, np.newaxis]
        rain_phase = (y_coords * 0.08 - elapsed * 10.0 * self._speed) % (2.0 * np.pi)
        rain_intensity = (np.sin(rain_phase) * 0.2 + 0.8)
        matrix[:, :, 1] = np.clip(matrix[:, :, 1] * rain_intensity, 0, 255).astype(np.uint8)

        # Subtle bloom on green channel
        bloom = cv2.GaussianBlur(matrix[:, :, 1], (15, 15), 0)
        matrix[:, :, 1] = cv2.addWeighted(matrix[:, :, 1], 0.7, bloom, 0.5 * self._glow_strength, 0)

        return matrix
