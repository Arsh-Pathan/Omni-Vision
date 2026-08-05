"""Quantum Datamosh Glitch - RGB channel tearing and corrupted video datamoshing artifacts."""

from __future__ import annotations

import math
import random
from typing import Any, Mapping

import cv2
import numpy as np

from omnivision.dimensions.base import Dimension, DimensionCategory, DimensionMeta
from omnivision.utils.image import ensure_bgr
from omnivision.utils.types import Frame


def apply_rgb_shift(bgr: np.ndarray, shift: tuple[int, int]) -> np.ndarray:
    b, g, r = cv2.split(bgr)
    dx, dy = shift
    b = np.roll(b, (dy, dx), axis=(0, 1))
    r = np.roll(r, (-dy, -dx), axis=(0, 1))
    return cv2.merge([b, g, r])


class GlitchDatastreamDimension(Dimension):
    """Quantum Datamosh Glitch Dimension."""

    meta = DimensionMeta(
        slug="glitch_datastream",
        name="Quantum Datamosh Glitch",
        description="RGB channel tearing, corrupted datamoshing artifacts and video feedback loops",
        category=DimensionCategory.DIGITAL,
        work_scale=0.75,
        tags=("glitch", "datamosh", "cyber", "tear", "corrupted"),
    )

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)

    def render(self, frame: Frame, elapsed: float) -> Frame:
        bgr = ensure_bgr(frame)
        height, width = bgr.shape[:2]

        # Extreme RGB channel displacement
        shift_amount = int(12 + 8 * math.sin(elapsed * 10.0))
        glitched = apply_rgb_shift(bgr, (shift_amount, -shift_amount))

        # Horizontal datamosh block tears
        for _ in range(5):
            y_start = random.randint(0, height - 30)
            h_block = random.randint(10, 30)
            x_shift = random.randint(-40, 40)

            block = glitched[y_start : y_start + h_block, :]
            glitched[y_start : y_start + h_block, :] = np.roll(block, x_shift, axis=1)

        # Color invert band on heavy glitch pulses
        if random.random() < 0.25:
            band_y = random.randint(0, height - 40)
            glitched[band_y : band_y + 20, :] = cv2.bitwise_not(glitched[band_y : band_y + 20, :])

        return glitched
