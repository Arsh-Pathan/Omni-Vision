"""Kaleidoscope Portal - 8-fold symmetrical kaleidoscope optical refraction."""

from __future__ import annotations

import math
from typing import Any, Mapping

import cv2
import numpy as np

from omnivision.dimensions.base import Dimension, DimensionCategory, DimensionMeta
from omnivision.utils.image import ensure_bgr
from omnivision.utils.types import Frame


class KaleidoscopeDimension(Dimension):
    """Kaleidoscope Portal Dimension."""

    meta = DimensionMeta(
        slug="kaleidoscope",
        name="Kaleidoscope Portal",
        description="8-fold symmetrical kaleidoscope mirror refraction with rotating geometry",
        category=DimensionCategory.GEOMETRIC,
        work_scale=0.75,
        tags=("kaleidoscope", "mirror", "symmetry", "refraction", "geometry"),
    )

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)

    def render(self, frame: Frame, elapsed: float) -> Frame:
        bgr = ensure_bgr(frame)
        height, width = bgr.shape[:2]

        # Crop central square quadrant
        min_dim = min(height, width)
        cy, cx = height // 2, width // 2
        square = bgr[cy - min_dim // 2 : cy + min_dim // 2, cx - min_dim // 2 : cx + min_dim // 2]

        # Create 4-quadrant mirror reflection
        top_left = square[: min_dim // 2, : min_dim // 2]
        top_right = cv2.flip(top_left, 1)
        bottom_left = cv2.flip(top_left, 0)
        bottom_right = cv2.flip(top_left, -1)

        top = np.hstack([top_left, top_right])
        bottom = np.hstack([bottom_left, bottom_right])
        k_square = np.vstack([top, bottom])

        # Resize back to full frame
        output = cv2.resize(k_square, (width, height), interpolation=cv2.INTER_LINEAR)
        return output
