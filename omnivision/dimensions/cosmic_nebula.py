"""Cosmic Nebula - deep space galaxy hues with stellar aura."""

from __future__ import annotations

from typing import Any, Mapping

import cv2
import numpy as np

from omnivision.dimensions.base import Dimension, DimensionCategory, DimensionMeta
from omnivision.utils.image import ensure_bgr
from omnivision.utils.types import Frame


class CosmicNebulaDimension(Dimension):
    """Deep space galaxy dimension."""

    meta = DimensionMeta(
        slug="cosmic_nebula",
        name="Cosmic Nebula",
        description="Deep space indigo nebula with stellar aura",
        category=DimensionCategory.SURREAL,
        work_scale=0.75,
        tags=("cosmic", "nebula", "space", "stars"),
    )

    def __init__(self, **kwargs: Any) -> None:
        self._glow = 1.4
        super().__init__(**kwargs)

    def configure(self, options: Mapping[str, Any]) -> None:
        self._glow = float(options.get("glow", self._glow))

    def render(self, frame: Frame, elapsed: float) -> Frame:
        frame_bgr = ensure_bgr(frame)
        height, width = frame_bgr.shape[:2]

        # Invert and apply indigo/violet cosmic grading
        inverted = cv2.bitwise_not(frame_bgr)
        cosmic = np.zeros_like(frame_bgr)

        cosmic[:, :, 0] = cv2.add(inverted[:, :, 0], 80)   # Deep Indigo Blue
        cosmic[:, :, 1] = (inverted[:, :, 1] * 0.4).astype(np.uint8)
        cosmic[:, :, 2] = cv2.add(inverted[:, :, 2], 60)   # Cosmic Violet/Red

        # Add glowing aura
        blur = cv2.GaussianBlur(cosmic, (21, 21), 0)
        output = cv2.addWeighted(cosmic, 0.7, blur, 0.5 * self._glow, 0)
        return output
