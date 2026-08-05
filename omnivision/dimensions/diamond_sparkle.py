"""Glitter & Diamond Dust - sparkling diamond dust and glitter shimmer."""

from __future__ import annotations

import random
from typing import Any, Mapping

import cv2
import numpy as np

from omnivision.dimensions.base import Dimension, DimensionCategory, DimensionMeta
from omnivision.utils.image import ensure_bgr
from omnivision.utils.types import Frame


class DiamondSparkleDimension(Dimension):
    """Glitter & Diamond Dust Dimension."""

    meta = DimensionMeta(
        slug="diamond_sparkle",
        name="Glitter & Diamond Dust",
        description="Sparkling diamond dust particles and iridescent glitter shimmer",
        category=DimensionCategory.MATERIAL,
        work_scale=0.75,
        tags=("diamond", "glitter", "sparkle", "dust", "shimmer"),
    )

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)

    def render(self, frame: Frame, elapsed: float) -> Frame:
        bgr = ensure_bgr(frame)
        height, width = bgr.shape[:2]

        sparkle = bgr.copy()

        # Add glittering diamond flares
        for _ in range(40):
            sx = random.randint(0, width - 1)
            sy = random.randint(0, height - 1)

            # Bright white core
            cv2.circle(sparkle, (sx, sy), 2, (255, 255, 255), -1, cv2.LINE_AA)
            # Diamond flare cross
            cv2.line(sparkle, (sx - 8, sy), (sx + 8, sy), (255, 255, 255), 1, cv2.LINE_AA)
            cv2.line(sparkle, (sx, sy - 8), (sx, sy + 8), (255, 255, 255), 1, cv2.LINE_AA)

        bloom = cv2.GaussianBlur(sparkle, (9, 9), 0)
        return cv2.addWeighted(sparkle, 0.85, bloom, 0.35, 0)
