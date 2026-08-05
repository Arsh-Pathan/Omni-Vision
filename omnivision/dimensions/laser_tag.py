"""Laser Tag Arena - neon laser tag beams and glowing target vests."""

from __future__ import annotations

import math
from typing import Any, Mapping

import cv2
import numpy as np

from omnivision.dimensions.base import Dimension, DimensionCategory, DimensionMeta
from omnivision.utils.image import ensure_bgr
from omnivision.utils.types import Frame


class LaserTagDimension(Dimension):
    """Laser Tag Arena Dimension."""

    meta = DimensionMeta(
        slug="laser_tag",
        name="Laser Tag Arena",
        description="Neon laser tag arena with criss-crossing laser beams and glowing target vests",
        category=DimensionCategory.DIGITAL,
        work_scale=0.75,
        tags=("lasertag", "lasers", "arena", "neon", "game"),
    )

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)

    def render(self, frame: Frame, elapsed: float) -> Frame:
        bgr = ensure_bgr(frame)
        height, width = bgr.shape[:2]

        arena = (bgr * 0.35).astype(np.uint8)

        # Criss-crossing laser beams
        num_lasers = 8
        for i in range(num_lasers):
            y1 = int(height * 0.2 + (i * 50) % height)
            y2 = int(height * 0.8 - (i * 30) % height)
            x1 = 0 if i % 2 == 0 else width
            x2 = width if i % 2 == 0 else 0

            color = (0, 255, 255) if i % 2 == 0 else (255, 0, 200)
            cv2.line(arena, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)

        bloom = cv2.GaussianBlur(arena, (15, 15), 0)
        return cv2.addWeighted(arena, 0.8, bloom, 0.45, 0)
