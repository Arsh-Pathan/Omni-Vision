"""Tesla Lightning Storm - high-voltage Tesla coil with crackling purple/blue electric bolts."""

from __future__ import annotations

import math
import random
from typing import Any, Mapping

import cv2
import numpy as np

from omnivision.dimensions.base import Dimension, DimensionCategory, DimensionMeta
from omnivision.utils.image import ensure_bgr
from omnivision.utils.types import Frame


class LightningStormDimension(Dimension):
    """Tesla Lightning Storm Dimension."""

    meta = DimensionMeta(
        slug="lightning_storm",
        name="Tesla Lightning Storm",
        description="High-voltage Tesla coil with crackling electric bolts and purple plasma arcs",
        category=DimensionCategory.SURREAL,
        work_scale=0.75,
        tags=("lightning", "tesla", "electric", "plasma", "storm"),
    )

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)

    def render(self, frame: Frame, elapsed: float) -> Frame:
        bgr = ensure_bgr(frame)
        height, width = bgr.shape[:2]

        storm = (bgr * 0.4).astype(np.uint8)

        # Draw crackling electrical lightning bolts
        for _ in range(3):
            x1 = random.randint(0, width)
            y1 = 0
            x2 = random.randint(0, width)
            y2 = height

            curr_x, curr_y = x1, y1
            steps = 8
            for s in range(steps):
                next_y = int(y1 + (s + 1) * (height / steps))
                next_x = int(curr_x + random.randint(-35, 35))

                # Purple/blue electric bolt line
                cv2.line(storm, (curr_x, curr_y), (next_x, next_y), (255, 180, 200), 2, cv2.LINE_AA)
                cv2.line(storm, (curr_x, curr_y), (next_x, next_y), (255, 255, 255), 1, cv2.LINE_AA)
                curr_x, curr_y = next_x, next_y

        bloom = cv2.GaussianBlur(storm, (15, 15), 0)
        return cv2.addWeighted(storm, 0.8, bloom, 0.5, 0)
