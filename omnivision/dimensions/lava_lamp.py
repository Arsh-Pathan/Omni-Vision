"""Lava Lamp Fluid - 70s groovy rising lava lamp liquid wax blobs."""

from __future__ import annotations

import math
from typing import Any, Mapping

import cv2
import numpy as np

from omnivision.dimensions.base import Dimension, DimensionCategory, DimensionMeta
from omnivision.utils.image import ensure_bgr
from omnivision.utils.types import Frame


class LavaLampDimension(Dimension):
    """Lava Lamp Fluid Dimension."""

    meta = DimensionMeta(
        slug="lava_lamp",
        name="Lava Lamp Fluid",
        description="70s groovy rising lava lamp liquid wax blobs floating over your reflection",
        category=DimensionCategory.SURREAL,
        work_scale=0.75,
        tags=("lavalamp", "lava", "wax", "groovy", "fluid"),
    )

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)

    def render(self, frame: Frame, elapsed: float) -> Frame:
        bgr = ensure_bgr(frame)
        height, width = bgr.shape[:2]

        lava = (bgr * 0.4).astype(np.uint8)

        # Draw floating lava blobs
        blobs = [
            (width * 0.25, height * 0.7 - math.sin(elapsed * 1.5) * 120, 60, (0, 60, 255)),
            (width * 0.50, height * 0.4 + math.cos(elapsed * 1.2) * 100, 85, (0, 200, 255)),
            (width * 0.75, height * 0.6 - math.sin(elapsed * 1.8) * 140, 70, (255, 0, 200)),
        ]

        for bx, by, radius, color in blobs:
            cv2.circle(lava, (int(bx), int(by)), int(radius), color, -1, cv2.LINE_AA)

        bloom = cv2.GaussianBlur(lava, (25, 25), 0)
        return cv2.addWeighted(lava, 0.75, bloom, 0.5, 0)
