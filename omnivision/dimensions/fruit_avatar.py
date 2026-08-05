"""Fruit Avatar - body and face constructed entirely out of vibrant fruits."""

from __future__ import annotations

import math
from typing import Any, Mapping

import cv2
import numpy as np

from omnivision.dimensions.base import Dimension, DimensionCategory, DimensionMeta
from omnivision.utils.image import ensure_bgr
from omnivision.utils.types import Frame


class FruitAvatarDimension(Dimension):
    """Fruit Avatar Mosaic Dimension."""

    meta = DimensionMeta(
        slug="fruit_avatar",
        name="Fruit Avatar Mosaic",
        description="Body and face constructed entirely out of vibrant fruits and berries",
        category=DimensionCategory.SURREAL,
        work_scale=0.75,
        tags=("fruit", "avatar", "mosaic", "surreal", "food"),
    )

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)

    def render(self, frame: Frame, elapsed: float) -> Frame:
        bgr = ensure_bgr(frame)
        height, width = frame_bgr = bgr.shape[:2]

        output = np.zeros_like(bgr)
        grid_size = 20

        # Fruit palette definitions (BGR color, name)
        fruits = [
            ((0, 40, 240), "Red Apple"),       # Bright Red
            ((0, 200, 255), "Orange"),         # Bright Orange
            ((0, 240, 240), "Banana"),         # Yellow
            ((60, 200, 60), "Green Apple"),     # Lime Green
            ((200, 60, 180), "Plum / Grape"),   # Purple
        ]

        for y in range(0, height, grid_size):
            for x in range(0, width, grid_size):
                roi = bgr[y : min(height, y + grid_size), x : min(width, x + grid_size)]
                if roi.size == 0:
                    continue

                b, g, r = [int(c) for c in roi.mean(axis=(0, 1))]
                lum = (0.299 * r + 0.587 * g + 0.114 * b) / 255.0

                if lum > 0.1:
                    cx = x + grid_size // 2
                    cy = y + grid_size // 2
                    radius = max(3, int(grid_size * 0.45 * (0.5 + lum * 0.5)))

                    # Pick fruit color closest to local region BGR
                    best_fruit_color = min(fruits, key=lambda f: (f[0][0]-b)**2 + (f[0][1]-g)**2 + (f[0][2]-r)**2)[0]

                    # Draw round fruit item with highlight stem/leaf
                    cv2.circle(output, (cx, cy), radius, best_fruit_color, -1, cv2.LINE_AA)
                    cv2.circle(output, (cx - radius // 3, cy - radius // 3), max(1, radius // 3), (255, 255, 255), -1, cv2.LINE_AA)
                    cv2.line(output, (cx, cy - radius), (cx + 2, cy - radius - 4), (20, 120, 20), 2, cv2.LINE_AA)

        return output
