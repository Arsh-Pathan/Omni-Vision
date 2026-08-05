"""Corn & Popcorn - body made from golden corn kernels and popcorn tessellation."""

from __future__ import annotations

import math
from typing import Any, Mapping

import cv2
import numpy as np

from omnivision.dimensions.base import Dimension, DimensionCategory, DimensionMeta
from omnivision.utils.image import ensure_bgr
from omnivision.utils.types import Frame


class CornMosaicDimension(Dimension):
    """Corn & Popcorn Mosaic Dimension."""

    meta = DimensionMeta(
        slug="corn_mosaic",
        name="Corn & Popcorn Mosaic",
        description="Body and posture rendered out of golden corn kernels and fluffy popcorn",
        category=DimensionCategory.SURREAL,
        work_scale=0.75,
        tags=("corn", "popcorn", "maize", "food", "mosaic"),
    )

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)

    def render(self, frame: Frame, elapsed: float) -> Frame:
        bgr = ensure_bgr(frame)
        height, width = bgr.shape[:2]

        output = np.zeros_like(bgr)
        step = 16

        for y in range(0, height, step):
            for x in range(0, width, step):
                roi = bgr[y : min(height, y + step), x : min(width, x + step)]
                if roi.size == 0:
                    continue

                b, g, r = [int(c) for c in roi.mean(axis=(0, 1))]
                lum = (0.299 * r + 0.587 * g + 0.114 * b) / 255.0

                if lum > 0.08:
                    cx = x + step // 2
                    cy = y + step // 2
                    rad = max(2, int(step * 0.45 * lum))

                    if lum > 0.55:  # Popcorn (fluffy white / yellow cream)
                        cv2.circle(output, (cx, cy), rad + 2, (200, 245, 255), -1, cv2.LINE_AA)
                        cv2.circle(output, (cx - 3, cy - 2), rad // 2 + 1, (255, 255, 255), -1, cv2.LINE_AA)
                        cv2.circle(output, (cx + 3, cy + 2), rad // 2, (100, 200, 255), -1, cv2.LINE_AA)
                    else:  # Golden Corn Kernel (Amber / Deep Yellow)
                        kernel_color = (0, int(160 + lum * 90), int(210 + lum * 45))
                        cv2.ellipse(output, (cx, cy), (rad, max(1, int(rad * 1.3))), 15, 0, 360, kernel_color, -1, cv2.LINE_AA)
                        cv2.ellipse(output, (cx, cy), (rad, max(1, int(rad * 1.3))), 15, 0, 360, (0, 255, 255), 1, cv2.LINE_AA)

        return output
