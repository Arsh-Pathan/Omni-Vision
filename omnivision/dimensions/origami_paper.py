"""Origami Paper Fold - geometric paper facets and origami craft paper textures."""

from __future__ import annotations

from typing import Any, Mapping

import cv2
import numpy as np

from omnivision.dimensions.base import Dimension, DimensionCategory, DimensionMeta
from omnivision.utils.image import ensure_bgr
from omnivision.utils.types import Frame


class OrigamiPaperDimension(Dimension):
    """Origami Paper Fold Dimension."""

    meta = DimensionMeta(
        slug="origami_paper",
        name="Origami Paper Fold",
        description="Body and background folded into origami paper facets and geometric creases",
        category=DimensionCategory.MATERIAL,
        work_scale=0.75,
        tags=("origami", "paper", "craft", "fold", "facets"),
    )

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)

    def render(self, frame: Frame, elapsed: float) -> Frame:
        bgr = ensure_bgr(frame)
        height, width = bgr.shape[:2]

        size = 24
        origami = np.zeros_like(bgr)

        for y in range(0, height, size):
            for x in range(0, width, size):
                roi = bgr[y : min(height, y + size), x : min(width, x + size)]
                if roi.size == 0:
                    continue

                b, g, r = [int(c) for c in roi.mean(axis=(0, 1))]
                
                # Split square cell into two triangular origami paper folds
                p1 = (x, y)
                p2 = (min(width, x + size), y)
                p3 = (x, min(height, y + size))
                p4 = (min(width, x + size), min(height, y + size))

                # Upper triangle (slightly brighter fold shadow)
                t1 = np.array([p1, p2, p3], np.int32)
                c1 = (min(255, int(b * 1.15)), min(255, int(g * 1.15)), min(255, int(r * 1.15)))
                cv2.fillPoly(origami, [t1], c1, cv2.LINE_AA)

                # Lower triangle (slightly darker fold shadow)
                t2 = np.array([p2, p4, p3], np.int32)
                c2 = (int(b * 0.85), int(g * 0.85), int(r * 0.85))
                cv2.fillPoly(origami, [t2], c2, cv2.LINE_AA)

                # Paper fold crease line
                cv2.line(origami, p2, p3, (40, 40, 40), 1, cv2.LINE_AA)

        return origami
