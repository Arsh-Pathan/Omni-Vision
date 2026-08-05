"""Paper Cutout Collage - layered construction paper cutout craft with drop shadows."""

from __future__ import annotations

from typing import Any, Mapping

import cv2
import numpy as np

from omnivision.dimensions.base import Dimension, DimensionCategory, DimensionMeta
from omnivision.utils.image import ensure_bgr
from omnivision.utils.types import Frame


class PaperCutoutDimension(Dimension):
    """Paper Cutout Collage Dimension."""

    meta = DimensionMeta(
        slug="paper_cutout",
        name="Paper Cutout Collage",
        description="Layered construction paper cutout craft with drop shadows and torn paper edges",
        category=DimensionCategory.MATERIAL,
        work_scale=0.75,
        tags=("paper", "cutout", "craft", "collage", "shadow"),
    )

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)

    def render(self, frame: Frame, elapsed: float) -> Frame:
        bgr = ensure_bgr(frame)
        height, width = bgr.shape[:2]

        # Quantize to 6 vibrant construction paper colors
        Z = bgr.reshape((-1, 3))
        Z = np.float32(Z)
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)
        _, label, center = cv2.kmeans(Z, 6, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS)
        center = np.uint8(center)
        res = center[label.flatten()]
        cutout = res.reshape((bgr.shape))

        # Paper edge drop shadows
        gray = cv2.cvtColor(cutout, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 50, 150)
        shadow = cv2.GaussianBlur(edges, (9, 9), 0)

        # Blend paper shadow
        shadow_bgr = np.zeros_like(bgr)
        shadow_bgr[shadow > 20] = (20, 20, 20)
        output = cv2.subtract(cutout, shadow_bgr)
        return output
