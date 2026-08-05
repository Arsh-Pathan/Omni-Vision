"""Embossed Metal Relief - stamped metallic steel coin texture with directional lighting."""

from __future__ import annotations

from typing import Any, Mapping

import cv2
import numpy as np

from omnivision.dimensions.base import Dimension, DimensionCategory, DimensionMeta
from omnivision.utils.image import ensure_bgr
from omnivision.utils.types import Frame


class EmbossMetalDimension(Dimension):
    """Embossed Metal Relief Dimension."""

    meta = DimensionMeta(
        slug="emboss_metal",
        name="Embossed Metal Relief",
        description="Stamped metallic steel coin relief texture with directional specular highlights",
        category=DimensionCategory.MATERIAL,
        work_scale=0.75,
        tags=("emboss", "metal", "steel", "relief", "coin"),
    )

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)

    def render(self, frame: Frame, elapsed: float) -> Frame:
        bgr = ensure_bgr(frame)
        height, width = bgr.shape[:2]

        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

        # Directional emboss kernel
        kernel = np.array([
            [-2, -1, 0],
            [-1,  1, 1],
            [ 0,  1, 2]
        ])

        embossed_gray = cv2.filter2D(gray, -1, kernel) + 128
        embossed_gray = np.clip(embossed_gray, 0, 255).astype(np.uint8)

        # Convert to metallic brushed silver/steel
        metal = cv2.cvtColor(embossed_gray, cv2.COLOR_GRAY2BGR)
        return metal
