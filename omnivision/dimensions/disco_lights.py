"""Disco Party Flash - strobe disco lights with color-cycling laser beams."""

from __future__ import annotations

import math
from typing import Any, Mapping

import cv2
import numpy as np

from omnivision.dimensions.base import Dimension, DimensionCategory, DimensionMeta
from omnivision.utils.image import ensure_bgr, shift_hue
from omnivision.utils.types import Frame


class DiscoLightsDimension(Dimension):
    """Disco Party Flash Dimension."""

    meta = DimensionMeta(
        slug="disco_lights",
        name="Disco Party Flash",
        description="Strobe disco party lights with rotating laser beams and color flashes",
        category=DimensionCategory.SURREAL,
        work_scale=0.75,
        tags=("disco", "party", "lasers", "strobe", "flash"),
    )

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)

    def render(self, frame: Frame, elapsed: float) -> Frame:
        bgr = ensure_bgr(frame)
        height, width = bgr.shape[:2]

        disco = shift_hue(bgr, (elapsed * 90.0) % 360.0)

        # Rotating disco laser spotlights
        cx, cy = width // 2, 0
        num_lasers = 6
        for i in range(num_lasers):
            angle = elapsed * 3.0 + i * (math.pi / 3)
            tx = int(width // 2 + (width // 2) * math.sin(angle))
            cv2.line(disco, (cx, cy), (tx, height), (255, 255, 255), 3, cv2.LINE_AA)

        return disco
