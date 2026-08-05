"""Crystalline Prism - refractive gem crystal facets and rainbow light dispersion."""

from __future__ import annotations

import math
from typing import Any, Mapping

import cv2
import numpy as np

from omnivision.dimensions.base import Dimension, DimensionCategory, DimensionMeta
from omnivision.utils.image import ensure_bgr, shift_hue
from omnivision.utils.types import Frame


class CrystalPrismDimension(Dimension):
    """Crystalline Prism Dimension."""

    meta = DimensionMeta(
        slug="crystal_prism",
        name="Crystalline Prism",
        description="Refractive diamond crystal facets with rainbow spectral light dispersion",
        category=DimensionCategory.MATERIAL,
        work_scale=0.75,
        tags=("crystal", "prism", "gem", "rainbow", "diamond"),
    )

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)

    def render(self, frame: Frame, elapsed: float) -> Frame:
        bgr = ensure_bgr(frame)
        height, width = bgr.shape[:2]

        # Shift hue to create spectral rainbow crystal dispersion
        rainbow = shift_hue(bgr, (elapsed * 25.0) % 360.0)

        # Voronoi crystal facets
        size = 30
        crystal = np.zeros_like(bgr)

        for y in range(0, height, size):
            for x in range(0, width, size):
                roi = rainbow[y : min(height, y + size), x : min(width, x + size)]
                if roi.size == 0:
                    continue

                b, g, r = [int(c) for c in roi.mean(axis=(0, 1))]
                pts = np.array([
                    [x + 5, y],
                    [min(width, x + size), y + 8],
                    [min(width, x + size - 5), min(height, y + size)],
                    [x, min(height, y + size - 8)]
                ], np.int32)

                cv2.fillPoly(crystal, [pts], (b, g, r), cv2.LINE_AA)
                cv2.polylines(crystal, [pts], True, (255, 255, 255), 1, cv2.LINE_AA)

        # Specular diamond flare bloom
        bloom = cv2.GaussianBlur(crystal, (15, 15), 0)
        return cv2.addWeighted(crystal, 0.85, bloom, 0.45, 0)
