"""Kinetic Sand Art - warm sand grain texture formed by shifting sand particle stippling."""

from __future__ import annotations

from typing import Any, Mapping

import cv2
import numpy as np

from omnivision.dimensions.base import Dimension, DimensionCategory, DimensionMeta
from omnivision.utils.image import ensure_bgr
from omnivision.utils.types import Frame


class SandArtDimension(Dimension):
    """Kinetic Sand Art Dimension."""

    meta = DimensionMeta(
        slug="sand_art",
        name="Kinetic Sand Art",
        description="Warm golden kinetic sand texture formed by shifting sand particle stippling",
        category=DimensionCategory.MATERIAL,
        work_scale=0.75,
        tags=("sand", "kinetic", "material", "grain", "desert"),
    )

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)

    def render(self, frame: Frame, elapsed: float) -> Frame:
        bgr = ensure_bgr(frame)
        height, width = bgr.shape[:2]

        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        sand = np.zeros_like(bgr)

        # Warm amber/golden sand palette
        sand[:, :, 0] = (gray * 0.25).astype(np.uint8)          # Low blue
        sand[:, :, 1] = (gray * 0.70).astype(np.uint8)          # Medium green
        sand[:, :, 2] = cv2.add(gray, 40)                       # High gold red

        # Sand grain noise texture
        noise = np.random.randint(-25, 25, (height, width, 3), dtype=np.int16)
        sand_noisy = np.clip(sand.astype(np.int16) + noise, 0, 255).astype(np.uint8)

        return sand_noisy
