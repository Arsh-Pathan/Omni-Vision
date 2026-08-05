"""Inferno Plasma & Fire - body engulfed in rising flames and burning embers."""

from __future__ import annotations

import math
import random
from typing import Any, Mapping

import cv2
import numpy as np

from omnivision.dimensions.base import Dimension, DimensionCategory, DimensionMeta
from omnivision.utils.image import ensure_bgr
from omnivision.utils.types import Frame


class FirePlasmaDimension(Dimension):
    """Inferno Plasma & Fire Dimension."""

    meta = DimensionMeta(
        slug="fire_plasma",
        name="Inferno Plasma & Fire",
        description="Body engulfed in rising elemental fire, magma trails and embers",
        category=DimensionCategory.SURREAL,
        work_scale=0.75,
        tags=("fire", "inferno", "plasma", "embers", "flame"),
    )

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)

    def render(self, frame: Frame, elapsed: float) -> Frame:
        bgr = ensure_bgr(frame)
        height, width = bgr.shape[:2]

        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 50, 150)

        fire = np.zeros_like(bgr)

        # Fire color mapping: Red -> Orange -> Yellow
        fire[:, :, 2] = cv2.add(gray, 80)                       # Hot Red
        fire[:, :, 1] = (gray * 0.75).astype(np.uint8)          # Orange/Yellow
        fire[:, :, 0] = (gray * 0.1).astype(np.uint8)           # Minimal Blue

        # Add rising flame heat wave distortion
        y_coords = np.arange(height)[:, np.newaxis]
        x_shift = (np.sin(y_coords * 0.08 - elapsed * 10.0) * 4.0).astype(np.int32)

        # Ember sparks
        for _ in range(25):
            ex = random.randint(0, width - 1)
            ey = random.randint(0, height - 1)
            cv2.circle(fire, (ex, ey), random.randint(1, 3), (0, 220, 255), -1, cv2.LINE_AA)

        # Fire bloom
        bloom = cv2.GaussianBlur(fire, (21, 21), 0)
        return cv2.addWeighted(fire, 0.8, bloom, 0.5, 0)
