"""Liquid Water Fluid - submerged underwater fluid simulation with caustics."""

from __future__ import annotations

import math
from typing import Any, Mapping

import cv2
import numpy as np

from omnivision.dimensions.base import Dimension, DimensionCategory, DimensionMeta
from omnivision.utils.image import ensure_bgr
from omnivision.utils.types import Frame


class WaterRippleDimension(Dimension):
    """Liquid Water Fluid Simulation Dimension."""

    meta = DimensionMeta(
        slug="water_ripple",
        name="Liquid Water Fluid",
        description="Submerged in undulating liquid water ripples and caustics refraction",
        category=DimensionCategory.SURREAL,
        work_scale=0.75,
        tags=("water", "fluid", "ripples", "liquid", "underwater"),
    )

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)

    def render(self, frame: Frame, elapsed: float) -> Frame:
        bgr = ensure_bgr(frame)
        height, width = bgr.shape[:2]

        # Fluid wave displacement grid
        grid_y, grid_x = np.indices((height, width), dtype=np.float32)
        wave_x = grid_x + 8.0 * np.sin(grid_y * 0.04 + elapsed * 5.0).astype(np.float32)
        wave_y = grid_y + 8.0 * np.cos(grid_x * 0.04 + elapsed * 5.0).astype(np.float32)

        water = cv2.remap(bgr, wave_x, wave_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

        # Apply aquatic deep ocean blue grading
        water[:, :, 0] = cv2.add(water[:, :, 0], 50)   # Deep Blue
        water[:, :, 1] = cv2.add(water[:, :, 1], 20)   # Cyan

        # Add caustic highlights
        caustics = (np.sin(grid_x * 0.08 + grid_y * 0.08 + elapsed * 4.0) * 30 + 30).astype(np.uint8)
        water[:, :, 1] = cv2.add(water[:, :, 1], caustics)

        return water
