"""TRON Cyber Grid - 80s neon perspective grid with glowing cyan light cycles."""

from __future__ import annotations

import math
from typing import Any, Mapping

import cv2
import numpy as np

from omnivision.dimensions.base import Dimension, DimensionCategory, DimensionMeta
from omnivision.utils.image import ensure_bgr
from omnivision.utils.types import Frame


class NeonCyberGridDimension(Dimension):
    """TRON Cyber Grid Dimension."""

    meta = DimensionMeta(
        slug="neon_cyber_grid",
        name="TRON Cyber Grid",
        description="80s TRON perspective neon grid with glowing cyan light cycle aesthetics",
        category=DimensionCategory.RETRO,
        work_scale=0.75,
        tags=("tron", "grid", "neon", "cyan", "retro"),
    )

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)

    def render(self, frame: Frame, elapsed: float) -> Frame:
        bgr = ensure_bgr(frame)
        height, width = bgr.shape[:2]

        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 50, 150)

        grid = np.zeros_like(bgr)
        grid[:, :, 0] = cv2.add(gray, 30)  # Cyan/blue tint
        grid[:, :, 1] = cv2.add(gray, 30)

        # Perspective ground grid
        horizon = int(height * 0.55)
        for y in range(horizon, height, 15):
            cv2.line(grid, (0, y), (width, y), (255, 230, 0), 1, cv2.LINE_AA)

        for x in range(0, width, 40):
            cv2.line(grid, (width // 2, horizon), (x, height), (255, 200, 0), 1, cv2.LINE_AA)

        # Body neon outlines
        grid[edges > 0] = (255, 255, 0)

        bloom = cv2.GaussianBlur(grid, (11, 11), 0)
        return cv2.addWeighted(grid, 0.8, bloom, 0.45, 0)
