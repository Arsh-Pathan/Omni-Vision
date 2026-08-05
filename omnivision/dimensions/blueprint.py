"""Architectural Blueprint - deep blue paper with white drafting lines and grids."""

from __future__ import annotations

from typing import Any, Mapping

import cv2
import numpy as np

from omnivision.dimensions.base import Dimension, DimensionCategory, DimensionMeta
from omnivision.utils.drawing import FONT
from omnivision.utils.image import ensure_bgr
from omnivision.utils.types import Frame


class BlueprintDimension(Dimension):
    """Architectural Blueprint Dimension."""

    meta = DimensionMeta(
        slug="blueprint",
        name="Architectural Blueprint",
        description="Deep blue cyanotype paper with white technical drafting lines and grids",
        category=DimensionCategory.ILLUSTRATION,
        work_scale=0.75,
        tags=("blueprint", "architectural", "drafting", "technical", "blue"),
    )

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)

    def render(self, frame: Frame, elapsed: float) -> Frame:
        bgr = ensure_bgr(frame)
        height, width = bgr.shape[:2]

        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 40, 120)

        # Deep Cyanotype Blue background
        bp = np.zeros_like(bgr)
        bp[:, :] = (140, 60, 10)  # Deep BGR Blue

        # Draw white drafting grid
        grid_step = 30
        for x in range(0, width, grid_step):
            cv2.line(bp, (x, 0), (x, height), (180, 90, 20), 1)
        for y in range(0, height, grid_step):
            cv2.line(bp, (0, y), (width, y), (180, 90, 20), 1)

        # Draw white technical edges
        bp[edges > 0] = (255, 255, 255)

        cv2.putText(bp, "TECHNICAL BLUEPRINT // REV 4.2", (25, height - 25), FONT, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        return bp
