"""Deep Ocean Bioluminescence - glowing Pandora bioluminescent flora and organism spores."""

from __future__ import annotations

import math
import random
from typing import Any, Mapping

import cv2
import numpy as np

from omnivision.dimensions.base import Dimension, DimensionCategory, DimensionMeta
from omnivision.utils.image import ensure_bgr
from omnivision.utils.types import Frame


class BioluminescenceDimension(Dimension):
    """Deep Ocean Bioluminescence Dimension."""

    meta = DimensionMeta(
        slug="bioluminescence",
        name="Deep Sea Bioluminescence",
        description="Deep ocean Pandora bioluminescent flora with cyan and violet spore aura",
        category=DimensionCategory.SURREAL,
        work_scale=0.75,
        tags=("bioluminescence", "ocean", "deepsea", "pandora", "glowing"),
    )

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)

    def render(self, frame: Frame, elapsed: float) -> Frame:
        bgr = ensure_bgr(frame)
        height, width = bgr.shape[:2]

        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 40, 120)

        output = np.zeros_like(bgr)

        # Cyan & Violet bioluminescent highlights on body contours
        output[:, :, 0] = cv2.add(gray, 70)                       # Deep Blue
        output[:, :, 1] = (gray * 0.85).astype(np.uint8)          # Cyan
        output[:, :, 2] = (gray * 0.40).astype(np.uint8)          # Violet tint

        # Add bioluminescent spores along edges
        edge_pts = np.argwhere(edges > 0)
        if len(edge_pts) > 0:
            indices = np.random.choice(len(edge_pts), min(45, len(edge_pts)), replace=False)
            for idx in indices:
                ey, ex = edge_pts[idx]
                r_spore = max(2, int(4 * math.sin(elapsed * 5.0 + ex)))
                cv2.circle(output, (ex, ey), r_spore, (255, 230, 0), -1, cv2.LINE_AA)
                cv2.circle(output, (ex, ey), r_spore + 5, (255, 0, 200), 1, cv2.LINE_AA)

        # Soft ethereal bioluminescent bloom
        bloom = cv2.GaussianBlur(output, (25, 25), 0)
        return cv2.addWeighted(output, 0.75, bloom, 0.55, 0)
