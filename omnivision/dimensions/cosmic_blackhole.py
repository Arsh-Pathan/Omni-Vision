"""Cosmic Black Hole - gravitational lensing distortion and accretion disk event horizon."""

from __future__ import annotations

import math
from typing import Any, Mapping

import cv2
import numpy as np

from omnivision.dimensions.base import Dimension, DimensionCategory, DimensionMeta
from omnivision.utils.image import ensure_bgr
from omnivision.utils.types import Frame


class CosmicBlackHoleDimension(Dimension):
    """Cosmic Black Hole Gravitational Lensing Dimension."""

    meta = DimensionMeta(
        slug="cosmic_blackhole",
        name="Cosmic Black Hole",
        description="Gravitational lensing distortion around an accretion disk event horizon",
        category=DimensionCategory.SURREAL,
        work_scale=0.75,
        tags=("blackhole", "space", "gravitational", "singularity", "cosmic"),
    )

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)

    def render(self, frame: Frame, elapsed: float) -> Frame:
        bgr = ensure_bgr(frame)
        height, width = bgr.shape[:2]

        cx, cy = width // 2, height // 2

        # Create gravitational lensing radial warp grid
        grid_y, grid_x = np.indices((height, width), dtype=np.float32)
        dx = grid_x - cx
        dy = grid_y - cy
        dist = np.sqrt(dx * dx + dy * dy) + 1.0

        warp_factor = 1.0 + 350.0 / (dist + 30.0)
        lensed_x = np.clip(cx + dx * warp_factor * 0.7, 0, width - 1).astype(np.float32)
        lensed_y = np.clip(cy + dy * warp_factor * 0.7, 0, height - 1).astype(np.float32)

        lensed = cv2.remap(bgr, lensed_x, lensed_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

        # Accretion disk glowing ring
        r_event = int(80 + 5.0 * math.sin(elapsed * 3.0))
        cv2.circle(lensed, (cx, cy), r_event, (0, 0, 0), -1, cv2.LINE_AA)
        cv2.circle(lensed, (cx, cy), r_event + 12, (0, 160, 255), 4, cv2.LINE_AA)
        cv2.circle(lensed, (cx, cy), r_event + 25, (255, 100, 0), 2, cv2.LINE_AA)

        # Space void bloom
        bloom = cv2.GaussianBlur(lensed, (21, 21), 0)
        return cv2.addWeighted(lensed, 0.8, bloom, 0.45, 0)
