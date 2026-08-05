"""Northern Lights Aurora - ethereal Arctic Aurora Borealis with waving green and magenta curtains."""

from __future__ import annotations

import math
from typing import Any, Mapping

import cv2
import numpy as np

from omnivision.dimensions.base import Dimension, DimensionCategory, DimensionMeta
from omnivision.utils.image import ensure_bgr
from omnivision.utils.types import Frame


class AuroraBorealisDimension(Dimension):
    """Northern Lights Aurora Dimension."""

    meta = DimensionMeta(
        slug="aurora_borealis",
        name="Northern Lights Aurora",
        description="Ethereal Arctic Aurora Borealis with waving emerald green and magenta curtains of light",
        category=DimensionCategory.SURREAL,
        work_scale=0.75,
        tags=("aurora", "borealis", "northernlights", "arctic", "emerald"),
    )

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)

    def render(self, frame: Frame, elapsed: float) -> Frame:
        bgr = ensure_bgr(frame)
        height, width = bgr.shape[:2]

        aurora = (bgr * 0.35).astype(np.uint8)

        # Draw undulating emerald green & magenta aurora wave curtains
        grid_y, grid_x = np.indices((height, width), dtype=np.float32)
        wave1 = (np.sin(grid_x * 0.02 + elapsed * 3.0) * 0.5 + 0.5) * (np.sin(grid_y * 0.03) * 0.5 + 0.5)
        wave2 = (np.cos(grid_x * 0.015 - elapsed * 2.0) * 0.5 + 0.5)

        # Emerald Green (BGR: [120, 240, 40]) & Magenta (BGR: [200, 40, 220])
        aurora[:, :, 1] = cv2.add(aurora[:, :, 1], (wave1 * 180).astype(np.uint8))   # Green
        aurora[:, :, 0] = cv2.add(aurora[:, :, 0], (wave2 * 120).astype(np.uint8))   # Blue/Magenta
        aurora[:, :, 2] = cv2.add(aurora[:, :, 2], (wave2 * 140).astype(np.uint8))   # Red/Magenta

        bloom = cv2.GaussianBlur(aurora, (21, 21), 0)
        return cv2.addWeighted(aurora, 0.8, bloom, 0.45, 0)
