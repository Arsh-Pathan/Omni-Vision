"""Carved Wooden Panel - rich mahogany and oak wood grain carving relief."""

from __future__ import annotations

from typing import Any, Mapping

import cv2
import numpy as np

from omnivision.dimensions.base import Dimension, DimensionCategory, DimensionMeta
from omnivision.utils.image import ensure_bgr
from omnivision.utils.types import Frame


class StainedWoodDimension(Dimension):
    """Carved Wooden Panel Dimension."""

    meta = DimensionMeta(
        slug="stained_wood",
        name="Carved Wooden Panel",
        description="Rich mahogany and oak wood grain carving relief with warm timber tones",
        category=DimensionCategory.MATERIAL,
        work_scale=0.75,
        tags=("wood", "carved", "mahogany", "timber", "material"),
    )

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)

    def render(self, frame: Frame, elapsed: float) -> Frame:
        bgr = ensure_bgr(frame)
        height, width = bgr.shape[:2]

        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 40, 120)

        # Mahogany wood tone palette (Rich Reddish Brown)
        wood = np.zeros_like(bgr)
        wood[:, :, 0] = (gray * 0.15).astype(np.uint8)          # Low Blue
        wood[:, :, 1] = (gray * 0.35).astype(np.uint8)          # Medium Brown Green
        wood[:, :, 2] = (gray * 0.75).astype(np.uint8)          # High Mahogany Red

        # Wood grain carving lines
        wood[edges > 0] = (15, 30, 80)  # Dark carved grooves

        return wood
