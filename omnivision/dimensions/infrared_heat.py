"""Infrared Predator Vision - thermal heat map with JET color spectrum and tactical HUD."""

from __future__ import annotations

import math
from typing import Any, Mapping

import cv2
import numpy as np

from omnivision.dimensions.base import Dimension, DimensionCategory, DimensionMeta
from omnivision.utils.drawing import FONT
from omnivision.utils.image import ensure_bgr
from omnivision.utils.types import Frame


class InfraredHeatDimension(Dimension):
    """Infrared Predator Vision Dimension."""

    meta = DimensionMeta(
        slug="infrared_heat",
        name="Infrared Predator Vision",
        description="Sci-Fi thermal heat map with JET spectrum and tactical targeting reticle",
        category=DimensionCategory.VISION,
        work_scale=0.75,
        tags=("infrared", "thermal", "predator", "jet", "heat"),
    )

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)

    def render(self, frame: Frame, elapsed: float) -> Frame:
        bgr = ensure_bgr(frame)
        height, width = bgr.shape[:2]

        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        thermal = cv2.applyColorMap(gray, cv2.COLORMAP_JET)

        # Overlay tactical targeting reticle
        cx, cy = width // 2, height // 2
        cv2.circle(thermal, (cx, cy), 80, (0, 255, 255), 2, cv2.LINE_AA)
        cv2.line(thermal, (cx - 100, cy), (cx + 100, cy), (0, 255, 255), 1, cv2.LINE_AA)
        cv2.line(thermal, (cx, cy - 100), (cx, cy + 100), (0, 255, 255), 1, cv2.LINE_AA)

        cv2.putText(thermal, "THERMAL TARGET LOCK", (cx - 90, cy - 90), FONT, 0.45, (0, 255, 255), 1, cv2.LINE_AA)
        return thermal
