"""Golden Bokeh Lights - dreamy night out-of-focus golden light circles."""

from __future__ import annotations

import math
import random
from typing import Any, Mapping

import cv2
import numpy as np

from omnivision.dimensions.base import Dimension, DimensionCategory, DimensionMeta
from omnivision.utils.image import ensure_bgr
from omnivision.utils.types import Frame


class BokehLightsDimension(Dimension):
    """Golden Bokeh Lights Dimension."""

    meta = DimensionMeta(
        slug="bokeh_lights",
        name="Golden Bokeh Lights",
        description="Dreamy night out-of-focus golden light circles floating over dark background",
        category=DimensionCategory.PAINTERLY,
        work_scale=0.75,
        tags=("bokeh", "lights", "golden", "dreamy", "night"),
    )

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)

    def render(self, frame: Frame, elapsed: float) -> Frame:
        bgr = ensure_bgr(frame)
        height, width = bgr.shape[:2]

        bokeh = (bgr * 0.4).astype(np.uint8)

        # Draw floating soft bokeh circles
        colors = [(0, 180, 255), (0, 220, 255), (255, 120, 200), (200, 255, 120)]
        for i in range(20):
            bx = int(width * 0.1 + (i * 90) % (width - 50))
            by = int(height * 0.1 + (i * 60 + math.sin(elapsed + i) * 30) % (height - 50))
            rad = int(25 + 15 * math.sin(elapsed * 2.0 + i))
            color = colors[i % len(colors)]

            overlay = bokeh.copy()
            cv2.circle(overlay, (bx, by), rad, color, -1, cv2.LINE_AA)
            bokeh = cv2.addWeighted(bokeh, 0.85, overlay, 0.25, 0)

        return bokeh
