"""Andy Warhol Pop Art - 4-quadrant screen print with bold pop color palettes."""

from __future__ import annotations

from typing import Any, Mapping

import cv2
import numpy as np

from omnivision.dimensions.base import Dimension, DimensionCategory, DimensionMeta
from omnivision.utils.image import ensure_bgr
from omnivision.utils.types import Frame


class PopArtDimension(Dimension):
    """Andy Warhol Pop Art Dimension."""

    meta = DimensionMeta(
        slug="pop_art",
        name="Andy Warhol Pop Art",
        description="4-quadrant Warhol screen print with vibrant pop art color palettes",
        category=DimensionCategory.PAINTERLY,
        work_scale=0.75,
        tags=("popart", "warhol", "quadrant", "vibrant", "screenprint"),
    )

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)

    def render(self, frame: Frame, elapsed: float) -> Frame:
        bgr = ensure_bgr(frame)
        height, width = bgr.shape[:2]

        half_h, half_w = height // 2, width // 2
        small = cv2.resize(bgr, (half_w, half_h), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

        def make_pop(g: np.ndarray, c1: tuple, c2: tuple) -> np.ndarray:
            res = np.zeros((*g.shape, 3), dtype=np.uint8)
            mask = g > 120
            res[mask] = c1
            res[~mask] = c2
            return res

        q1 = make_pop(gray, (0, 240, 255), (255, 0, 150))    # Yellow & Magenta
        q2 = make_pop(gray, (255, 0, 200), (0, 255, 100))    # Pink & Cyan
        q3 = make_pop(gray, (0, 150, 255), (255, 255, 0))    # Orange & Blue
        q4 = make_pop(gray, (255, 255, 255), (0, 0, 200))    # White & Red

        top = np.hstack([q1, q2])
        bottom = np.hstack([q3, q4])
        output = np.vstack([top, bottom])

        return cv2.resize(output, (width, height), interpolation=cv2.INTER_LINEAR)
