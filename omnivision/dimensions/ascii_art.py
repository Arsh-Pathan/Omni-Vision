"""ASCII Terminal Art - pure green/white CRT terminal ASCII art constructed from density characters."""

from __future__ import annotations

from typing import Any, Mapping

import cv2
import numpy as np

from omnivision.dimensions.base import Dimension, DimensionCategory, DimensionMeta
from omnivision.utils.drawing import FONT
from omnivision.utils.image import ensure_bgr
from omnivision.utils.types import Frame


class ASCIIArtDimension(Dimension):
    """ASCII Terminal Art Dimension."""

    meta = DimensionMeta(
        slug="ascii_art",
        name="ASCII Terminal Art",
        description="Retro CRT terminal density character art (@, %, #, *, +, =, :, .)",
        category=DimensionCategory.RETRO,
        work_scale=0.75,
        tags=("ascii", "terminal", "crt", "retro", "text"),
    )

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._chars = "@%#*+=-:. "

    def render(self, frame: Frame, elapsed: float) -> Frame:
        bgr = ensure_bgr(frame)
        height, width = bgr.shape[:2]

        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        output = np.zeros_like(bgr)

        step_x, step_y = 10, 14
        num_chars = len(self._chars)

        for y in range(step_y, height, step_y):
            for x in range(0, width, step_x):
                val = gray[y, x]
                idx = int((val / 255.0) * (num_chars - 1))
                char = self._chars[num_chars - 1 - idx]

                # Phosphor green text
                color = (40, int(val * 0.95), 40)
                cv2.putText(output, char, (x, y), FONT, 0.4, color, 1, cv2.LINE_AA)

        return output
