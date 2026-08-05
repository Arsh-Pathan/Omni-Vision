"""Chalkboard Math - dark slate chalkboard with white chalk drawings and math equations."""

from __future__ import annotations

import random
from typing import Any, Mapping

import cv2
import numpy as np

from omnivision.dimensions.base import Dimension, DimensionCategory, DimensionMeta
from omnivision.utils.drawing import FONT
from omnivision.utils.image import ensure_bgr
from omnivision.utils.types import Frame


class ChalkboardDimension(Dimension):
    """Chalkboard Math Dimension."""

    meta = DimensionMeta(
        slug="chalkboard",
        name="Chalkboard Math",
        description="Dark slate chalkboard with white chalk drawings and floating math equations",
        category=DimensionCategory.ILLUSTRATION,
        work_scale=0.75,
        tags=("chalkboard", "chalk", "math", "equations", "slate"),
    )

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._eqs = ["E = mc^2", "f(x) = ∫ dx", "e^(iπ) + 1 = 0", "∇ × E = -∂B/∂t", "∑ 1/n^2 = π^2/6"]

    def render(self, frame: Frame, elapsed: float) -> Frame:
        bgr = ensure_bgr(frame)
        height, width = bgr.shape[:2]

        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 50, 140)

        # Slate gray/green background
        board = np.zeros_like(bgr)
        board[:, :] = (35, 45, 30)

        # White chalk noise outlines
        chalk = np.zeros_like(bgr)
        chalk[edges > 0] = (220, 220, 220)
        chalk = cv2.GaussianBlur(chalk, (3, 3), 0)

        output = cv2.add(board, chalk)

        # Draw math equations
        for i, eq in enumerate(self._eqs):
            ex = int(40 + (i * 180) % (width - 150))
            ey = int(50 + i * 80)
            cv2.putText(output, eq, (ex, ey), FONT, 0.5, (180, 220, 180), 1, cv2.LINE_AA)

        return output
