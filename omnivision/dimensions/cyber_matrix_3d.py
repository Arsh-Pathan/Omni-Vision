"""Cyber Cybernetic Wireframe - robotic cyborg wireframes and circuit board tracings."""

from __future__ import annotations

import math
from typing import Any, Mapping

import cv2
import numpy as np

from omnivision.dimensions.base import Dimension, DimensionCategory, DimensionMeta
from omnivision.utils.drawing import FONT, draw_text
from omnivision.utils.image import ensure_bgr
from omnivision.utils.types import Frame


class CyberMatrix3DDimension(Dimension):
    """Cyber Cybernetic Wireframe Dimension."""

    meta = DimensionMeta(
        slug="cyber_matrix_3d",
        name="Cybernetic Cyborg",
        description="Robotic cyborg wireframes, circuit board tracings and metallic HUD plating",
        category=DimensionCategory.DIGITAL,
        work_scale=0.75,
        tags=("cyber", "cyborg", "robot", "wireframe", "circuit"),
    )

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)

    def render(self, frame: Frame, elapsed: float) -> Frame:
        bgr = ensure_bgr(frame)
        height, width = bgr.shape[:2]

        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 60, 180)

        cyborg = (bgr * 0.4).astype(np.uint8)

        # Draw cyan/magenta circuit lines over edges
        circuit = np.zeros_like(bgr)
        circuit[edges > 0] = (255, 230, 0)  # Cyan edges

        # Add cybernetic HUD reticles
        cx, cy = width // 2, height // 2
        r = int(120 + 10 * math.sin(elapsed * 4.0))
        cv2.circle(circuit, (cx, cy), r, (0, 240, 255), 2, cv2.LINE_AA)
        cv2.circle(circuit, (cx, cy), r + 20, (255, 0, 200), 1, cv2.LINE_AA)

        # Crosshairs
        cv2.line(circuit, (cx - r - 30, cy), (cx + r + 30, cy), (0, 240, 255), 1, cv2.LINE_AA)
        cv2.line(circuit, (cx, cy - r - 30), (cx, cy + r + 30), (0, 240, 255), 1, cv2.LINE_AA)

        draw_text(circuit, "CYBORG SYSTEM ONLINE", (cx, cy - r - 45), scale=0.5, color=(0, 240, 255), font=FONT, center=True)

        output = cv2.addWeighted(cyborg, 0.85, circuit, 0.65, 0)
        return output
