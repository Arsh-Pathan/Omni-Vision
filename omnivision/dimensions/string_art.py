"""String Art & Ropes - user constructed from threaded strings, tension cords and ropes."""

from __future__ import annotations

import math
from typing import Any, Mapping

import cv2
import numpy as np

from omnivision.dimensions.base import Dimension, DimensionCategory, DimensionMeta
from omnivision.utils.image import ensure_bgr
from omnivision.utils.types import Frame


class StringArtDimension(Dimension):
    """String Art & Ropes Dimension."""

    meta = DimensionMeta(
        slug="string_art",
        name="String Art & Ropes",
        description="Body and features reconstructed from threaded ropes and tension cords",
        category=DimensionCategory.GEOMETRIC,
        work_scale=0.75,
        tags=("string", "rope", "art", "geometric", "thread"),
    )

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)

    def render(self, frame: Frame, elapsed: float) -> Frame:
        bgr = ensure_bgr(frame)
        height, width = bgr.shape[:2]

        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 50, 150)

        # Base wooden canvas background
        canvas = np.zeros_like(bgr)
        canvas[:, :] = (20, 25, 35)

        # Draw border pins
        pins: list[tuple[int, int]] = []
        for x in range(0, width, 40):
            pins.append((x, 5))
            pins.append((x, height - 5))
        for y in range(0, height, 40):
            pins.append((5, y))
            pins.append((width - 5, y))

        for px, py in pins:
            cv2.circle(canvas, (px, py), 3, (140, 140, 140), -1)

        # Sample edge points and connect strings across pins
        edge_pts = np.argwhere(edges > 0)
        if len(edge_pts) > 0:
            indices = np.random.choice(len(edge_pts), min(120, len(edge_pts)), replace=False)
            for idx in indices:
                ey, ex = edge_pts[idx]
                pin = pins[hash((ex, ey)) % len(pins)]
                # Draw tension string cord
                color = (255, int(180 + 75 * math.sin(ex * 0.05)), int(100 + 100 * math.cos(ey * 0.05)))
                cv2.line(canvas, (ex, ey), pin, color, 1, cv2.LINE_AA)

        # Overlay softened contours
        bloom = cv2.GaussianBlur(canvas, (7, 7), 0)
        output = cv2.addWeighted(canvas, 0.85, bloom, 0.35, 0)
        return output
