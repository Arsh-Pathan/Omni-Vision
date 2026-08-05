"""Geometric Shapes - body constructed from floating polygons, hexagons and polyhedra."""

from __future__ import annotations

import math
from typing import Any, Mapping

import cv2
import numpy as np

from omnivision.dimensions.base import Dimension, DimensionCategory, DimensionMeta
from omnivision.utils.image import ensure_bgr
from omnivision.utils.types import Frame


class GeometricShapesDimension(Dimension):
    """Geometric Shapes Dimension."""

    meta = DimensionMeta(
        slug="geometric_shapes",
        name="Geometric Shapes",
        description="Body and background constructed out of glowing polygons, hexagons and diamonds",
        category=DimensionCategory.GEOMETRIC,
        work_scale=0.75,
        tags=("shapes", "geometry", "hexagons", "polygons", "diamonds"),
    )

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)

    def render(self, frame: Frame, elapsed: float) -> Frame:
        bgr = ensure_bgr(frame)
        height, width = bgr.shape[:2]

        output = np.zeros_like(bgr)
        size = 18

        for y in range(0, height, size):
            for x in range(0, width, size):
                roi = bgr[y : min(height, y + size), x : min(width, x + size)]
                if roi.size == 0:
                    continue

                b, g, r = [int(c) for c in roi.mean(axis=(0, 1))]
                lum = (0.299 * r + 0.587 * g + 0.114 * b) / 255.0

                cx = x + size // 2
                cy = y + size // 2

                # Alternate shape types: Hexagon, Diamond, Circle
                shape_type = (x // size + y // size) % 3
                rad = max(2, int(size * 0.45 * lum))

                if shape_type == 0:  # Diamond
                    pts = np.array([[cx, cy - rad], [cx + rad, cy], [cx, cy + rad], [cx - rad, cy]], np.int32)
                    cv2.fillPoly(output, [pts], (b, g, r), cv2.LINE_AA)
                elif shape_type == 1:  # Circle
                    cv2.circle(output, (cx, cy), rad, (b, g, r), -1, cv2.LINE_AA)
                else:  # Hexagon
                    angle = elapsed * 2.0
                    hex_pts = []
                    for i in range(6):
                        a = angle + i * (math.pi / 3)
                        hex_pts.append([int(cx + rad * math.cos(a)), int(cy + rad * math.sin(a))])
                    cv2.fillPoly(output, [np.array(hex_pts, np.int32)], (b, g, r), cv2.LINE_AA)

        return output
