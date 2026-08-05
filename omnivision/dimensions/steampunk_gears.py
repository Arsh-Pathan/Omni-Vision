"""Steampunk Clockwork - Victorian brass gears, rotating cogs and copper steam aesthetics."""

from __future__ import annotations

import math
from typing import Any, Mapping

import cv2
import numpy as np

from omnivision.dimensions.base import Dimension, DimensionCategory, DimensionMeta
from omnivision.utils.image import ensure_bgr
from omnivision.utils.types import Frame


def apply_sepia(bgr: np.ndarray, strength: float = 0.85) -> np.ndarray:
    kernel = np.array([
        [0.272, 0.534, 0.131],
        [0.349, 0.686, 0.168],
        [0.393, 0.769, 0.189]
    ])
    sepia_img = cv2.transform(bgr, kernel)
    return cv2.addWeighted(bgr, 1.0 - strength, np.clip(sepia_img, 0, 255).astype(np.uint8), strength, 0)


class SteampunkGearsDimension(Dimension):
    """Steampunk Clockwork Dimension."""

    meta = DimensionMeta(
        slug="steampunk_gears",
        name="Steampunk Clockwork",
        description="Victorian sepia copper grading with rotating brass gears and clockwork cogs",
        category=DimensionCategory.RETRO,
        work_scale=0.75,
        tags=("steampunk", "clockwork", "gears", "brass", "sepia"),
    )

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)

    def render(self, frame: Frame, elapsed: float) -> Frame:
        bgr = ensure_bgr(frame)
        height, width = bgr.shape[:2]

        # Apply rich Victorian sepia copper tone
        copper = apply_sepia(bgr, strength=0.85)

        # Overlay rotating brass clockwork gears
        gear_overlay = copper.copy()
        gear_centers = [
            (int(width * 0.15), int(height * 0.25), 65, 12, 1.5),
            (int(width * 0.85), int(height * 0.30), 80, 16, -1.2),
            (int(width * 0.20), int(height * 0.75), 90, 18, -1.0),
            (int(width * 0.80), int(height * 0.80), 70, 14, 1.8),
        ]

        for cx, cy, radius, teeth, speed in gear_centers:
            angle = elapsed * speed
            # Outer gear rim
            cv2.circle(gear_overlay, (cx, cy), radius, (30, 120, 200), 3, cv2.LINE_AA)
            cv2.circle(gear_overlay, (cx, cy), radius - 12, (20, 90, 160), 2, cv2.LINE_AA)

            # Gear teeth
            for t in range(teeth):
                ta = angle + t * (2.0 * math.pi / teeth)
                x1 = int(cx + (radius - 5) * math.cos(ta))
                y1 = int(cy + (radius - 5) * math.sin(ta))
                x2 = int(cx + (radius + 12) * math.cos(ta))
                y2 = int(cy + (radius + 12) * math.sin(ta))
                cv2.line(gear_overlay, (x1, y1), (x2, y2), (30, 130, 210), 4, cv2.LINE_AA)

            # Inner axle
            cv2.circle(gear_overlay, (cx, cy), 15, (40, 140, 220), -1, cv2.LINE_AA)

        return cv2.addWeighted(copper, 0.75, gear_overlay, 0.45, 0)
