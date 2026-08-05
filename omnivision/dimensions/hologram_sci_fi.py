"""Sci-Fi Hologram - 3D laser projection with scanlines and volumetric glow."""

from __future__ import annotations

import math
from typing import Any, Mapping

import cv2
import numpy as np

from omnivision.dimensions.base import Dimension, DimensionCategory, DimensionMeta
from omnivision.utils.drawing import FONT, draw_text
from omnivision.utils.image import ensure_bgr
from omnivision.utils.types import Frame


class SciFiHologramDimension(Dimension):
    """3D Sci-Fi Hologram Projection Dimension."""

    meta = DimensionMeta(
        slug="hologram_sci_fi",
        name="Sci-Fi Hologram",
        description="Flickering 3D laser hologram projection with cyan scanlines and telemetry",
        category=DimensionCategory.DIGITAL,
        work_scale=0.75,
        tags=("hologram", "sci-fi", "cyan", "laser", "projection"),
    )

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)

    def render(self, frame: Frame, elapsed: float) -> Frame:
        bgr = ensure_bgr(frame)
        height, width = bgr.shape[:2]

        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        hologram = np.zeros_like(bgr)

        # Hologram cyan/blue tint
        hologram[:, :, 0] = cv2.add(gray, 40)   # Blue
        hologram[:, :, 1] = cv2.add(gray, 20)   # Green
        hologram[:, :, 2] = (gray * 0.15).astype(np.uint8)

        # Horizontal laser scanlines
        scan_y = np.arange(height)[:, np.newaxis]
        scanline_mask = (np.sin(scan_y * 0.35 + elapsed * 12.0) * 0.3 + 0.7)
        hologram = np.clip(hologram * scanline_mask[:, :, np.newaxis], 0, 255).astype(np.uint8)

        # Sci-Fi telemetry overlay
        cv2.putText(hologram, "HOLOGRAM PROJECTION // 1080p", (30, 40), FONT, 0.45, (255, 220, 0), 1, cv2.LINE_AA)
        cv2.putText(hologram, f"FREQ: {50.0 + 5.0*math.sin(elapsed*4.0):.1f} GHz", (30, 60), FONT, 0.4, (255, 200, 0), 1, cv2.LINE_AA)

        # Volumetric projection glow
        bloom = cv2.GaussianBlur(hologram, (19, 19), 0)
        return cv2.addWeighted(hologram, 0.85, bloom, 0.4, 0)
