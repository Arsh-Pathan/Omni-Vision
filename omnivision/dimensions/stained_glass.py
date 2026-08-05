"""Stained Glass - leaded cathedral window, backlit."""

from __future__ import annotations

from typing import Any, Mapping

import cv2
import numpy as np

from omnivision.dimensions.base import Dimension, DimensionCategory, DimensionMeta
from omnivision.effects import PaletteQuantizer, bloom_highlights
from omnivision.utils.image import adjust_saturation, ensure_bgr, to_uint8, vignette
from omnivision.utils.types import Frame


class StainedGlassDimension(Dimension):
    """A cathedral window with light pouring through it.

    The defining features are jewel-bright saturated colour (glass is coloured by
    metal oxides, giving intense hues) separated by *dark* lead came. The glass
    is lit from behind, so it glows while the leading stays black — that contrast
    is what makes it read as a window rather than a mosaic.
    """

    meta = DimensionMeta(
        slug="stained_glass",
        name="Stained Glass",
        description="Leaded cathedral window glowing with backlight",
        category=DimensionCategory.GEOMETRIC,
        work_scale=0.5,
        tags=("glass", "craft", "luminous"),
    )

    def __init__(self, **kwargs: Any) -> None:
        self._palette_colors = 14
        self._lead_thickness = 2
        self._backlight = 0.55
        self._saturation = 1.65
        self._quantizer = PaletteQuantizer(colors=14, refresh_interval=50)
        super().__init__(**kwargs)

    def configure(self, options: Mapping[str, Any]) -> None:
        """Accept ``palette_colors``, ``lead_thickness``, ``backlight``, ``saturation``."""
        self._palette_colors = max(3, int(options.get("palette_colors", self._palette_colors)))
        self._lead_thickness = max(1, int(options.get("lead_thickness", self._lead_thickness)))
        self._backlight = float(options.get("backlight", self._backlight))
        self._saturation = float(options.get("saturation", self._saturation))
        self._quantizer = PaletteQuantizer(
            colors=self._palette_colors, refresh_interval=50
        )

    def on_enter(self) -> None:
        self._quantizer.reset()

    def render(self, frame: Frame, elapsed: float) -> Frame:
        bgr = ensure_bgr(frame)

        # Smooth into contiguous regions, each of which becomes a glass pane.
        smoothed = cv2.bilateralFilter(bgr, 9, 130, 130)

        # Jewel tones: real stained glass is far more saturated than life.
        vivid = adjust_saturation(smoothed, self._saturation)
        panes = self._quantizer.apply(vivid)

        # Backlight: lift the glass so it glows from behind.
        if self._backlight > 0:
            panes = cv2.convertScaleAbs(
                panes, alpha=1.0 + self._backlight * 0.3, beta=self._backlight * 26
            )

        leaded = self._add_leading(panes)
        return vignette(
            bloom_highlights(leaded, threshold=175, strength=0.5, radius=29), 0.3
        )

    def _add_leading(self, frame: Frame) -> Frame:
        """Draw dark lead came along the boundaries between colour regions.

        Boundaries are found in the *quantised* image rather than the original, so
        the leading follows the actual pane edges instead of arbitrary detail.
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        # Morphological gradient marks where flat regions meet.
        kernel = np.ones((3, 3), np.uint8)
        boundaries = cv2.morphologyEx(gray, cv2.MORPH_GRADIENT, kernel)
        _, lead = cv2.threshold(boundaries, 6, 255, cv2.THRESH_BINARY)

        if self._lead_thickness > 1:
            lead = cv2.dilate(
                lead, np.ones((self._lead_thickness, self._lead_thickness), np.uint8)
            )

        out = frame.copy()
        out[lead > 0] = (18, 16, 15)  # near-black lead
        return out
