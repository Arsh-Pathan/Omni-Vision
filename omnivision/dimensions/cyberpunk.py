"""Cyberpunk - rain-slicked neon city, teal shadows and magenta highlights."""

from __future__ import annotations

from typing import Any, Mapping

import cv2
import numpy as np

from omnivision.dimensions.base import Dimension, DimensionCategory, DimensionMeta
from omnivision.effects import (
    bloom_highlights,
    chromatic_vignette,
    color_grade,
    scanlines,
)
from omnivision.effects.hand_tracker import detect_hands, draw_hand_energy_rings
from omnivision.utils.image import adjust_saturation, ensure_bgr, to_gray, to_uint8, vignette
from omnivision.utils.types import Frame


class CyberpunkDimension(Dimension):
    """Blade-Runner grade: crushed teal shadows, hot magenta light, heavy bloom.

    The look is defined by its *colour split* rather than by neon outlines. Real
    cyberpunk cinematography pushes shadows cyan-teal and practical lights
    magenta-orange, then lets the highlights bloom out. Edge tracing is layered
    on lightly on top, not used as the primary effect — that keeps faces readable
    instead of dissolving them into line art.
    """

    meta = DimensionMeta(
        slug="cyberpunk",
        name="Cyberpunk Dimension",
        description="Neon-drenched night city with teal and magenta grading",
        category=DimensionCategory.DIGITAL,
        # Layered grading, edge glow and bloom add up; the look is soft and
        # heavily blurred, so rendering at two-thirds costs nothing visually.
        work_scale=0.6,
        tags=("neon", "sci-fi", "cinematic"),
    )

    def __init__(self, **kwargs: Any) -> None:
        self._glow_strength = 0.55
        self._saturation = 1.45
        self._scanlines = 0.1
        self._edge_glow = 0.55
        self._contrast = 1.15
        super().__init__(**kwargs)

    def configure(self, options: Mapping[str, Any]) -> None:
        """Accept ``glow_strength``, ``saturation``, ``scanlines``, ``edge_glow``,
        ``contrast``."""
        self._glow_strength = float(options.get("glow_strength", self._glow_strength))
        self._saturation = float(options.get("saturation", self._saturation))
        self._scanlines = float(options.get("scanlines", self._scanlines))
        self._edge_glow = float(options.get("edge_glow", self._edge_glow))
        self._contrast = float(options.get("contrast", self._contrast))

    def render(self, frame: Frame, elapsed: float) -> Frame:
        bgr = ensure_bgr(frame)

        # Teal shadows / magenta highlights is the signature of the look.
        graded = color_grade(
            bgr,
            shadows=(70, 30, 10),      # deep teal-blue
            highlights=(255, 120, 235),  # hot magenta
            strength=0.42,
        )
        graded = adjust_saturation(graded, self._saturation)
        graded = cv2.convertScaleAbs(graded, alpha=self._contrast, beta=-14)

        if self._edge_glow > 0:
            graded = self._add_neon_rim(graded, elapsed)

        graded = bloom_highlights(
            graded, threshold=150, strength=self._glow_strength, radius=35
        )
        graded = chromatic_vignette(graded, strength=0.4, dispersion=3)

        if self._scanlines > 0:
            graded = scanlines(graded, strength=self._scanlines, thickness=2)

        # Hand gesture interaction overlay
        hands = detect_hands(bgr)
        if hands:
            graded = draw_hand_energy_rings(
                graded,
                hands,
                elapsed,
                color=(255, 230, 0),
                secondary_color=(255, 0, 215),
            )

        return vignette(graded, 0.35)

    def _add_neon_rim(self, frame: Frame, elapsed: float) -> Frame:
        """Add a pulsing cyan/magenta glow along strong edges.

        Additive rather than replacing pixels, so the underlying image survives.
        """
        gray = to_gray(frame)
        edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 90, 200)
        edges = cv2.dilate(edges, np.ones((2, 2), np.uint8))

        rim = np.zeros_like(frame, dtype=np.float32)
        # Alternate the rim colour by vertical position for a two-tone city glow.
        height = frame.shape[0]
        upper = np.zeros(gray.shape, dtype=bool)
        upper[: height // 2] = True
        rim[(edges > 0) & upper] = (255, 90, 60)      # cyan-ish
        rim[(edges > 0) & ~upper] = (200, 40, 255)    # magenta

        halo = cv2.GaussianBlur(rim, (25, 25), 0)
        # Slow pulse so the neon feels alive rather than static.
        pulse = 0.75 + 0.25 * float(np.sin(elapsed * 2.1))
        return to_uint8(
            frame.astype(np.float32) + halo * self._edge_glow * pulse
        )
