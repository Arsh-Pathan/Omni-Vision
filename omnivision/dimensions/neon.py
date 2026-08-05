"""Neon - glowing tube outlines against near-black."""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from omnivision.dimensions.base import Dimension, DimensionCategory, DimensionMeta
from omnivision.effects import neon_edges
from omnivision.utils.image import ensure_bgr, shift_hue
from omnivision.utils.types import Frame


class NeonDimension(Dimension):
    """The world drawn in glowing neon tubing.

    Distinct from :mod:`~omnivision.dimensions.cyberpunk`: that one grades a
    photographic image, whereas this one *discards* the image and keeps only
    glowing contours on black. The hue cycles slowly so the tubes shift colour
    over the dimension's 30-second window.
    """

    meta = DimensionMeta(
        slug="neon",
        name="Neon Dimension",
        description="Glowing neon tube outlines drawn on darkness",
        category=DimensionCategory.DIGITAL,
        # Everything here is glow, so detail is discarded by design.
        work_scale=0.6,
        tags=("neon", "glow", "animated"),
    )

    def __init__(self, **kwargs: Any) -> None:
        self._thickness = 2
        self._glow_radius = 25
        self._intensity = 1.7
        self._hue_cycle = True
        self._cycle_speed = 12.0
        super().__init__(**kwargs)

    def configure(self, options: Mapping[str, Any]) -> None:
        """Accept ``thickness``, ``glow_radius``, ``intensity``, ``hue_cycle``,
        ``cycle_speed``."""
        self._thickness = max(1, int(options.get("thickness", self._thickness)))
        self._glow_radius = max(3, int(options.get("glow_radius", self._glow_radius)))
        self._intensity = float(options.get("intensity", self._intensity))
        self._hue_cycle = bool(options.get("hue_cycle", self._hue_cycle))
        self._cycle_speed = float(options.get("cycle_speed", self._cycle_speed))

    def render(self, frame: Frame, elapsed: float) -> Frame:
        glowing = neon_edges(
            ensure_bgr(frame),
            color=(255, 70, 210),      # magenta primary
            secondary=(255, 235, 80),  # warm highlight on strong edges
            thickness=self._thickness,
            glow_radius=self._glow_radius,
            intensity=self._intensity,
        )

        if self._hue_cycle:
            # Rotating hue keeps a static pose visually alive for 30 seconds.
            glowing = shift_hue(glowing, (elapsed * self._cycle_speed) % 360.0)
        return glowing
