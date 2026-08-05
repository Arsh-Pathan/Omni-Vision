"""Chocolate - moulded, tempered cocoa."""

from __future__ import annotations

from typing import Any, Mapping

import cv2
import numpy as np

from omnivision.dimensions.base import Dimension, DimensionCategory, DimensionMeta
from omnivision.effects import duotone_gradient, specular_highlight
from omnivision.utils.image import ensure_bgr, to_uint8, vignette
from omnivision.utils.types import Frame


class ChocolateDimension(Dimension):
    """The world cast in tempered chocolate.

    Well-tempered chocolate has a specific look: a *glossy* surface (from stable
    cocoa-butter crystals) over a deep, warm brown that is nearly black in
    shadow. Both matter — matte brown reads as mud, so the sharp specular
    highlight is what makes it appetising.
    """

    meta = DimensionMeta(
        slug="chocolate",
        name="Chocolate Dimension",
        description="Glossy tempered chocolate in deep cocoa browns",
        category=DimensionCategory.MATERIAL,
        work_scale=0.55,
        tags=("material", "food", "glossy"),
    )

    def __init__(self, **kwargs: Any) -> None:
        self._gloss = 0.85
        self._depth = 1.0
        self._milk = False
        super().__init__(**kwargs)

    def configure(self, options: Mapping[str, Any]) -> None:
        """Accept ``gloss``, ``depth`` and ``milk`` (lighter milk-chocolate tone)."""
        self._gloss = float(options.get("gloss", self._gloss))
        self._depth = float(options.get("depth", self._depth))
        self._milk = bool(options.get("milk", self._milk))

    def render(self, frame: Frame, elapsed: float) -> Frame:
        bgr = ensure_bgr(frame)

        # Smooth into moulded, rounded forms.
        smoothed = cv2.bilateralFilter(bgr, 9, 100, 100)

        # Map luminance onto a cocoa ramp. Note the very dark shadow end: real
        # chocolate is almost black where unlit, which is what gives it depth.
        stops = (
            [
                (0.0, (8, 14, 26)),
                (0.35, (30, 52, 82)),
                (0.65, (60, 98, 140)),
                (0.88, (110, 158, 200)),
                (1.0, (200, 230, 250)),
            ]
            if self._milk
            else [
                (0.0, (4, 8, 16)),
                (0.35, (16, 30, 52)),
                (0.65, (34, 60, 96)),
                (0.88, (70, 110, 155)),
                (1.0, (170, 205, 235)),
            ]
        )
        cocoa = duotone_gradient(smoothed, stops)

        if self._depth != 1.0:
            cocoa = cv2.convertScaleAbs(cocoa, alpha=self._depth, beta=0)

        if self._gloss > 0:
            # High shininess gives the tight, wet-looking highlight of temper.
            highlight = specular_highlight(
                smoothed, strength=self._gloss, shininess=52.0
            )
            # Warm-tinted highlight, as light reflecting off brown gloss.
            glossy = cocoa.astype(np.float32)
            glossy[:, :, 0] += highlight * 200.0
            glossy[:, :, 1] += highlight * 225.0
            glossy[:, :, 2] += highlight * 245.0
            cocoa = to_uint8(glossy)

        return vignette(cocoa, 0.3)
