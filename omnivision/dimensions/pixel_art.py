"""Pixel Art - chunky pixels on a restricted palette."""

from __future__ import annotations

from typing import Any, Mapping

import cv2

from omnivision.dimensions.base import Dimension, DimensionCategory, DimensionMeta
from omnivision.effects import PaletteQuantizer
from omnivision.utils.image import adjust_saturation, apply_palette, ensure_bgr
from omnivision.utils.types import Frame


class PixelArtDimension(Dimension):
    """16-bit console aesthetic: large square pixels, few colours.

    Order of operations matters here. The frame is downscaled *first*, then
    quantised at that tiny size, then blown back up with nearest-neighbour. That
    ordering is both faster (quantising 80x45 pixels instead of 1280x720) and
    more authentic — real sprite art was drawn at low resolution on a fixed
    palette, not high-resolution art that was later pixelated.
    """

    meta = DimensionMeta(
        slug="pixel_art",
        name="Pixel Art",
        description="Low-resolution sprite art on a restricted palette",
        category=DimensionCategory.DIGITAL,
        tags=("retro-game", "8-bit"),
    )

    def __init__(self, **kwargs: Any) -> None:
        self._pixel_size = 8
        self._palette_colors = 24
        self._saturation = 1.3
        self._quantizer = PaletteQuantizer(colors=24, refresh_interval=60)
        super().__init__(**kwargs)

    def configure(self, options: Mapping[str, Any]) -> None:
        """Accept ``pixel_size``, ``palette_colors`` and ``saturation``."""
        self._pixel_size = max(2, int(options.get("pixel_size", self._pixel_size)))
        self._palette_colors = max(2, int(options.get("palette_colors", self._palette_colors)))
        self._saturation = float(options.get("saturation", self._saturation))
        self._quantizer = PaletteQuantizer(
            colors=self._palette_colors, refresh_interval=60
        )

    def on_enter(self) -> None:
        # Refit the palette for the new scene rather than reusing a stale one.
        self._quantizer.reset()

    def render(self, frame: Frame, elapsed: float) -> Frame:
        bgr = ensure_bgr(frame)
        height, width = bgr.shape[:2]

        small_w = max(8, width // self._pixel_size)
        small_h = max(8, height // self._pixel_size)
        small = cv2.resize(bgr, (small_w, small_h), interpolation=cv2.INTER_AREA)

        # Punchy colour before quantising, so the palette itself is vivid.
        small = adjust_saturation(small, self._saturation)
        small = self._quantizer.apply(small)

        # Nearest-neighbour upscale keeps the pixel edges perfectly hard.
        return cv2.resize(small, (width, height), interpolation=cv2.INTER_NEAREST)
