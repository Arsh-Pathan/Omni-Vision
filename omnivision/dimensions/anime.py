"""Anime-inspired - soft cel shading with bloom and warm skin tones."""

from __future__ import annotations

from typing import Any, Mapping

import cv2
import numpy as np

from omnivision.dimensions.base import Dimension, DimensionCategory, DimensionMeta
from omnivision.effects import bloom_highlights, posterize_smooth
from omnivision.utils.image import adjust_saturation, ensure_bgr, to_gray, to_uint8
from omnivision.utils.types import Frame


class AnimeDimension(Dimension):
    """Anime cel look: few shading bands, soft glow, warm highlights.

    Distinguished from :mod:`~omnivision.dimensions.cartoon` by three choices
    that characterise the style rather than Western animation:

    * **Two-tone shading.** Anime typically uses one flat base colour plus a
      single darker shadow band, not a smooth ramp.
    * **Thin, sparse linework.** Only the strongest contours are inked.
    * **Diffuse bloom.** The soft-focus glow that dominates modern digital anime.

    An AnimeGAN ONNX model is used when available; the classical path below is
    the default and needs no weights.
    """

    meta = DimensionMeta(
        slug="anime",
        name="Anime Dimension",
        description="Cel-shaded anime styling with soft bloom",
        category=DimensionCategory.ILLUSTRATION,
        work_scale=0.5,
        requires_models=("anime_gan",),
        tags=("animation", "stylised"),
    )

    def __init__(self, **kwargs: Any) -> None:
        self._shade_bands = 3
        self._bloom = 0.55
        self._saturation = 1.3
        self._line_strength = 0.75
        super().__init__(**kwargs)

    def configure(self, options: Mapping[str, Any]) -> None:
        """Accept ``shade_bands``, ``bloom``, ``saturation``, ``line_strength``."""
        self._shade_bands = max(2, int(options.get("shade_bands", self._shade_bands)))
        self._bloom = float(options.get("bloom", self._bloom))
        self._saturation = float(options.get("saturation", self._saturation))
        self._line_strength = float(options.get("line_strength", self._line_strength))

    def render(self, frame: Frame, elapsed: float) -> Frame:
        model = self.model("anime_gan")
        if model is not None:
            return bloom_highlights(model.infer(frame), strength=self._bloom * 0.6)

        bgr = ensure_bgr(frame)

        # Flatten to a small number of shading bands.
        celled = posterize_smooth(bgr, levels=self._shade_bands + 2, blur=9)
        celled = adjust_saturation(celled, self._saturation)

        # Warm the highlights and cool the shadows, an anime colour-script staple.
        celled = self._tone_shift(celled)

        if self._line_strength > 0:
            celled = self._ink_lines(bgr, celled)

        return bloom_highlights(celled, threshold=165, strength=self._bloom, radius=25)

    @staticmethod
    def _tone_shift(frame: Frame) -> Frame:
        """Push highlights warm and shadows cool via a per-channel LUT."""
        ramp = np.arange(256, dtype=np.float32) / 255.0
        table = np.empty((256, 1, 3), dtype=np.uint8)
        # Blue lifted in shadows, red lifted in highlights.
        table[:, 0, 0] = np.clip((ramp + 0.06 * (1.0 - ramp)) * 255, 0, 255)
        table[:, 0, 1] = np.clip(ramp * 255, 0, 255)
        table[:, 0, 2] = np.clip((ramp + 0.07 * ramp) * 255, 0, 255)
        return cv2.LUT(frame, table)

    def _ink_lines(self, source: Frame, target: Frame) -> Frame:
        """Draw thin dark lines on the strongest contours only."""
        gray = to_gray(source)
        # A high Canny threshold keeps only major contours: anime linework is
        # sparse and deliberate, unlike the dense outlines of a cartoon filter.
        contours = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 110, 220)
        rim = cv2.GaussianBlur(contours.astype(np.float32) / 255.0, (3, 3), 0)
        factor = 1.0 - rim * self._line_strength
        return to_uint8(target.astype(np.float32) * factor[:, :, np.newaxis])
