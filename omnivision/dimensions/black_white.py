"""Black & White - high-contrast monochrome photography."""

from __future__ import annotations

from typing import Any, Mapping

import cv2
import numpy as np

from omnivision.dimensions.base import Dimension, DimensionCategory, DimensionMeta
from omnivision.effects import film_grain
from omnivision.utils.image import ensure_bgr, sharpen, vignette
from omnivision.utils.types import Frame


class BlackWhiteDimension(Dimension):
    """Ansel-Adams-style monochrome: deep blacks, bright whites, real texture.

    A plain grayscale conversion looks muddy because it discards the photographic
    decisions that make black-and-white work. This applies two of them:

    * **Channel weighting.** Traditional B&W used colour filters — a red filter
      darkens skies and brightens skin. The weights here approximate that.
    * **An S-curve.** Film's characteristic curve compresses the extremes and
      expands the midtones, which is where the tonal separation comes from.
    """

    meta = DimensionMeta(
        slug="black_white",
        name="Black & White",
        description="High-contrast monochrome with film grain",
        category=DimensionCategory.RETRO,
        # Grain and sharpening dominate; keep near-full scale since B&W lives on
        # crisp detail, but trim enough to hit the frame budget.
        work_scale=0.75,
        tags=("monochrome", "photography"),
    )

    def __init__(self, **kwargs: Any) -> None:
        self._contrast = 1.25
        self._grain = 6.0
        self._vignette = 0.28
        #: Per-channel weights, BGR order. Reduced blue mimics a red filter.
        self._weights = (0.11, 0.55, 0.34)
        super().__init__(**kwargs)

    def configure(self, options: Mapping[str, Any]) -> None:
        """Accept ``contrast``, ``grain``, ``vignette`` and ``weights``."""
        self._contrast = float(options.get("contrast", self._contrast))
        self._grain = float(options.get("grain", self._grain))
        self._vignette = float(options.get("vignette", self._vignette))
        weights = options.get("weights")
        if weights is not None:
            if len(weights) != 3:
                raise ValueError("weights must have exactly three values (B, G, R)")
            self._weights = tuple(float(value) for value in weights)

    def render(self, frame: Frame, elapsed: float) -> Frame:
        bgr = ensure_bgr(frame).astype(np.float32)

        # Weighted channel mix rather than cv2.cvtColor, so the "filter" choice
        # is explicit and tunable.
        blue, green, red = cv2.split(bgr)
        luma = blue * self._weights[0] + green * self._weights[1] + red * self._weights[2]
        mono = np.clip(luma, 0, 255).astype(np.uint8)

        mono = cv2.LUT(mono, self._s_curve(self._contrast))
        result = cv2.cvtColor(mono, cv2.COLOR_GRAY2BGR)

        result = sharpen(result, 0.35)
        if self._grain > 0:
            result = film_grain(result, self._grain, scale=1.6)
        return vignette(result, self._vignette)

    @staticmethod
    def _s_curve(contrast: float) -> np.ndarray:
        """Build a film-like S-curve LUT.

        A smoothstep, pushed by *contrast*, deepens shadows and lifts highlights
        while keeping the midtone slope steep.
        """
        ramp = np.linspace(0.0, 1.0, 256, dtype=np.float32)
        smooth = ramp * ramp * (3.0 - 2.0 * ramp)
        curved = ramp + (smooth - ramp) * np.clip(contrast - 1.0, 0.0, 2.0)
        return np.clip(curved * 255.0, 0, 255).astype(np.uint8)
