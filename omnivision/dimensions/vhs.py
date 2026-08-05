"""VHS - worn magnetic tape played through a CRT."""

from __future__ import annotations

from typing import Any, Mapping

import cv2
import numpy as np

from omnivision.dimensions.base import Dimension, DimensionCategory, DimensionMeta
from omnivision.effects import (
    color_bleed,
    rgb_shift,
    scanlines,
    vhs_tracking,
)
from omnivision.utils.image import add_noise, barrel_distort, ensure_bgr, to_uint8
from omnivision.utils.types import Frame


class VhsDimension(Dimension):
    """Third-generation VHS dub: bleeding chroma, tracking errors, CRT curve.

    Built from the actual failure modes of the format, in the order the signal
    would have encountered them:

    1. **Chroma bandwidth loss** - VHS gave colour a fraction of luma's
       bandwidth, so colour smears horizontally. The single most identifiable
       VHS artefact.
    2. **Tracking errors** - head misalignment tears bands sideways.
    3. **Tape noise** - additive luminance hiss.
    4. **CRT geometry** - barrel distortion and scanlines from the display.
    """

    meta = DimensionMeta(
        slug="vhs",
        name="VHS Dimension",
        description="Degraded magnetic tape with tracking errors and CRT curve",
        category=DimensionCategory.RETRO,
        # VHS was a low-resolution format, so rendering small is authentic as
        # well as fast -- the softness is part of the look.
        work_scale=0.5,
        tags=("analogue", "glitch", "animated"),
    )

    def __init__(self, **kwargs: Any) -> None:
        self._scanline_strength = 0.28
        self._bleed = 6
        self._tracking = 0.5
        self._noise = 7.0
        self._curvature = 0.06
        self._chroma_shift = 3
        super().__init__(**kwargs)

    def configure(self, options: Mapping[str, Any]) -> None:
        """Accept ``scanline_strength``, ``bleed``, ``tracking``, ``noise``,
        ``curvature`` and ``chroma_shift``."""
        self._scanline_strength = float(
            options.get("scanline_strength", self._scanline_strength)
        )
        self._bleed = max(0, int(options.get("bleed", self._bleed)))
        self._tracking = float(options.get("tracking", self._tracking))
        self._noise = float(options.get("noise", self._noise))
        self._curvature = float(options.get("curvature", self._curvature))
        self._chroma_shift = max(0, int(options.get("chroma_shift", self._chroma_shift)))

    def render(self, frame: Frame, elapsed: float) -> Frame:
        bgr = ensure_bgr(frame)

        # Slightly desaturated, warm-shifted base: tape lost colour fidelity.
        result = cv2.convertScaleAbs(bgr, alpha=0.97, beta=6)

        if self._bleed > 0:
            result = color_bleed(result, self._bleed)
        if self._chroma_shift > 0:
            result = rgb_shift(result, self._chroma_shift)
        if self._tracking > 0:
            result = vhs_tracking(result, intensity=self._tracking, band_count=3)
        if self._noise > 0:
            result = add_noise(result, self._noise, monochrome=True)

        # A slow horizontal wobble, as if the tape speed were unstable.
        result = self._head_switching_noise(result, elapsed)

        if self._curvature > 0:
            result = barrel_distort(result, self._curvature)
        if self._scanline_strength > 0:
            # Crawling scanlines: an interlaced signal on a CRT never sits still.
            offset = int(elapsed * 60) % 4
            result = scanlines(
                result, strength=self._scanline_strength, thickness=2, offset=offset
            )
        return result

    @staticmethod
    def _head_switching_noise(frame: Frame, elapsed: float) -> Frame:
        """Add the torn noise band VHS showed at the very bottom of the picture.

        Caused by the video head switching mid-field; it appeared just below the
        visible area and is a strong VHS tell.
        """
        height, width = frame.shape[:2]
        band_height = max(3, int(height * 0.022))
        top = height - band_height

        out = frame.copy()
        band = out[top:].astype(np.float32)
        # Heavy noise plus a random horizontal roll.
        noise = np.random.normal(0.0, 45.0, band.shape).astype(np.float32)
        shift = int(np.sin(elapsed * 3.0) * width * 0.04)
        out[top:] = to_uint8(np.roll(band + noise, shift, axis=1))
        return out
