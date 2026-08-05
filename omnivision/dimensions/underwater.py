"""Underwater - submerged in sunlit water."""

from __future__ import annotations

from typing import Any, Mapping

import cv2
import numpy as np

from omnivision.dimensions.base import Dimension, DimensionCategory, DimensionMeta
from omnivision.effects import caustics, channel_curves, ripple
from omnivision.utils.image import (
    adjust_saturation,
    ensure_bgr,
    linear_gradient,
    to_uint8,
    vignette,
)
from omnivision.utils.types import Frame


class UnderwaterDimension(Dimension):
    """Looking through several metres of seawater.

    Modelled on how water actually treats light, which is what makes it feel
    submerged rather than merely blue-tinted:

    * **Wavelength-dependent absorption.** Water absorbs red first, then green;
      blue travels furthest. Hence the red channel is strongly attenuated.
    * **Depth-graded haze.** Suspended particles scatter light, so contrast falls
      off with distance — approximated here as a vertical gradient.
    * **Caustics and refraction.** Surface waves focus sunlight into moving bands
      and bend the whole image.
    """

    meta = DimensionMeta(
        slug="underwater",
        name="Underwater Dimension",
        description="Submerged in seawater with caustics and refraction",
        category=DimensionCategory.SURREAL,
        work_scale=0.55,
        tags=("water", "animated", "atmospheric"),
    )

    def __init__(self, **kwargs: Any) -> None:
        self._ripple_amplitude = 5.0
        self._caustic_strength = 0.3
        self._haze = 0.3
        self._depth_tint = (150, 90, 25)  # BGR: deep blue-green
        self._particles = True
        self._rng = np.random.default_rng()
        super().__init__(**kwargs)

    def configure(self, options: Mapping[str, Any]) -> None:
        """Accept ``ripple``, ``caustics``, ``haze``, ``tint`` and ``particles``."""
        self._ripple_amplitude = float(options.get("ripple", self._ripple_amplitude))
        self._caustic_strength = float(options.get("caustics", self._caustic_strength))
        self._haze = float(options.get("haze", self._haze))
        tint = options.get("tint")
        if tint is not None:
            if len(tint) != 3:
                raise ValueError("tint must be a (B, G, R) triple")
            self._depth_tint = tuple(int(channel) for channel in tint)
        self._particles = bool(options.get("particles", self._particles))

    def render(self, frame: Frame, elapsed: float) -> Frame:
        bgr = ensure_bgr(frame)

        # Refraction from surface waves.
        if self._ripple_amplitude > 0:
            bgr = ripple(
                bgr,
                time=elapsed,
                amplitude=self._ripple_amplitude,
                wavelength=55.0,
                speed=1.4,
            )

        # Selective absorption: red dies first, blue survives.
        absorbed = channel_curves(
            bgr,
            blue=(1.08, 0.04),
            green=(0.94, 0.02),
            red=(0.55, 0.0),
        )
        absorbed = adjust_saturation(absorbed, 1.15)

        # Depth haze, heavier toward the bottom of the frame.
        if self._haze > 0:
            absorbed = self._apply_depth_haze(absorbed)

        if self._caustic_strength > 0:
            absorbed = caustics(
                absorbed, time=elapsed, strength=self._caustic_strength, scale=0.024
            )

        if self._particles:
            absorbed = self._add_particles(absorbed, elapsed)

        return vignette(absorbed, 0.4)

    def _apply_depth_haze(self, frame: Frame) -> Frame:
        """Blend toward the water colour, increasing with depth."""
        height, width = frame.shape[:2]
        # Bottom of frame = deeper = hazier.
        gradient = linear_gradient((height, width), vertical=True, reverse=True)
        weight = (gradient * self._haze)[:, :, np.newaxis]
        water = np.array(self._depth_tint, dtype=np.float32)
        return to_uint8(frame.astype(np.float32) * (1.0 - weight) + water * weight)

    def _add_particles(self, frame: Frame, elapsed: float) -> Frame:
        """Draw drifting marine snow.

        Positions derive from a fixed seed plus ``elapsed``, so particles move
        smoothly instead of flickering to new random spots each frame.
        """
        height, width = frame.shape[:2]
        count = max(12, int(width * height / 26_000))

        rng = np.random.default_rng(2024)
        base_x = rng.random(count)
        base_y = rng.random(count)
        speeds = 0.01 + rng.random(count) * 0.03
        sizes = rng.integers(1, 3, count)

        # Slow upward drift with a gentle horizontal sway.
        ys = ((base_y - elapsed * speeds) % 1.0) * height
        xs = ((base_x + np.sin(elapsed * 0.4 + base_y * 6.0) * 0.01) % 1.0) * width

        out = frame.copy()
        for x, y, size in zip(xs.astype(int), ys.astype(int), sizes):
            cv2.circle(out, (int(x), int(y)), int(size), (235, 245, 250), -1, cv2.LINE_AA)
        # Blur so the specks look suspended in water rather than drawn on glass.
        glow = cv2.GaussianBlur(out, (3, 3), 0)
        return cv2.addWeighted(out, 0.75, glow, 0.25, 0)
