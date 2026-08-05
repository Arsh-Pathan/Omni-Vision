"""Marble - carved stone with mineral veining."""

from __future__ import annotations

from typing import Any, Mapping

import cv2
import numpy as np

from omnivision.dimensions.base import Dimension, DimensionCategory, DimensionMeta
from omnivision.effects import specular_highlight
from omnivision.utils.image import ensure_bgr, to_gray, to_uint8, vignette
from omnivision.utils.types import Frame


class MarbleDimension(Dimension):
    """Classical sculpture in polished Carrara marble.

    Two properties make marble unmistakable, and both are reproduced:

    * **Veining.** Grey mineral seams running through near-white stone. Generated
      here as a turbulent sine field, the standard procedural marble technique.
    * **Subsurface scattering.** Light penetrates a few millimetres before
      scattering back out, which is why marble looks soft and luminous rather
      than chalky. Approximated by blending in a blurred copy of the luminance.
    """

    meta = DimensionMeta(
        slug="marble",
        name="Marble Dimension",
        description="Polished white marble with grey mineral veining",
        category=DimensionCategory.MATERIAL,
        work_scale=0.5,
        tags=("material", "stone", "sculpture"),
    )

    def __init__(self, **kwargs: Any) -> None:
        self._vein_strength = 0.32
        self._vein_scale = 0.016
        self._polish = 0.7
        self._subsurface = 0.35
        self._veins: np.ndarray | None = None
        super().__init__(**kwargs)

    def configure(self, options: Mapping[str, Any]) -> None:
        """Accept ``vein_strength``, ``vein_scale``, ``polish`` and ``subsurface``."""
        self._vein_strength = float(options.get("vein_strength", self._vein_strength))
        self._vein_scale = float(options.get("vein_scale", self._vein_scale))
        self._polish = float(options.get("polish", self._polish))
        self._subsurface = float(options.get("subsurface", self._subsurface))
        self._veins = None

    def on_exit(self) -> None:
        self._veins = None

    def render(self, frame: Frame, elapsed: float) -> Frame:
        bgr = ensure_bgr(frame)

        # Reduce to sculptural form: marble carries no surface colour of its own.
        stone = to_gray(cv2.bilateralFilter(bgr, 9, 90, 90)).astype(np.float32) / 255.0

        # Compress into marble's narrow, bright tonal range.
        stone = 0.42 + stone * 0.55

        if self._subsurface > 0:
            # Blurred luminance added back = light diffusing beneath the surface.
            scattered = cv2.GaussianBlur(stone, (0, 0), 9.0)
            stone = stone * (1.0 - self._subsurface) + scattered * self._subsurface

        if self._vein_strength > 0:
            stone = stone * self._vein_map(stone.shape[:2])

        # Slightly warm, creamy white rather than neutral grey.
        marble = np.empty((*stone.shape, 3), dtype=np.float32)
        marble[:, :, 0] = stone * 244.0  # B
        marble[:, :, 1] = stone * 248.0  # G
        marble[:, :, 2] = stone * 252.0  # R
        result = to_uint8(marble)

        if self._polish > 0:
            # Tight, bright highlight: polished stone is quite specular.
            highlight = specular_highlight(result, strength=self._polish, shininess=38.0)
            result = to_uint8(
                result.astype(np.float32) + highlight[:, :, np.newaxis] * 230.0
            )

        return vignette(result, 0.25)

    def _vein_map(self, shape: tuple[int, int]) -> np.ndarray:
        """Build a cached procedural vein pattern in ``[0, 1]``.

        Uses the classic turbulence-displaced sine: a smooth sine banding is
        warped by multi-octave noise, giving the irregular branching seams of
        real stone instead of regular stripes.
        """
        if self._veins is not None and self._veins.shape == shape:
            return self._veins

        height, width = shape
        rng = np.random.default_rng(3)

        # Multi-octave value noise for the turbulence term.
        turbulence = np.zeros((height, width), dtype=np.float32)
        amplitude = 1.0
        for octave in range(4):
            divisor = 2 ** (4 - octave)
            layer = rng.random(
                (max(2, height // divisor), max(2, width // divisor))
            ).astype(np.float32)
            turbulence += (
                cv2.resize(layer, (width, height), interpolation=cv2.INTER_CUBIC)
                * amplitude
            )
            amplitude *= 0.5

        ys, xs = np.mgrid[0:height, 0:width].astype(np.float32)
        # Diagonal banding warped by turbulence produces the seams.
        pattern = np.sin((xs + ys * 0.6) * self._vein_scale + turbulence * 6.0)
        # Sharp, thin veins: take the ridge of the sine, not the whole wave.
        veins = 1.0 - np.power(np.abs(pattern), 0.35) * self._vein_strength

        self._veins = np.clip(veins, 0.0, 1.0).astype(np.float32)
        return self._veins
