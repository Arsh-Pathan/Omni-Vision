"""Vintage Film - aged celluloid with dust, scratches and gate weave."""

from __future__ import annotations

from typing import Any, Mapping

import cv2
import numpy as np

from omnivision.dimensions.base import Dimension, DimensionCategory, DimensionMeta
from omnivision.effects import film_grain, sepia
from omnivision.utils.image import apply_gamma, ensure_bgr, to_uint8, vignette
from omnivision.utils.types import Frame


class VintageFilmDimension(Dimension):
    """Weathered 1920s projection.

    The details that sell "old film" are all temporal, so this dimension uses its
    ``elapsed`` clock rather than being a static grade:

    * **Gate weave** - the frame drifts because sprockets wore loose.
    * **Flicker** - inconsistent exposure between frames.
    * **Dust and scratches** - re-randomised per frame so debris pops in and out.
    """

    meta = DimensionMeta(
        slug="vintage_film",
        name="Vintage Film",
        description="Aged celluloid with flicker, dust and gate weave",
        category=DimensionCategory.RETRO,
        # Early film stock was soft and low-resolution, so this is faithful as
        # well as cheap. Dust specks are drawn at this scale and upscale nicely.
        work_scale=0.6,
        tags=("film", "sepia", "animated"),
    )

    def __init__(self, **kwargs: Any) -> None:
        self._sepia_strength = 0.85
        self._grain = 12.0
        self._flicker = 0.12
        self._weave = 2.5
        self._dust_density = 0.00018
        self._scratch_chance = 0.3
        self._rng = np.random.default_rng()
        super().__init__(**kwargs)

    def configure(self, options: Mapping[str, Any]) -> None:
        """Accept ``sepia``, ``grain``, ``flicker``, ``weave``, ``dust``, ``scratches``."""
        self._sepia_strength = float(options.get("sepia", self._sepia_strength))
        self._grain = float(options.get("grain", self._grain))
        self._flicker = float(options.get("flicker", self._flicker))
        self._weave = float(options.get("weave", self._weave))
        self._dust_density = float(options.get("dust", self._dust_density))
        self._scratch_chance = float(options.get("scratches", self._scratch_chance))

    def render(self, frame: Frame, elapsed: float) -> Frame:
        bgr = ensure_bgr(frame)

        if self._weave > 0:
            bgr = self._gate_weave(bgr, elapsed)

        aged = sepia(bgr, self._sepia_strength)
        # Old stock had limited dynamic range: crush the contrast a little.
        aged = cv2.convertScaleAbs(aged, alpha=0.9, beta=12)
        aged = apply_gamma(aged, 1.15)

        if self._flicker > 0:
            aged = self._apply_flicker(aged, elapsed)
        if self._grain > 0:
            aged = film_grain(aged, self._grain, scale=1.4)

        aged = self._add_damage(aged)
        return vignette(aged, 0.42, radius=0.95)

    def _gate_weave(self, frame: Frame, elapsed: float) -> Frame:
        """Drift the frame on two incommensurate sines so it never visibly loops."""
        offset_x = self._weave * np.sin(elapsed * 7.3)
        offset_y = self._weave * 0.6 * np.sin(elapsed * 5.1 + 1.7)
        matrix = np.float32([[1, 0, offset_x], [0, 1, offset_y]])
        return cv2.warpAffine(
            frame,
            matrix,
            (frame.shape[1], frame.shape[0]),
            borderMode=cv2.BORDER_REFLECT_101,
        )

    def _apply_flicker(self, frame: Frame, elapsed: float) -> Frame:
        """Vary exposure frame to frame, as an unstable arc lamp would."""
        # Layered fast sines plus noise: regular flicker reads as a modern strobe,
        # whereas real projector flicker is irregular.
        wobble = (
            np.sin(elapsed * 31.0) * 0.5
            + np.sin(elapsed * 47.0) * 0.3
            + self._rng.normal(0.0, 0.2)
        )
        gain = 1.0 + self._flicker * wobble
        return cv2.convertScaleAbs(frame, alpha=float(np.clip(gain, 0.7, 1.3)), beta=0)

    def _add_damage(self, frame: Frame) -> Frame:
        """Sprinkle dust specks and the occasional vertical scratch."""
        height, width = frame.shape[:2]
        out = frame

        speck_count = int(height * width * self._dust_density)
        if speck_count > 0:
            out = out.copy()
            xs = self._rng.integers(0, width, speck_count)
            ys = self._rng.integers(0, height, speck_count)
            # Mix of bright and dark debris, as on real prints.
            bright = self._rng.random(speck_count) > 0.4
            out[ys[bright], xs[bright]] = 235
            out[ys[~bright], xs[~bright]] = 25

        if self._rng.random() < self._scratch_chance:
            out = out if out is not frame else out.copy()
            x = int(self._rng.integers(0, width))
            thickness = int(self._rng.integers(1, 3))
            # A scratch is emulsion removed, so it reads brighter than the image.
            column = out[:, x : x + thickness].astype(np.int16) + 70
            out[:, x : x + thickness] = np.clip(column, 0, 255).astype(np.uint8)

        return out
