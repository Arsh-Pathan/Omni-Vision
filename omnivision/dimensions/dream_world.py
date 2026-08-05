"""Dream World - a soft, drifting, half-remembered reality."""

from __future__ import annotations

from typing import Any, Mapping

import cv2
import numpy as np

from omnivision.dimensions.base import Dimension, DimensionCategory, DimensionMeta
from omnivision.effects import bloom_highlights, wave_columns
from omnivision.utils.image import (
    adjust_saturation,
    apply_gamma,
    blend,
    ensure_bgr,
    shift_hue,
    to_uint8,
    vignette,
)
from omnivision.utils.types import Frame


class DreamWorldDimension(Dimension):
    """Hazy, unstable, pastel — the texture of a dream.

    The key trick is the *echo*: a delayed, offset ghost of the frame blended
    underneath. That produces the smeared, uncertain quality of dream imagery,
    where things don't hold a single definite position. A plain blur would only
    look out of focus.
    """

    meta = DimensionMeta(
        slug="dream_world",
        name="Dream World",
        description="Soft pastel haze with drifting ghost echoes",
        category=DimensionCategory.SURREAL,
        # Everything here is soft focus, so low resolution is invisible.
        work_scale=0.45,
        tags=("surreal", "soft", "animated"),
    )

    def __init__(self, **kwargs: Any) -> None:
        self._softness = 0.65
        self._drift = 4.0
        self._echo = 0.35
        self._hue_drift = 8.0
        #: Rolling accumulator holding the ghost of previous frames.
        self._echo_buffer: np.ndarray | None = None
        super().__init__(**kwargs)

    def configure(self, options: Mapping[str, Any]) -> None:
        """Accept ``softness``, ``drift``, ``echo`` and ``hue_drift``."""
        self._softness = float(options.get("softness", self._softness))
        self._drift = float(options.get("drift", self._drift))
        self._echo = float(options.get("echo", self._echo))
        self._hue_drift = float(options.get("hue_drift", self._hue_drift))

    def on_enter(self) -> None:
        # Start clean so the first frame is not haunted by the previous dimension.
        self._echo_buffer = None

    def on_exit(self) -> None:
        self._echo_buffer = None

    def render(self, frame: Frame, elapsed: float) -> Frame:
        bgr = ensure_bgr(frame)

        # Gentle vertical drift, as if the scene were breathing.
        if self._drift > 0:
            bgr = wave_columns(
                bgr, time=elapsed * 0.6, amplitude=self._drift, frequency=1.4
            )

        # Pastel grade: lifted blacks, reduced contrast, pushed toward pink.
        pastel = cv2.convertScaleAbs(bgr, alpha=0.82, beta=42)
        pastel = apply_gamma(pastel, 0.88)
        pastel = adjust_saturation(pastel, 0.85)
        if self._hue_drift:
            pastel = shift_hue(pastel, float(np.sin(elapsed * 0.3) * self._hue_drift))

        # Diffusion glow: blend a heavily blurred copy for the soft-focus look.
        if self._softness > 0:
            blurred = cv2.GaussianBlur(pastel, (0, 0), 6.0)
            pastel = blend(pastel, blurred, self._softness * 0.6)

        if self._echo > 0:
            pastel = self._apply_echo(pastel, elapsed)

        glowing = bloom_highlights(pastel, threshold=150, strength=0.55, radius=41)
        return vignette(glowing, 0.3)

    def _apply_echo(self, frame: Frame, elapsed: float) -> Frame:
        """Blend a slowly-decaying, drifting ghost of previous frames."""
        current = frame.astype(np.float32)

        if self._echo_buffer is None or self._echo_buffer.shape != current.shape:
            self._echo_buffer = current.copy()
            return frame

        # Offset the stored echo so the ghost separates from the live image.
        height, width = frame.shape[:2]
        dx = np.sin(elapsed * 0.7) * width * 0.008
        dy = np.cos(elapsed * 0.5) * height * 0.008
        matrix = np.float32([[1, 0, dx], [0, 1, dy]])
        drifted = cv2.warpAffine(
            self._echo_buffer, matrix, (width, height), borderMode=cv2.BORDER_REFLECT_101
        )

        # Exponential decay keeps a trail a few frames long without unbounded growth.
        self._echo_buffer = drifted * 0.82 + current * 0.18
        return to_uint8(current * (1.0 - self._echo) + drifted * self._echo)
