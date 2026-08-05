"""Glitch - corrupted datastream, the reality that fails to render."""

from __future__ import annotations

from typing import Any, Mapping

import cv2
import numpy as np

from omnivision.dimensions.base import Dimension, DimensionCategory, DimensionMeta
from omnivision.effects import block_glitch, pixel_sort, rgb_shift, scan_displace
from omnivision.utils.image import add_noise, ensure_bgr, to_uint8
from omnivision.utils.types import Frame


class GlitchDimension(Dimension):
    """Digital decay: datamoshing, channel tears and compression artefacts.

    Uses a *bursty* rather than constant intensity. Continuous glitching quickly
    reads as visual noise and the eye stops parsing it; intermittent bursts
    against near-clean footage keep each corruption surprising, which is how
    glitch art actually works.
    """

    meta = DimensionMeta(
        slug="glitch",
        name="Glitch Dimension",
        description="Corrupted datastream with datamoshing and channel tears",
        category=DimensionCategory.DIGITAL,
        work_scale=0.6,
        tags=("glitch", "digital", "animated"),
    )

    def __init__(self, **kwargs: Any) -> None:
        self._intensity = 0.65
        self._burst_rate = 0.45
        self._sorting = True
        self._blocks = True
        super().__init__(**kwargs)

    def configure(self, options: Mapping[str, Any]) -> None:
        """Accept ``intensity``, ``burst_rate``, ``sorting`` and ``blocks``."""
        self._intensity = float(options.get("intensity", self._intensity))
        self._burst_rate = float(options.get("burst_rate", self._burst_rate))
        self._sorting = bool(options.get("sorting", self._sorting))
        self._blocks = bool(options.get("blocks", self._blocks))

    def render(self, frame: Frame, elapsed: float) -> Frame:
        bgr = ensure_bgr(frame)

        # Burst envelope: mostly quiet, with sharp spikes of heavy corruption.
        burst = self._burst_envelope(elapsed)
        severity = self._intensity * burst

        result = bgr
        # A faint constant channel offset keeps it feeling unstable even at rest.
        result = rgb_shift(result, int(1 + severity * 8))

        if severity > 0.15:
            result = scan_displace(
                result, time=elapsed, amplitude=severity * 26, band_height=7
            )

        if self._blocks and severity > 0.3:
            result = block_glitch(
                result, intensity=severity, block_count=int(4 + severity * 14)
            )

        if self._sorting and severity > 0.55:
            # Pixel sorting is the most disruptive step, so reserve it for peaks.
            result = pixel_sort(result, threshold=int(190 - severity * 70))

        if severity > 0.45:
            result = self._corrupt_blocks(result, severity)
            result = add_noise(result, severity * 16, monochrome=False)

        return result

    def _burst_envelope(self, elapsed: float) -> float:
        """Return a 0-1 corruption level that spikes intermittently.

        Layered incommensurate sines give an irregular pattern that never
        visibly repeats within a dimension's 30-second window.
        """
        wave = (
            np.sin(elapsed * 2.7) * 0.5
            + np.sin(elapsed * 5.9 + 1.3) * 0.3
            + np.sin(elapsed * 11.3 + 0.7) * 0.2
        )
        # Raising to a power keeps the signal low most of the time and lets only
        # the coincident peaks through.
        normalised = (wave + 1.0) / 2.0
        return float(np.power(normalised, 1.0 + (1.0 - self._burst_rate) * 5.0))

    @staticmethod
    def _corrupt_blocks(frame: Frame, severity: float) -> Frame:
        """Overwrite random macroblocks with flat or shifted colour.

        Imitates a decoder losing reference data, so blocks freeze on stale or
        nonsensical values — the signature of real compression failure.
        """
        out = frame.copy()
        height, width = out.shape[:2]
        block = max(8, int(min(height, width) * 0.05))
        rng = np.random.default_rng()

        count = int(severity * 16)
        for _ in range(count):
            top = int(rng.integers(0, max(1, height - block)))
            left = int(rng.integers(0, max(1, width - block)))
            region = out[top : top + block, left : left + block]

            if rng.random() < 0.5:
                # Freeze the block to a single averaged colour.
                region[:] = region.mean(axis=(0, 1)).astype(np.uint8)
            else:
                # Rotate the channels, producing impossible colours.
                out[top : top + block, left : left + block] = np.roll(region, 1, axis=2)
        return out
