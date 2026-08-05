"""Watercolour - soft washes with pigment bleeding beyond the lines."""

from __future__ import annotations

from typing import Any, Mapping

import cv2
import numpy as np

from omnivision.dimensions.base import Dimension, DimensionCategory, DimensionMeta
from omnivision.effects import stylize
from omnivision.utils.image import ensure_bgr, to_uint8
from omnivision.utils.types import Frame


class WatercolourDimension(Dimension):
    """Translucent washes on textured paper.

    Three properties distinguish watercolour from any other painterly filter,
    and this reproduces all three:

    1. **Flat, bleeding colour regions** - from ``cv2.stylization``.
    2. **Darker edges where pigment pools** - real watercolour dries with a
       concentrated rim, faked here by darkening detected edges.
    3. **Paper grain showing through** - the wash is translucent, so the paper
       texture must remain visible.
    """

    meta = DimensionMeta(
        slug="watercolour",
        name="Watercolour",
        description="Translucent pigment washes on textured paper",
        category=DimensionCategory.PAINTERLY,
        # cv2.stylization is by far the most expensive filter here: ~90 ms even
        # at 0.4 scale. Watercolour is a deliberately soft, low-detail look, so
        # rendering at a quarter size costs almost nothing visually and brings
        # this comfortably under the frame budget.
        work_scale=0.22,
        tags=("painting", "soft", "classical-art"),
    )

    def __init__(self, **kwargs: Any) -> None:
        self._sigma_s = 60.0
        self._sigma_r = 0.5
        self._paper_strength = 0.13
        self._edge_pooling = 0.45
        self._paper: np.ndarray | None = None
        super().__init__(**kwargs)

    def configure(self, options: Mapping[str, Any]) -> None:
        """Accept ``sigma_s``, ``sigma_r``, ``paper`` and ``edge_pooling``."""
        self._sigma_s = float(options.get("sigma_s", self._sigma_s))
        self._sigma_r = float(options.get("sigma_r", self._sigma_r))
        self._paper_strength = float(options.get("paper", self._paper_strength))
        self._edge_pooling = float(options.get("edge_pooling", self._edge_pooling))

    def on_exit(self) -> None:
        self._paper = None

    def render(self, frame: Frame, elapsed: float) -> Frame:
        washed = stylize(frame, sigma_s=self._sigma_s, sigma_r=self._sigma_r)

        # Lift brightness and drop saturation slightly: watercolour is dilute,
        # never as dense as oil or acrylic.
        washed = cv2.convertScaleAbs(washed, alpha=0.92, beta=22)

        if self._edge_pooling > 0:
            washed = self._pool_edges(washed)
        return self._apply_paper(washed)

    def _pool_edges(self, frame: Frame) -> Frame:
        """Darken edges to mimic pigment collecting at a wash boundary."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 40, 110)
        # Blur the edge map so the darkening is a soft rim, not a hard line.
        rim = cv2.GaussianBlur(edges.astype(np.float32) / 255.0, (7, 7), 0)
        factor = 1.0 - rim * self._edge_pooling
        return to_uint8(frame.astype(np.float32) * factor[:, :, np.newaxis])

    def _apply_paper(self, frame: Frame) -> Frame:
        """Blend in cold-press paper grain."""
        if self._paper_strength <= 0:
            return frame
        bgr = ensure_bgr(frame)
        grain = self._paper_texture(bgr.shape[:2])
        return to_uint8(bgr.astype(np.float32) * grain[:, :, np.newaxis])

    def _paper_texture(self, shape: tuple[int, int]) -> np.ndarray:
        """Build (and cache) a blotchy paper-grain map in ``[0, 1]``."""
        if self._paper is not None and self._paper.shape == shape:
            return self._paper

        height, width = shape
        # Coarse noise upscaled gives the irregular tooth of cold-press paper,
        # which per-pixel noise cannot: the clumps need to be several pixels.
        rng = np.random.default_rng(7)
        coarse = rng.random((max(2, height // 6), max(2, width // 6))).astype(np.float32)
        grain = cv2.resize(coarse, (width, height), interpolation=cv2.INTER_LINEAR)
        grain = cv2.GaussianBlur(grain, (5, 5), 0)
        self._paper = (1.0 - self._paper_strength * (1.0 - grain)).astype(np.float32)
        return self._paper
