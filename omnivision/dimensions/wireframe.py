"""Wireframe - a glowing vector mesh over void."""

from __future__ import annotations

from typing import Any, Mapping

import cv2
import numpy as np

from omnivision.dimensions.base import Dimension, DimensionCategory, DimensionMeta
from omnivision.effects import bloom_highlights, wireframe
from omnivision.utils.image import ensure_bgr, to_uint8
from omnivision.utils.types import Frame


class WireframeDimension(Dimension):
    """Holographic mesh: green vector lines on black, with a scanning sweep.

    The animated sweep line is what turns a static mesh into something that reads
    as an active scan — it implies the system is looking at you.
    """

    meta = DimensionMeta(
        slug="wireframe",
        name="Wireframe Dimension",
        description="Glowing vector mesh with an animated scan sweep",
        category=DimensionCategory.GEOMETRIC,
        work_scale=0.5,
        tags=("geometric", "holographic", "animated"),
    )

    def __init__(self, **kwargs: Any) -> None:
        self._max_points = 340
        self._min_distance = 15
        self._line_color = (120, 255, 90)   # BGR: phosphor green
        self._show_sweep = True
        self._sweep_speed = 0.35
        self._glow = 0.5
        super().__init__(**kwargs)

    def configure(self, options: Mapping[str, Any]) -> None:
        """Accept ``max_points``, ``min_distance``, ``line_color``, ``sweep``,
        ``sweep_speed`` and ``glow``."""
        self._max_points = max(16, int(options.get("max_points", self._max_points)))
        self._min_distance = max(4, int(options.get("min_distance", self._min_distance)))
        color = options.get("line_color")
        if color is not None:
            if len(color) != 3:
                raise ValueError("line_color must be a (B, G, R) triple")
            self._line_color = tuple(int(channel) for channel in color)
        self._show_sweep = bool(options.get("sweep", self._show_sweep))
        self._sweep_speed = float(options.get("sweep_speed", self._sweep_speed))
        self._glow = float(options.get("glow", self._glow))

    def render(self, frame: Frame, elapsed: float) -> Frame:
        mesh = wireframe(
            frame,
            max_points=self._max_points,
            min_distance=self._min_distance,
            line_color=self._line_color,
            background=(6, 8, 10),
            vertex_color=(220, 255, 220),
        )

        if self._show_sweep:
            mesh = self._add_sweep(mesh, elapsed)
        return bloom_highlights(mesh, threshold=90, strength=self._glow, radius=21)

    def _add_sweep(self, frame: Frame, elapsed: float) -> Frame:
        """Add a soft horizontal band travelling down the frame."""
        height, width = frame.shape[:2]
        # Triangle wave so the sweep bounces rather than jumping back to the top.
        phase = (elapsed * self._sweep_speed) % 2.0
        position = phase if phase <= 1.0 else 2.0 - phase
        center = position * height

        band = max(8, int(height * 0.09))
        rows = np.arange(height, dtype=np.float32)
        # Gaussian falloff gives a soft-edged band.
        profile = np.exp(-(((rows - center) / band) ** 2)) * 0.55

        glow = np.zeros_like(frame, dtype=np.float32)
        glow += np.array(self._line_color, dtype=np.float32)
        glow *= profile[:, np.newaxis, np.newaxis]
        return to_uint8(frame.astype(np.float32) + glow)
