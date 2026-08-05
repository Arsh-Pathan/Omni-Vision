"""Pencil Sketch - graphite on paper."""

from __future__ import annotations

from typing import Any, Mapping

import cv2
import numpy as np

from omnivision.dimensions.base import Dimension, DimensionCategory, DimensionMeta
from omnivision.effects import crosshatch, pencil_sketch
from omnivision.utils.image import blend, to_uint8, vignette
from omnivision.utils.types import Frame


class PencilSketchDimension(Dimension):
    """Hand-drawn graphite rendering.

    ``cv2.pencilSketch`` handles the tonal shading. Layering faint crosshatching
    into the darkest areas is what stops it looking like a mechanical filter —
    real pencil shading is built from strokes, not smooth gradients.
    """

    meta = DimensionMeta(
        slug="pencil_sketch",
        name="Pencil Sketch",
        description="Graphite shading and crosshatched shadows on paper",
        category=DimensionCategory.ILLUSTRATION,
        work_scale=0.4,
        tags=("drawing", "monochrome"),
    )

    def __init__(self, **kwargs: Any) -> None:
        self._sigma_s = 60.0
        self._sigma_r = 0.07
        self._shade = 0.05
        self._hatching = 0.3
        self._colored = False
        super().__init__(**kwargs)

    def configure(self, options: Mapping[str, Any]) -> None:
        """Accept ``sigma_s``, ``sigma_r``, ``shade``, ``hatching``, ``colored``."""
        self._sigma_s = float(options.get("sigma_s", self._sigma_s))
        self._sigma_r = float(options.get("sigma_r", self._sigma_r))
        self._shade = float(options.get("shade", self._shade))
        self._hatching = float(options.get("hatching", self._hatching))
        self._colored = bool(options.get("colored", self._colored))

    def render(self, frame: Frame, elapsed: float) -> Frame:
        sketch = pencil_sketch(
            frame,
            sigma_s=self._sigma_s,
            sigma_r=self._sigma_r,
            shade_factor=self._shade,
            colored=self._colored,
        )

        if self._hatching > 0:
            # Multiply-blend hatching so it darkens without washing out.
            hatch = crosshatch(frame, spacing=5, threshold=95)
            shaded = cv2.multiply(
                sketch.astype(np.float32) / 255.0,
                hatch.astype(np.float32) / 255.0,
            )
            sketch = blend(sketch, to_uint8(shaded * 255.0), self._hatching)

        return vignette(sketch, 0.12)
