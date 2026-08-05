"""Golden World - everything gilded in polished gold."""

from __future__ import annotations

from typing import Any, Mapping

import cv2
import numpy as np

from omnivision.dimensions.base import Dimension, DimensionCategory, DimensionMeta
from omnivision.effects import bloom_highlights, duotone_gradient, specular_highlight
from omnivision.utils.image import ensure_bgr, sharpen, to_uint8, vignette
from omnivision.utils.types import Frame


class GoldenDimension(Dimension):
    """The Midas touch: polished, reflective gold.

    Gold's distinctive quality is that it is a *metal* — its specular reflection
    is tinted by the metal itself, not white as with dielectrics like glass or
    plastic. Reproducing that coloured highlight is what separates convincing
    gold from a yellow-tinted image.
    """

    meta = DimensionMeta(
        slug="golden",
        name="Golden World",
        description="Polished reflective gold with metallic highlights",
        category=DimensionCategory.MATERIAL,
        work_scale=0.55,
        tags=("material", "metal", "luxury"),
    )

    def __init__(self, **kwargs: Any) -> None:
        self._polish = 0.95
        self._contrast = 1.2
        self._engrave = 0.35
        self._rose = False
        super().__init__(**kwargs)

    def configure(self, options: Mapping[str, Any]) -> None:
        """Accept ``polish``, ``contrast``, ``engrave`` and ``rose`` (rose gold)."""
        self._polish = float(options.get("polish", self._polish))
        self._contrast = float(options.get("contrast", self._contrast))
        self._engrave = float(options.get("engrave", self._engrave))
        self._rose = bool(options.get("rose", self._rose))

    def render(self, frame: Frame, elapsed: float) -> Frame:
        bgr = ensure_bgr(frame)

        # Sharpen first: metal reflections show crisp detail, and the engraved
        # relief below reads better from strong gradients.
        prepared = sharpen(cv2.bilateralFilter(bgr, 7, 60, 60), 0.5)

        # Gold ramp. Shadows are brown-olive rather than grey, because gold
        # reflects its own colour even in shadow.
        stops = (
            [
                (0.0, (18, 20, 42)),
                (0.3, (48, 78, 130)),
                (0.6, (95, 150, 205)),
                (0.85, (165, 205, 240)),
                (1.0, (235, 248, 255)),
            ]
            if self._rose
            else [
                (0.0, (10, 22, 34)),
                (0.3, (30, 82, 120)),
                (0.6, (60, 150, 200)),
                (0.85, (130, 205, 240)),
                (1.0, (215, 245, 255)),
            ]
        )
        gilded = duotone_gradient(prepared, stops)
        gilded = cv2.convertScaleAbs(gilded, alpha=self._contrast, beta=-12)

        if self._engrave > 0:
            gilded = self._add_relief(prepared, gilded)

        if self._polish > 0:
            # Very tight highlight, tinted gold rather than white — the defining
            # optical property of a metal.
            highlight = specular_highlight(
                prepared, strength=self._polish, shininess=60.0
            )
            metallic = gilded.astype(np.float32)
            metallic[:, :, 0] += highlight * 150.0  # B, least
            metallic[:, :, 1] += highlight * 225.0  # G
            metallic[:, :, 2] += highlight * 255.0  # R, most
            gilded = to_uint8(metallic)

        glowing = bloom_highlights(gilded, threshold=200, strength=0.6, radius=31)
        return vignette(glowing, 0.28)

    def _add_relief(self, source: Frame, target: Frame) -> Frame:
        """Add embossed relief, as if the image were struck into the metal."""
        gray = cv2.cvtColor(source, cv2.COLOR_BGR2GRAY).astype(np.float32)
        # Directional gradient = lit from the upper left.
        kernel = np.array(
            [[-2, -1, 0], [-1, 0, 1], [0, 1, 2]], dtype=np.float32
        )
        relief = cv2.filter2D(gray, cv2.CV_32F, kernel) / 255.0
        relief = cv2.GaussianBlur(relief, (3, 3), 0) * self._engrave
        return to_uint8(target.astype(np.float32) + relief[:, :, np.newaxis] * 190.0)
