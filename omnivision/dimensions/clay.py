"""Clay - stop-motion plasticine."""

from __future__ import annotations

from typing import Any, Mapping

import cv2
import numpy as np

from omnivision.dimensions.base import Dimension, DimensionCategory, DimensionMeta
from omnivision.effects import posterize_smooth, specular_highlight
from omnivision.utils.image import adjust_saturation, ensure_bgr, to_uint8, vignette
from omnivision.utils.types import Frame


class ClayDimension(Dimension):
    """Aardman-style plasticine modelling.

    Clay has a recognisable material signature this reproduces:

    * **Matte, broad shading.** Plasticine scatters light diffusely, so tones sit
      in a few soft bands rather than a smooth gradient.
    * **Thumbprint texture.** Hand-modelled surfaces are never perfectly smooth;
      the fine surface noise is what makes it read as clay rather than plastic.
    * **Slightly desaturated, earthy colour** with a broad, soft specular sheen.
    """

    meta = DimensionMeta(
        slug="clay",
        name="Clay Dimension",
        description="Hand-modelled plasticine with thumbprint texture",
        category=DimensionCategory.MATERIAL,
        # Two bilateral passes dominate the cost and clay is a deliberately soft,
        # rounded look, so half resolution is a free win.
        work_scale=0.45,
        tags=("material", "stop-motion"),
    )

    def __init__(self, **kwargs: Any) -> None:
        self._shade_bands = 6
        self._texture_strength = 0.1
        self._sheen = 0.28
        self._saturation = 0.9
        self._texture: np.ndarray | None = None
        super().__init__(**kwargs)

    def configure(self, options: Mapping[str, Any]) -> None:
        """Accept ``shade_bands``, ``texture``, ``sheen`` and ``saturation``."""
        self._shade_bands = max(3, int(options.get("shade_bands", self._shade_bands)))
        self._texture_strength = float(options.get("texture", self._texture_strength))
        self._sheen = float(options.get("sheen", self._sheen))
        self._saturation = float(options.get("saturation", self._saturation))
        self._texture = None

    def on_exit(self) -> None:
        self._texture = None

    def render(self, frame: Frame, elapsed: float) -> Frame:
        bgr = ensure_bgr(frame)

        # Heavy edge-preserving smoothing gives the soft, rounded clay forms.
        smoothed = cv2.bilateralFilter(bgr, 9, 110, 110)
        smoothed = cv2.bilateralFilter(smoothed, 9, 90, 90)

        # Few tonal bands: matte material has broad, flat shading.
        banded = posterize_smooth(smoothed, levels=self._shade_bands, blur=5)
        banded = adjust_saturation(banded, self._saturation)
        # Warm, earthy shift toward terracotta.
        banded = cv2.convertScaleAbs(banded, alpha=0.97, beta=10)

        if self._texture_strength > 0:
            banded = cv2.multiply(
                banded, self._thumbprint(banded.shape[:2]), dtype=cv2.CV_8U
            )

        if self._sheen > 0:
            # Wide, dim highlight: clay is matte, so shininess stays low.
            highlight = specular_highlight(
                banded, strength=self._sheen, shininess=6.0
            )
            banded = to_uint8(
                banded.astype(np.float32) + highlight[:, :, np.newaxis] * 190.0
            )

        return vignette(banded, 0.22)

    def _thumbprint(self, shape: tuple[int, int]) -> np.ndarray:
        """Build a cached fine surface-irregularity map."""
        if self._texture is not None and self._texture.shape[:2] == shape:
            return self._texture

        height, width = shape
        rng = np.random.default_rng(5)
        # Mid-frequency noise: coarse enough to read as fingerprints and dents,
        # fine enough not to look like a separate overlay.
        coarse = rng.random((max(2, height // 4), max(2, width // 4))).astype(np.float32)
        bumps = cv2.resize(coarse, (width, height), interpolation=cv2.INTER_CUBIC)
        bumps = cv2.GaussianBlur(bumps, (5, 5), 0)
        modulation = 1.0 - self._texture_strength * (1.0 - bumps)
        self._texture = cv2.merge([modulation.astype(np.float32)] * 3)
        return self._texture
