"""Glass - refractive, transparent, edge-lit."""

from __future__ import annotations

from typing import Any, Mapping

import cv2
import numpy as np

from omnivision.dimensions.base import Dimension, DimensionCategory, DimensionMeta
from omnivision.effects import bloom_highlights, specular_highlight
from omnivision.utils.image import (
    adjust_saturation,
    ensure_bgr,
    shift_channels,
    to_gray,
    to_uint8,
)
from omnivision.utils.types import Frame


class GlassDimension(Dimension):
    """The scene rendered as sculpted glass.

    Glass is defined by what it does to light passing *through* it, so surface
    shading alone is not enough. Three optical behaviours are modelled:

    * **Refraction.** Pixels are displaced along the surface gradient, bending
      the image as a lens would.
    * **Dispersion.** Refractive index varies by wavelength, so the colour
      channels are displaced by slightly different amounts.
    * **Fresnel edge brightening.** Glass reflects far more light at grazing
      angles, which is why real glass edges glow.
    """

    meta = DimensionMeta(
        slug="glass",
        name="Glass Dimension",
        description="Refractive glass with dispersion and Fresnel edges",
        category=DimensionCategory.MATERIAL,
        # Refraction remap plus two Sobel passes; refraction blurs detail anyway.
        work_scale=0.5,
        tags=("material", "refraction", "transparent"),
    )

    def __init__(self, **kwargs: Any) -> None:
        self._refraction = 14.0
        self._dispersion = 3
        self._fresnel = 0.75
        self._sheen = 0.85
        super().__init__(**kwargs)

    def configure(self, options: Mapping[str, Any]) -> None:
        """Accept ``refraction``, ``dispersion``, ``fresnel`` and ``sheen``."""
        self._refraction = float(options.get("refraction", self._refraction))
        self._dispersion = max(0, int(options.get("dispersion", self._dispersion)))
        self._fresnel = float(options.get("fresnel", self._fresnel))
        self._sheen = float(options.get("sheen", self._sheen))

    def render(self, frame: Frame, elapsed: float) -> Frame:
        bgr = ensure_bgr(frame)
        height, width = bgr.shape[:2]

        refracted = self._refract(bgr)

        if self._dispersion > 0:
            # Different wavelengths bend by different amounts.
            refracted = shift_channels(
                refracted,
                [(-self._dispersion, 0), (0, 0), (self._dispersion, 0)],
            )

        # Cool, pale tint: glass is never perfectly colourless.
        tinted = adjust_saturation(refracted, 0.65)
        tinted = cv2.convertScaleAbs(tinted, alpha=1.05, beta=14)

        if self._fresnel > 0:
            tinted = self._add_fresnel(bgr, tinted)

        if self._sheen > 0:
            highlight = specular_highlight(bgr, strength=self._sheen, shininess=48.0)
            tinted = to_uint8(
                tinted.astype(np.float32) + highlight[:, :, np.newaxis] * 255.0
            )

        return bloom_highlights(tinted, threshold=190, strength=0.5, radius=25)

    def _refract(self, frame: Frame) -> Frame:
        """Displace pixels along the luminance gradient, as a lens would."""
        if self._refraction <= 0:
            return frame
        height, width = frame.shape[:2]

        # Treat brightness as a height field; its gradient gives surface slope.
        gray = cv2.GaussianBlur(to_gray(frame), (9, 9), 0).astype(np.float32) / 255.0
        dx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=5)
        dy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=5)

        grid_x, grid_y = np.meshgrid(
            np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32)
        )
        map_x = (grid_x + dx * self._refraction).astype(np.float32)
        map_y = (grid_y + dy * self._refraction).astype(np.float32)
        return cv2.remap(
            frame, map_x, map_y,
            interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101,
        )

    def _add_fresnel(self, source: Frame, target: Frame) -> Frame:
        """Brighten steep-gradient regions, where glass reflects most strongly."""
        gray = to_gray(source)
        # Gradient magnitude stands in for the viewing angle: steep gradients are
        # the grazing-angle regions where Fresnel reflectance approaches 1.
        dx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        dy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        magnitude = np.sqrt(dx * dx + dy * dy)
        magnitude = cv2.normalize(magnitude, None, 0.0, 1.0, cv2.NORM_MINMAX)
        rim = cv2.GaussianBlur(magnitude, (5, 5), 0) * self._fresnel
        return to_uint8(target.astype(np.float32) + rim[:, :, np.newaxis] * 210.0)
