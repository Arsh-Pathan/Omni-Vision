"""Cartoon - flat cel shading with inked outlines."""

from __future__ import annotations

from typing import Any, Mapping

from omnivision.dimensions.base import Dimension, DimensionCategory, DimensionMeta
from omnivision.effects import cartoonify
from omnivision.utils.image import adjust_saturation
from omnivision.utils.types import Frame


class CartoonDimension(Dimension):
    """Saturday-morning cartoon look: flat colour, heavy black outlines.

    Saturation is pushed hard before flattening — animation cels used far more
    vivid colour than life, and boosting first means the posterisation lands on
    those punchier values.
    """

    meta = DimensionMeta(
        slug="cartoon",
        name="Cartoon",
        description="Flat cel-shaded colour with bold ink outlines",
        category=DimensionCategory.ILLUSTRATION,
        # Bilateral passes dominate; flat colour hides the reduced resolution.
        work_scale=0.45,
        tags=("animation", "flat-colour"),
    )

    def __init__(self, **kwargs: Any) -> None:
        self._color_levels = 8
        self._edge_thickness = 2
        self._saturation = 1.35
        self._smoothing = 2
        super().__init__(**kwargs)

    def configure(self, options: Mapping[str, Any]) -> None:
        """Accept ``color_levels``, ``edge_thickness``, ``saturation``, ``smoothing``."""
        self._color_levels = max(2, int(options.get("color_levels", self._color_levels)))
        self._edge_thickness = max(1, int(options.get("edge_thickness", self._edge_thickness)))
        self._saturation = float(options.get("saturation", self._saturation))
        self._smoothing = max(1, int(options.get("smoothing", self._smoothing)))

    def render(self, frame: Frame, elapsed: float) -> Frame:
        vivid = adjust_saturation(frame, self._saturation)
        return cartoonify(
            vivid,
            smoothing_passes=self._smoothing,
            color_levels=self._color_levels,
            edge_thickness=self._edge_thickness,
        )
