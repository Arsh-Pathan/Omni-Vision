"""Original Reality - the unmodified camera feed."""

from __future__ import annotations

from typing import Any, Mapping

from omnivision.dimensions.base import Dimension, DimensionCategory, DimensionMeta
from omnivision.effects import bloom_highlights
from omnivision.utils.image import adjust_saturation, sharpen, vignette
from omnivision.utils.types import Frame


class OriginalReality(Dimension):
    """The baseline view, with only a whisper of grading.

    A completely raw feed looks flat next to the stylised dimensions, so this
    applies a very light polish — barely-there sharpening and vignette. It reads
    as "your actual reflection", just a well-shot one, which makes the jump into
    the other dimensions land harder.
    """

    meta = DimensionMeta(
        slug="original",
        name="Original Reality",
        description="The world as the camera sees it, lightly graded",
        category=DimensionCategory.REALITY,
        tags=("baseline", "clean"),
    )

    def __init__(self, **kwargs: Any) -> None:
        self._saturation = 1.05
        self._sharpness = 0.18
        self._vignette = 0.14
        self._bloom = 0.0
        super().__init__(**kwargs)

    def configure(self, options: Mapping[str, Any]) -> None:
        """Accept ``saturation``, ``sharpness``, ``vignette`` and ``bloom``."""
        self._saturation = float(options.get("saturation", self._saturation))
        self._sharpness = float(options.get("sharpness", self._sharpness))
        self._vignette = float(options.get("vignette", self._vignette))
        self._bloom = float(options.get("bloom", self._bloom))

    def render(self, frame: Frame, elapsed: float) -> Frame:
        result = frame
        if abs(self._saturation - 1.0) > 1e-3:
            result = adjust_saturation(result, self._saturation)
        if self._sharpness > 0:
            result = sharpen(result, self._sharpness)
        if self._bloom > 0:
            result = bloom_highlights(result, strength=self._bloom)
        if self._vignette > 0:
            result = vignette(result, self._vignette)
        return result
