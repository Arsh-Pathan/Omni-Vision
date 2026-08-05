"""Comic Book - halftone dots, bold ink and primary colours."""

from __future__ import annotations

from typing import Any, Mapping

import cv2
import numpy as np

from omnivision.dimensions.base import Dimension, DimensionCategory, DimensionMeta
from omnivision.effects import halftone, posterize_smooth
from omnivision.utils.image import adjust_saturation, ensure_bgr, to_gray, to_uint8
from omnivision.utils.types import Frame


class ComicBookDimension(Dimension):
    """Silver-age comic print: flat inks over a visible halftone screen.

    The halftone dots are the essential ingredient — they are the artefact of
    four-colour offset printing and instantly read as "comic" in a way that flat
    posterisation alone never does.
    """

    meta = DimensionMeta(
        slug="comic_book",
        name="Comic Book",
        description="Halftone-screened print with heavy black inks",
        category=DimensionCategory.ILLUSTRATION,
        work_scale=0.5,
        tags=("print", "pop-art"),
    )

    def __init__(self, **kwargs: Any) -> None:
        self._dot_size = 4
        self._color_levels = 5
        self._ink_strength = 0.9
        self._saturation = 1.5
        super().__init__(**kwargs)

    def configure(self, options: Mapping[str, Any]) -> None:
        """Accept ``dot_size``, ``color_levels``, ``ink_strength``, ``saturation``."""
        self._dot_size = max(2, int(options.get("dot_size", self._dot_size)))
        self._color_levels = max(2, int(options.get("color_levels", self._color_levels)))
        self._ink_strength = float(options.get("ink_strength", self._ink_strength))
        self._saturation = float(options.get("saturation", self._saturation))

    def render(self, frame: Frame, elapsed: float) -> Frame:
        bgr = ensure_bgr(frame)

        # Flat, saturated inks: comic printing had a very limited palette.
        flats = posterize_smooth(adjust_saturation(bgr, self._saturation),
                                 levels=self._color_levels, blur=7)

        # Multiply the halftone screen over the flats so dots darken the colour
        # instead of replacing it, matching how ink layers on paper.
        screen = halftone(bgr, dot_size=self._dot_size, angle=15.0)
        combined = cv2.multiply(
            flats.astype(np.float32) / 255.0,
            # Lift the screen's floor so shadows keep some colour.
            0.35 + 0.65 * (screen.astype(np.float32) / 255.0),
        )
        result = to_uint8(combined * 255.0)

        return self._ink_outlines(bgr, result)

    def _ink_outlines(self, source: Frame, target: Frame) -> Frame:
        """Overlay heavy black contour lines."""
        if self._ink_strength <= 0:
            return target
        gray = to_gray(source)
        outlines = cv2.adaptiveThreshold(
            cv2.medianBlur(gray, 5), 255,
            cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 11, 7,
        )
        outlines = cv2.erode(outlines, np.ones((2, 2), np.uint8))
        mask = (1.0 - (outlines == 0).astype(np.float32) * self._ink_strength)
        return to_uint8(target.astype(np.float32) * mask[:, :, np.newaxis])
