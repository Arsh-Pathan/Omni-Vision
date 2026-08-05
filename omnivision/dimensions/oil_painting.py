"""Oil Painting - thick, visible brush strokes on canvas."""

from __future__ import annotations

from typing import Any, Mapping

import cv2
import numpy as np

from omnivision.dimensions.base import Dimension, DimensionCategory, DimensionMeta
from omnivision.effects import oil_painting
from omnivision.utils.image import ensure_bgr, to_uint8, vignette
from omnivision.utils.types import Frame


class OilPaintingDimension(Dimension):
    """Chunky brushwork with a woven canvas texture.

    ``cv2.xphoto.oilPainting`` supplies the strokes. On its own the result looks
    like a digital filter, so a subtle canvas weave and a slight warm grade are
    layered on top — that texture is what makes it read as a physical painting.

    A neural style-transfer model (Van Gogh / Starry Night) is used instead when
    its weights are present, since it produces genuinely more painterly
    structure. The classical path remains the default so nothing needs
    downloading.
    """

    meta = DimensionMeta(
        slug="oil_painting",
        name="Oil Painting",
        description="Impasto brush strokes over woven canvas",
        category=DimensionCategory.PAINTERLY,
        # oilPainting is O(size^2) per pixel; half scale keeps it real-time and
        # actually widens the apparent brush strokes, which suits the look.
        work_scale=0.55,
        requires_models=("style_starry_night",),
        tags=("painting", "classical-art"),
    )

    def __init__(self, **kwargs: Any) -> None:
        self._brush_size = 7
        self._dynamic_ratio = 1
        self._canvas_strength = 0.16
        self._use_model = True
        self._canvas: np.ndarray | None = None
        super().__init__(**kwargs)

    def configure(self, options: Mapping[str, Any]) -> None:
        """Accept ``brush_size``, ``dynamic_ratio``, ``canvas`` and ``use_model``."""
        self._brush_size = max(3, int(options.get("brush_size", self._brush_size)))
        self._dynamic_ratio = max(1, int(options.get("dynamic_ratio", self._dynamic_ratio)))
        self._canvas_strength = float(options.get("canvas", self._canvas_strength))
        self._use_model = bool(options.get("use_model", self._use_model))

    def on_exit(self) -> None:
        # The canvas is tied to a frame size; drop it so a resolution change
        # cannot reuse a stale one.
        self._canvas = None

    def render(self, frame: Frame, elapsed: float) -> Frame:
        if self._use_model:
            model = self.model("style_starry_night")
            if model is not None:
                return self._add_canvas(model.infer(frame))

        painted = oil_painting(frame, self._brush_size, self._dynamic_ratio)
        # Slight warm shift: oil pigments and varnish age toward amber.
        painted = cv2.convertScaleAbs(painted, alpha=1.04, beta=4)
        return vignette(self._add_canvas(painted), 0.18)

    def _add_canvas(self, frame: Frame) -> Frame:
        """Multiply in a woven canvas texture."""
        if self._canvas_strength <= 0:
            return frame
        bgr = ensure_bgr(frame)
        weave = self._canvas_texture(bgr.shape[:2])
        return to_uint8(bgr.astype(np.float32) * weave[:, :, np.newaxis])

    def _canvas_texture(self, shape: tuple[int, int]) -> np.ndarray:
        """Build (and cache) a multiplicative canvas-weave map in ``[0, 1]``."""
        if self._canvas is not None and self._canvas.shape == shape:
            return self._canvas

        height, width = shape
        ys, xs = np.mgrid[0:height, 0:width]
        # Two perpendicular sine ripples approximate warp and weft threads.
        weave = (
            np.sin(xs * 0.9) * np.sin(ys * 0.9) * 0.5
            + np.sin(xs * 0.31 + 1.1) * 0.25
            + np.sin(ys * 0.29) * 0.25
        )
        texture = 1.0 - self._canvas_strength * (0.5 - weave * 0.5)
        self._canvas = texture.astype(np.float32)
        return self._canvas
