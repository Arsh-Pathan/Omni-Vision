"""Ice - frozen, crystalline, frost-rimed."""

from __future__ import annotations

from typing import Any, Mapping

import cv2
import numpy as np

from omnivision.dimensions.base import Dimension, DimensionCategory, DimensionMeta
from omnivision.effects import bloom_highlights, channel_curves, specular_highlight
from omnivision.utils.image import adjust_saturation, ensure_bgr, to_gray, to_uint8
from omnivision.utils.types import Frame


class IceDimension(Dimension):
    """Everything encased in blue-white ice.

    Ice differs from :mod:`~omnivision.dimensions.glass` in ways that matter
    visually: it is *cloudy* rather than clear (trapped air), it is distinctly
    cyan-blue (long path length absorbing red), and it carries angular internal
    fracture planes rather than smooth curves.
    """

    meta = DimensionMeta(
        slug="ice",
        name="Ice Dimension",
        description="Frozen cyan-blue ice with internal fractures and frost",
        category=DimensionCategory.MATERIAL,
        work_scale=0.55,
        tags=("material", "cold", "crystalline"),
    )

    def __init__(self, **kwargs: Any) -> None:
        self._frost = 0.4
        self._fracture = 0.55
        self._sheen = 0.7
        self._cloudiness = 0.3
        self._frost_texture: np.ndarray | None = None
        super().__init__(**kwargs)

    def configure(self, options: Mapping[str, Any]) -> None:
        """Accept ``frost``, ``fracture``, ``sheen`` and ``cloudiness``."""
        self._frost = float(options.get("frost", self._frost))
        self._fracture = float(options.get("fracture", self._fracture))
        self._sheen = float(options.get("sheen", self._sheen))
        self._cloudiness = float(options.get("cloudiness", self._cloudiness))
        self._frost_texture = None

    def on_exit(self) -> None:
        self._frost_texture = None

    def render(self, frame: Frame, elapsed: float) -> Frame:
        bgr = ensure_bgr(frame)

        # Ice absorbs red over distance, leaving cyan-blue.
        chilled = channel_curves(
            bgr,
            blue=(1.18, 0.10),
            green=(1.06, 0.07),
            red=(0.72, 0.02),
        )
        chilled = adjust_saturation(chilled, 0.75)

        # Cloudiness: trapped air bubbles scatter light internally.
        if self._cloudiness > 0:
            milky = cv2.GaussianBlur(chilled, (0, 0), 5.0)
            chilled = cv2.addWeighted(
                chilled, 1.0 - self._cloudiness, milky, self._cloudiness, 12
            )

        if self._fracture > 0:
            chilled = self._add_fractures(bgr, chilled)

        if self._frost > 0:
            chilled = self._add_frost(chilled)

        if self._sheen > 0:
            highlight = specular_highlight(bgr, strength=self._sheen, shininess=42.0)
            chilled = to_uint8(
                chilled.astype(np.float32) + highlight[:, :, np.newaxis] * 245.0
            )

        return bloom_highlights(chilled, threshold=185, strength=0.45, radius=27)

    def _add_fractures(self, source: Frame, target: Frame) -> Frame:
        """Draw bright angular cracks along image edges.

        Straight-line Hough segments are used rather than the curved Canny
        contours, because ice fractures along flat crystal planes.
        """
        gray = to_gray(source)
        edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 55, 150)

        lines = cv2.HoughLinesP(
            edges, 1, np.pi / 180, threshold=45, minLineLength=28, maxLineGap=9
        )
        if lines is None:
            return target

        # HoughLinesP returns (N, 1, 4) on OpenCV 4.x but (N, 4) on 5.x;
        # reshaping handles both.
        segments = np.asarray(lines).reshape(-1, 4)

        cracks = np.zeros(gray.shape, dtype=np.uint8)
        # Cap the count so a busy scene cannot cost unbounded time.
        for x1, y1, x2, y2 in segments[:110]:
            cv2.line(cracks, (int(x1), int(y1)), (int(x2), int(y2)), 255, 1, cv2.LINE_AA)

        glow = cv2.GaussianBlur(cracks.astype(np.float32) / 255.0, (5, 5), 0)
        lit = target.astype(np.float32)
        # Cracks catch light: brighten blue and green most.
        lit[:, :, 0] += glow * 235.0 * self._fracture
        lit[:, :, 1] += glow * 215.0 * self._fracture
        lit[:, :, 2] += glow * 165.0 * self._fracture
        return to_uint8(lit)

    def _add_frost(self, frame: Frame) -> Frame:
        """Overlay a cached crystalline frost rime, heaviest at the frame edges."""
        texture = self._frost_pattern(frame.shape[:2])
        return to_uint8(
            frame.astype(np.float32) * (1.0 - texture[:, :, np.newaxis])
            + 255.0 * texture[:, :, np.newaxis]
        )

    def _frost_pattern(self, shape: tuple[int, int]) -> np.ndarray:
        """Build a cached frost-coverage map in ``[0, 1]``."""
        if self._frost_texture is not None and self._frost_texture.shape == shape:
            return self._frost_texture

        height, width = shape
        rng = np.random.default_rng(13)

        # Sparse bright specks grown into feathery crystals by dilation.
        seeds = (rng.random((height, width)) > 0.9986).astype(np.float32)
        crystals = cv2.dilate(seeds, np.ones((3, 3), np.uint8), iterations=2)
        crystals = cv2.GaussianBlur(crystals, (7, 7), 0)

        # Frost accumulates at the cold edges of a pane, not the warm centre.
        ys, xs = np.mgrid[0:height, 0:width]
        cx, cy = (width - 1) / 2.0, (height - 1) / 2.0
        distance = np.sqrt(((xs - cx) / cx) ** 2 + ((ys - cy) / cy) ** 2)
        edge_bias = np.clip(distance - 0.35, 0.0, 1.0)

        coverage = np.clip(crystals * 3.0 * edge_bias * self._frost, 0.0, 0.85)
        self._frost_texture = coverage.astype(np.float32)
        return self._frost_texture
