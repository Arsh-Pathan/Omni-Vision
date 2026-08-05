"""Mosaic - Byzantine tesserae set in grout."""

from __future__ import annotations

from typing import Any, Mapping

import cv2
import numpy as np

from omnivision.dimensions.base import Dimension, DimensionCategory, DimensionMeta
from omnivision.effects import mosaic_tiles
from omnivision.utils.image import adjust_saturation, ensure_bgr, to_uint8
from omnivision.utils.types import Frame


class MosaicDimension(Dimension):
    """Hand-set stone tiles.

    Flat averaged squares alone look like censorship pixelation. What makes this
    read as mosaic is that each tile gets its own subtle shading and a slight
    random brightness — real tesserae are individually cut, sit at slightly
    different angles, and catch the light unevenly.
    """

    meta = DimensionMeta(
        slug="mosaic",
        name="Mosaic Dimension",
        description="Byzantine stone tesserae set in dark grout",
        category=DimensionCategory.GEOMETRIC,
        tags=("tiles", "craft"),
    )

    def __init__(self, **kwargs: Any) -> None:
        self._tile_size = 18
        self._grout = 1
        self._variation = 0.14
        self._saturation = 1.2
        self._shading: np.ndarray | None = None
        super().__init__(**kwargs)

    def configure(self, options: Mapping[str, Any]) -> None:
        """Accept ``tile_size``, ``grout``, ``variation`` and ``saturation``."""
        self._tile_size = max(4, int(options.get("tile_size", self._tile_size)))
        self._grout = max(0, int(options.get("grout", self._grout)))
        self._variation = float(options.get("variation", self._variation))
        self._saturation = float(options.get("saturation", self._saturation))
        self._shading = None

    def on_exit(self) -> None:
        self._shading = None

    def render(self, frame: Frame, elapsed: float) -> Frame:
        vivid = adjust_saturation(frame, self._saturation)
        tiled = mosaic_tiles(
            vivid,
            tile=self._tile_size,
            grout=self._grout,
            grout_color=(28, 26, 24),
        )

        if self._variation > 0:
            tiled = cv2.multiply(
                tiled, self._tile_shading(tiled.shape[:2]), dtype=cv2.CV_8U
            )
        return tiled

    def _tile_shading(self, shape: tuple[int, int]) -> np.ndarray:
        """Build a cached per-tile brightness map with a bevel on each tile.

        Cached because it depends only on geometry, not on the frame, so it is
        built once per resolution rather than every frame.
        """
        if self._shading is not None and self._shading.shape[:2] == shape:
            return self._shading

        height, width = shape
        tile = self._tile_size

        # One random multiplier per tile, upscaled with nearest-neighbour so each
        # tile keeps a single flat value.
        rng = np.random.default_rng(11)
        cells = rng.normal(
            1.0, self._variation, (height // tile + 1, width // tile + 1)
        ).astype(np.float32)
        per_tile = cv2.resize(
            cells, (width, height), interpolation=cv2.INTER_NEAREST
        )

        # Bevel: brighter toward the top-left of each tile, darker bottom-right,
        # as if lit from the upper left.
        ys, xs = np.mgrid[0:height, 0:width]
        local_x = (xs % tile) / max(1, tile - 1)
        local_y = (ys % tile) / max(1, tile - 1)
        bevel = 1.0 + 0.16 * (1.0 - local_x - local_y)

        combined = np.clip(per_tile * bevel, 0.55, 1.45).astype(np.float32)
        self._shading = cv2.merge([combined] * 3)
        return self._shading
