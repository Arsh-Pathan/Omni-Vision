"""Low Poly - the world rebuilt from flat-shaded triangles."""

from __future__ import annotations

from typing import Any, Mapping

from omnivision.dimensions.base import Dimension, DimensionCategory, DimensionMeta
from omnivision.effects import low_poly
from omnivision.utils.image import adjust_saturation, sharpen
from omnivision.utils.types import Frame


class LowPolyDimension(Dimension):
    """Faceted geometric abstraction via Delaunay triangulation.

    Triangle vertices come from corner detection, so polygons cluster on detail
    and stretch across flat areas — the same principle as real low-poly modelling,
    where budget goes where the silhouette needs it.
    """

    meta = DimensionMeta(
        slug="low_poly",
        name="Low Poly",
        description="Flat-shaded triangular facets from image features",
        category=DimensionCategory.GEOMETRIC,
        # Feature detection and triangulation both scale with pixel count, and
        # the output is flat-shaded anyway so detail is discarded regardless.
        work_scale=0.5,
        tags=("geometric", "abstract"),
    )

    def __init__(self, **kwargs: Any) -> None:
        self._max_points = 300
        self._min_distance = 18
        self._outline = False
        self._saturation = 1.15
        super().__init__(**kwargs)

    def configure(self, options: Mapping[str, Any]) -> None:
        """Accept ``max_points``, ``min_distance``, ``outline``, ``saturation``."""
        self._max_points = max(16, int(options.get("max_points", self._max_points)))
        self._min_distance = max(4, int(options.get("min_distance", self._min_distance)))
        self._outline = bool(options.get("outline", self._outline))
        self._saturation = float(options.get("saturation", self._saturation))

    def render(self, frame: Frame, elapsed: float) -> Frame:
        # Sharpening first strengthens the corners the detector keys on, which
        # produces a better-distributed triangulation.
        prepared = sharpen(frame, 0.4)
        faceted = low_poly(
            prepared,
            max_points=self._max_points,
            min_distance=self._min_distance,
            outline=(20, 20, 20) if self._outline else None,
        )
        return adjust_saturation(faceted, self._saturation)
