"""Dimension implementations and the discovery registry.

Every module in this package that defines a concrete
:class:`~omnivision.dimensions.base.Dimension` subclass is picked up
automatically — see :mod:`omnivision.dimensions.registry`.

To add a dimension, create one new file here::

    from omnivision.dimensions.base import (
        Dimension, DimensionCategory, DimensionMeta,
    )
    from omnivision.utils.types import Frame


    class MyDimension(Dimension):
        meta = DimensionMeta(
            slug="my_dimension",
            name="My Dimension",
            description="What it looks like",
            category=DimensionCategory.DIGITAL,
        )

        def render(self, frame: Frame, elapsed: float) -> Frame:
            return frame  # your transformation here

No other file needs editing.
"""

from __future__ import annotations

from omnivision.dimensions.base import (
    Dimension,
    DimensionCategory,
    DimensionMeta,
    DimensionStats,
)
from omnivision.dimensions.registry import (
    DimensionEntry,
    DimensionRegistry,
    get_registry,
)

__all__ = [
    "Dimension",
    "DimensionCategory",
    "DimensionEntry",
    "DimensionMeta",
    "DimensionRegistry",
    "DimensionStats",
    "get_registry",
]
