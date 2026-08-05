"""X-Ray Bone Vision - medical radiograph X-ray style with inverted bone contrast."""

from __future__ import annotations

from typing import Any, Mapping

import cv2
import numpy as np

from omnivision.dimensions.base import Dimension, DimensionCategory, DimensionMeta
from omnivision.utils.image import ensure_bgr
from omnivision.utils.types import Frame


class XRayVisionDimension(Dimension):
    """X-Ray Bone Vision Dimension."""

    meta = DimensionMeta(
        slug="xray_vision",
        name="X-Ray Bone Vision",
        description="Medical radiograph X-ray style with inverted bone contrast and cyan glow",
        category=DimensionCategory.VISION,
        work_scale=0.75,
        tags=("xray", "radiograph", "bone", "medical", "vision"),
    )

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)

    def render(self, frame: Frame, elapsed: float) -> Frame:
        bgr = ensure_bgr(frame)
        height, width = bgr.shape[:2]

        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        inverted = cv2.bitwise_not(gray)

        # X-Ray blue tint
        xray = np.zeros_like(bgr)
        xray[:, :, 0] = cv2.add(inverted, 40)  # Blue
        xray[:, :, 1] = cv2.add(inverted, 20)  # Cyan
        xray[:, :, 2] = (inverted * 0.3).astype(np.uint8)

        bloom = cv2.GaussianBlur(xray, (11, 11), 0)
        return cv2.addWeighted(xray, 0.85, bloom, 0.35, 0)
