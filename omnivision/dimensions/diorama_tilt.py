"""Miniature Tilt Shift - toy world effect with selective vertical blur and vivid saturation."""

from __future__ import annotations

from typing import Any, Mapping

import cv2
import numpy as np

from omnivision.dimensions.base import Dimension, DimensionCategory, DimensionMeta
from omnivision.utils.image import ensure_bgr
from omnivision.utils.types import Frame


class DioramaTiltDimension(Dimension):
    """Miniature Tilt Shift Dimension."""

    meta = DimensionMeta(
        slug="diorama_tilt",
        name="Miniature Tilt Shift",
        description="Toy world diorama effect with selective depth-of-field blur and vivid colors",
        category=DimensionCategory.PAINTERLY,
        work_scale=0.75,
        tags=("tiltshift", "miniature", "diorama", "toy", "blur"),
    )

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)

    def render(self, frame: Frame, elapsed: float) -> Frame:
        bgr = ensure_bgr(frame)
        height, width = bgr.shape[:2]

        # Boost saturation for toy look
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        hsv[:, :, 1] = cv2.add(hsv[:, :, 1], 60)
        vivid = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

        # Heavily blurred copy
        blurred = cv2.GaussianBlur(vivid, (25, 25), 0)

        # Gradient mask for sharp central focus strip
        mask = np.zeros((height, width), dtype=np.float32)
        focus_cy = height // 2
        focus_h = int(height * 0.25)

        for y in range(height):
            dist = abs(y - focus_cy)
            if dist < focus_h:
                mask[y, :] = 1.0
            else:
                mask[y, :] = max(0.0, 1.0 - (dist - focus_h) / (height * 0.3))

        mask_3d = mask[:, :, np.newaxis]
        output = (vivid * mask_3d + blurred * (1.0 - mask_3d)).astype(np.uint8)
        return output
