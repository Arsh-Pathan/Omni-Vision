"""Synthwave - 80s retrowave grid, cyan and magenta duotone and glowing horizon."""

from __future__ import annotations

from typing import Any, Mapping

import cv2
import numpy as np

from omnivision.dimensions.base import Dimension, DimensionCategory, DimensionMeta
from omnivision.utils.image import ensure_bgr
from omnivision.utils.types import Frame


class SynthwaveDimension(Dimension):
    """80s Retrowave / Synthwave aesthetics."""

    meta = DimensionMeta(
        slug="synthwave",
        name="Synthwave 80s",
        description="Cyan & magenta retrowave with perspective grid overlay",
        category=DimensionCategory.DIGITAL,
        work_scale=0.75,
        tags=("synthwave", "retrowave", "80s", "neon"),
    )

    def __init__(self, **kwargs: Any) -> None:
        self._grid_speed = 1.5
        super().__init__(**kwargs)

    def configure(self, options: Mapping[str, Any]) -> None:
        self._grid_speed = float(options.get("grid_speed", self._grid_speed))

    def render(self, frame: Frame, elapsed: float) -> Frame:
        frame_bgr = ensure_bgr(frame)
        height, width = frame_bgr.shape[:2]

        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)

        # Create cyan/magenta synthwave duotone mapping
        # Cyan: (255, 230, 0), Magenta: (255, 0, 215)
        res = np.zeros_like(frame_bgr)
        norm_gray = gray / 255.0
        res[:, :, 0] = np.clip(norm_gray * 255, 0, 255).astype(np.uint8)          # B
        res[:, :, 1] = np.clip(norm_gray * 100, 0, 255).astype(np.uint8)          # G
        res[:, :, 2] = np.clip((1.0 - norm_gray) * 220 + norm_gray * 255, 0, 255).astype(np.uint8) # R

        # Draw animated perspective grid on the bottom half
        grid = np.zeros((height, width, 3), dtype=np.uint8)
        horizon = int(height * 0.55)
        offset = (elapsed * 30.0 * self._grid_speed) % 25

        for y in range(horizon, height, 15):
            curr_y = int(y + offset) % (height - horizon) + horizon
            cv2.line(grid, (0, curr_y), (width, curr_y), (255, 0, 200), 1, cv2.LINE_AA)

        for x in range(0, width, 40):
            cv2.line(grid, (x, height), (width // 2, horizon), (255, 200, 0), 1, cv2.LINE_AA)

        # Blend grid with glowing synthwave color
        output = cv2.addWeighted(res, 0.85, grid, 0.4, 0)
        return output
