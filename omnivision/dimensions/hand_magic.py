"""Hand Magic - interactive elemental magic rings and plasma trails guided by your hands."""

from __future__ import annotations

from typing import Any, Mapping

import cv2
import numpy as np

from omnivision.dimensions.base import Dimension, DimensionCategory, DimensionMeta
from omnivision.effects.hand_tracker import detect_hands, draw_hand_energy_rings
from omnivision.utils.image import ensure_bgr, shift_hue
from omnivision.utils.types import Frame


class HandMagicDimension(Dimension):
    """Interactive magical energy rings following hand gestures."""

    meta = DimensionMeta(
        slug="hand_magic",
        name="Hand Magic Portal",
        description="Interactive glowing plasma rings and magic seals tracking hand movements",
        category=DimensionCategory.SURREAL,
        work_scale=0.75,
        tags=("hand", "magic", "interactive", "gesture", "plasma"),
        custom_duration=10.0,
    )

    def __init__(self, **kwargs: Any) -> None:
        self._hue_speed = 20.0
        super().__init__(**kwargs)

    def configure(self, options: Mapping[str, Any]) -> None:
        self._hue_speed = float(options.get("hue_speed", self._hue_speed))

    def render(self, frame: Frame, elapsed: float) -> Frame:
        frame_bgr = ensure_bgr(frame)
        
        # Darken background to emphasize magic energy
        darkened = (frame_bgr * 0.45).astype(np.uint8)

        # Detect hands
        hands = detect_hands(frame_bgr)

        # Render interactive energy rings on detected hands
        if hands:
            darkened = draw_hand_energy_rings(
                darkened,
                hands,
                elapsed,
                color=(255, 60, 200),
                secondary_color=(255, 220, 50),
            )

        # Hue shift over time for dynamic color shifting
        output = shift_hue(darkened, (elapsed * self._hue_speed) % 360.0)
        return output
