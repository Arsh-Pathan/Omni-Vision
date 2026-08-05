"""Particle Swarm - body rendered out of thousands of glowing energy particles."""

from __future__ import annotations

import math
import random
from typing import Any, Mapping

import cv2
import numpy as np

from omnivision.dimensions.base import Dimension, DimensionCategory, DimensionMeta
from omnivision.utils.image import ensure_bgr
from omnivision.utils.types import Frame


class ParticleSwarmDimension(Dimension):
    """Particle Swarm Dimension."""

    meta = DimensionMeta(
        slug="particle_swarm",
        name="Particle Swarm",
        description="Body and posture rendered out of glowing, floating energy particles",
        category=DimensionCategory.DIGITAL,
        work_scale=0.75,
        tags=("particle", "swarm", "stardust", "glowing", "digital"),
    )

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)

    def render(self, frame: Frame, elapsed: float) -> Frame:
        bgr = ensure_bgr(frame)
        height, width = bgr.shape[:2]

        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        output = np.zeros_like(bgr)

        step = 8
        for y in range(0, height, step):
            for x in range(0, width, step):
                val = gray[y, x]
                if val > 35:
                    # Floating offset for dynamic particle motion
                    ox = int(math.sin(elapsed * 4.0 + y * 0.05) * 3.0)
                    oy = int(math.cos(elapsed * 4.0 + x * 0.05) * 3.0)

                    px = max(0, min(width - 1, x + ox))
                    py = max(0, min(height - 1, y + oy))

                    b, g, r = bgr[y, x]
                    radius = max(1, int((val / 255.0) * 4))
                    cv2.circle(output, (px, py), radius, (int(b), int(g), int(r)), -1, cv2.LINE_AA)

        # Glow overlay
        bloom = cv2.GaussianBlur(output, (11, 11), 0)
        return cv2.addWeighted(output, 0.8, bloom, 0.5, 0)
