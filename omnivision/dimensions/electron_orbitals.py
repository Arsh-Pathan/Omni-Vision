"""Electron Orbitals - body as glowing atomic nuclei and revolving electron orbitals."""

from __future__ import annotations

import math
from typing import Any, Mapping

import cv2
import numpy as np

from omnivision.dimensions.base import Dimension, DimensionCategory, DimensionMeta
from omnivision.utils.image import ensure_bgr
from omnivision.utils.types import Frame


class ElectronOrbitalsDimension(Dimension):
    """Electron Orbitals Dimension."""

    meta = DimensionMeta(
        slug="electron_orbitals",
        name="Electron Orbitals",
        description="Body glowing as atomic nuclei surrounded by revolving electron orbital shells",
        category=DimensionCategory.DIGITAL,
        work_scale=0.75,
        tags=("electrons", "orbitals", "atomic", "quantum", "energy"),
    )

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)

    def render(self, frame: Frame, elapsed: float) -> Frame:
        bgr = ensure_bgr(frame)
        height, width = bgr.shape[:2]

        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 40, 120)

        output = (bgr * 0.35).astype(np.uint8)

        # Sample edge contour points for atomic nuclei
        pts = np.argwhere(edges > 0)
        if len(pts) > 0:
            sample_count = min(35, len(pts))
            indices = np.random.choice(len(pts), sample_count, replace=False)

            for idx in indices:
                ey, ex = pts[idx]

                # Nucleus
                cv2.circle(output, (ex, ey), 4, (0, 255, 255), -1, cv2.LINE_AA)

                # Revolving electron orbital rings
                r_orbit = 22
                for i in range(2):
                    tilt = i * (math.pi / 3)
                    angle = elapsed * 6.0 + idx
                    ex_pos = int(ex + r_orbit * math.cos(angle + tilt))
                    ey_pos = int(ey + r_orbit * math.sin(angle + tilt) * 0.5)

                    # Orbital ellipse
                    cv2.ellipse(output, (ex, ey), (r_orbit, int(r_orbit * 0.5)), int(math.degrees(tilt)), 0, 360, (255, 200, 0), 1, cv2.LINE_AA)
                    # Electron dot
                    cv2.circle(output, (ex_pos, ey_pos), 3, (255, 255, 255), -1, cv2.LINE_AA)
                    cv2.circle(output, (ex_pos, ey_pos), 6, (255, 100, 0), 1, cv2.LINE_AA)

        # Glow bloom
        bloom = cv2.GaussianBlur(output, (15, 15), 0)
        return cv2.addWeighted(output, 0.8, bloom, 0.5, 0)
