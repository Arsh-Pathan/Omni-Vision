"""Alien Vision - a non-human visual system."""

from __future__ import annotations

from typing import Any, Mapping

import cv2
import numpy as np

from omnivision.dimensions.base import Dimension, DimensionCategory, DimensionMeta
from omnivision.effects import bloom_highlights, duotone_gradient
from omnivision.utils.image import ensure_bgr, sharpen, to_gray, to_uint8
from omnivision.utils.types import Frame


class AlienVisionDimension(Dimension):
    """Vision through eyes that evolved elsewhere.

    Rather than just recolouring, this changes *what is visible*, which is what
    makes it feel genuinely alien:

    * **Inverted luminance response** - dark regions read as bright, as if the
      species evolved in darkness.
    * **Edge hypersensitivity** - motion and boundary detection dominate over
      surface detail, like many predator visual systems.
    * **An impossible palette** - violet through acid-green, with no
      human-familiar skin tones.
    """

    meta = DimensionMeta(
        slug="alien_vision",
        name="Alien Vision",
        description="Non-human visual system with inverted luminance",
        category=DimensionCategory.VISION,
        work_scale=0.6,
        tags=("sci-fi", "false-colour", "animated"),
    )

    def __init__(self, **kwargs: Any) -> None:
        self._edge_sensitivity = 0.7
        self._pulse_speed = 1.6
        self._invert = True
        super().__init__(**kwargs)

    def configure(self, options: Mapping[str, Any]) -> None:
        """Accept ``edge_sensitivity``, ``pulse_speed`` and ``invert``."""
        self._edge_sensitivity = float(
            options.get("edge_sensitivity", self._edge_sensitivity)
        )
        self._pulse_speed = float(options.get("pulse_speed", self._pulse_speed))
        self._invert = bool(options.get("invert", self._invert))

    def render(self, frame: Frame, elapsed: float) -> Frame:
        bgr = ensure_bgr(frame)
        luma = to_gray(sharpen(bgr, 0.6))

        if self._invert:
            luma = cv2.bitwise_not(luma)

        # An alien palette: no warm tones at all, so nothing looks like flesh.
        mapped = duotone_gradient(
            cv2.cvtColor(luma, cv2.COLOR_GRAY2BGR),
            [
                (0.0, (40, 0, 30)),      # near-black violet
                (0.35, (140, 0, 90)),    # deep purple
                (0.6, (200, 40, 160)),   # magenta
                (0.82, (120, 255, 90)),  # acid green
                (1.0, (240, 255, 220)),  # bleached white-green
            ],
        )

        if self._edge_sensitivity > 0:
            mapped = self._overlay_edges(bgr, mapped, elapsed)

        return bloom_highlights(mapped, threshold=140, strength=0.5, radius=27)

    def _overlay_edges(self, source: Frame, target: Frame, elapsed: float) -> Frame:
        """Add pulsing edge highlights, suggesting boundary-driven perception."""
        gray = to_gray(source)
        # Two scales: fine detail plus broad structure, like layered receptors.
        fine = cv2.Canny(cv2.GaussianBlur(gray, (3, 3), 0), 60, 150)
        broad = cv2.Canny(cv2.GaussianBlur(gray, (9, 9), 0), 25, 70)
        combined = cv2.max(fine, broad).astype(np.float32) / 255.0
        combined = cv2.GaussianBlur(combined, (5, 5), 0)

        # Pulse suggests an active, scanning sensory organ.
        pulse = 0.6 + 0.4 * float(np.sin(elapsed * self._pulse_speed))
        glow = np.zeros_like(target, dtype=np.float32)
        glow[:, :, 1] = combined * 255.0  # green channel
        glow[:, :, 2] = combined * 120.0
        return to_uint8(
            target.astype(np.float32) + glow * self._edge_sensitivity * pulse
        )
