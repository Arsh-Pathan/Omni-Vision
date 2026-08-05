"""Thermal Vision - infrared heat imaging."""

from __future__ import annotations

from typing import Any, Mapping

import cv2
import numpy as np

from omnivision.dimensions.base import Dimension, DimensionCategory, DimensionMeta
from omnivision.utils.drawing import draw_text
from omnivision.utils.image import ensure_bgr, to_gray
from omnivision.utils.types import Frame


class ThermalVisionDimension(Dimension):
    """A convincing FLIR-style thermal camera.

    Naively colour-mapping luminance gives a poor thermal image, because a
    visible-light camera measures reflected light rather than emitted heat. Two
    corrections make the illusion hold:

    * **Warm-channel weighting.** Skin emits strongly in the near-infrared and
      reads warm, so the red channel is weighted far more heavily than in a
      standard luma conversion. Faces and hands correctly appear hottest.
    * **Local contrast normalisation.** Real thermal sensors auto-range to the
      scene's temperature spread, which CLAHE reproduces well.
    """

    meta = DimensionMeta(
        slug="thermal_vision",
        name="Thermal Vision",
        description="Infrared heat map with sensor overlay",
        category=DimensionCategory.VISION,
        tags=("infrared", "false-colour", "hud"),
    )

    #: Selectable palettes; ``ironbow`` is the classic thermal look.
    _PALETTES: dict[str, int] = {
        "ironbow": cv2.COLORMAP_INFERNO,
        "rainbow": cv2.COLORMAP_JET,
        "whitehot": cv2.COLORMAP_BONE,
        "turbo": cv2.COLORMAP_TURBO,
        "plasma": cv2.COLORMAP_PLASMA,
    }

    def __init__(self, **kwargs: Any) -> None:
        self._palette = "ironbow"
        self._show_overlay = True
        self._normalise = True
        self._blur = 3
        super().__init__(**kwargs)

    def configure(self, options: Mapping[str, Any]) -> None:
        """Accept ``palette``, ``overlay``, ``normalise`` and ``blur``."""
        palette = str(options.get("palette", self._palette)).lower()
        if palette not in self._PALETTES:
            raise ValueError(
                f"unknown thermal palette '{palette}'; "
                f"choose from {sorted(self._PALETTES)}"
            )
        self._palette = palette
        self._show_overlay = bool(options.get("overlay", self._show_overlay))
        self._normalise = bool(options.get("normalise", self._normalise))
        self._blur = max(0, int(options.get("blur", self._blur)))

    def render(self, frame: Frame, elapsed: float) -> Frame:
        heat = self._estimate_heat(frame)

        if self._normalise:
            # CLAHE mimics a thermal sensor's automatic gain control.
            clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
            heat = clahe.apply(heat)

        if self._blur > 0:
            # Thermal sensors have lower spatial resolution than visible ones.
            kernel = self._blur * 2 + 1
            heat = cv2.GaussianBlur(heat, (kernel, kernel), 0)

        thermal = cv2.applyColorMap(heat, self._PALETTES[self._palette])

        if self._show_overlay:
            thermal = self._draw_overlay(thermal, heat, elapsed)
        return thermal

    @staticmethod
    def _estimate_heat(frame: Frame) -> np.ndarray:
        """Estimate relative temperature from a visible-light frame.

        Weighting red heavily approximates near-infrared emission, so warm
        subjects (skin) dominate over merely bright ones (a white wall).
        """
        bgr = ensure_bgr(frame).astype(np.float32)
        blue, green, red = cv2.split(bgr)
        # Red-dominant weighting; blue actively suppressed as "cold".
        heat = red * 0.62 + green * 0.30 + blue * 0.08
        return np.clip(heat, 0, 255).astype(np.uint8)

    def _draw_overlay(self, frame: Frame, heat: np.ndarray, elapsed: float) -> Frame:
        """Draw a minimal sensor HUD: crosshair, hotspot marker and readouts."""
        height, width = frame.shape[:2]
        out = frame

        # Locate and mark the hottest point, as thermal cameras do.
        _, max_value, _, max_location = cv2.minMaxLoc(heat)
        cv2.circle(out, max_location, 12, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.line(
            out,
            (max_location[0] - 16, max_location[1]),
            (max_location[0] + 16, max_location[1]),
            (255, 255, 255), 1, cv2.LINE_AA,
        )
        cv2.line(
            out,
            (max_location[0], max_location[1] - 16),
            (max_location[0], max_location[1] + 16),
            (255, 255, 255), 1, cv2.LINE_AA,
        )

        # Map the 0-255 reading onto a plausible Celsius range.
        temperature = 18.0 + (max_value / 255.0) * 22.0
        scale = max(0.4, width / 1600)
        draw_text(
            out,
            f"MAX {temperature:4.1f}C",
            (max_location[0] + 18, max_location[1] - 6),
            scale=scale,
            color=(255, 255, 255),
            thickness=1,
        )

        # Corner readouts, deliberately sparse so they read as instrumentation.
        draw_text(out, f"FLIR-SIM  {self._palette.upper()}", (16, 26),
                  scale=scale, color=(220, 220, 220))
        draw_text(out, f"E=0.95  T+{elapsed:05.1f}s", (16, height - 16),
                  scale=scale, color=(220, 220, 220))
        return out
