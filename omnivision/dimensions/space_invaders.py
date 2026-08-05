"""Space Invaders Arcade - interactive 8-bit alien invaders game."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Any, Mapping

import cv2
import numpy as np

from omnivision.dimensions.base import Dimension, DimensionCategory, DimensionMeta
from omnivision.effects.hand_tracker import detect_hands
from omnivision.utils.drawing import FONT_BOLD, draw_text
from omnivision.utils.image import ensure_bgr
from omnivision.utils.types import Frame


@dataclass
class Invader:
    x: int
    y: int
    alive: bool = True


@dataclass
class LaserShot:
    x: float
    y: float
    vy: float = -18.0


class SpaceInvadersDimension(Dimension):
    """Interactive Space Invaders Arcade game."""

    meta = DimensionMeta(
        slug="space_invaders",
        name="Space Invaders Arcade",
        description="Destroy 8-bit alien invaders live using hand laser cannons",
        category=DimensionCategory.DIGITAL,
        work_scale=0.75,
        tags=("game", "arcade", "space", "invaders", "retro"),
        custom_duration=10.0,
    )

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._score = 0
        self._invaders: list[Invader] = []
        self._lasers: list[LaserShot] = []
        self._invader_dir = 1
        self._initialized = False

    def _reset_invaders(self, width: int) -> None:
        self._invaders.clear()
        start_x = (width - 8 * 60) // 2
        for r in range(3):
            for c in range(8):
                self._invaders.append(Invader(x=start_x + c * 60, y=70 + r * 45))

    def render(self, frame: Frame, elapsed: float) -> Frame:
        frame_bgr = ensure_bgr(frame)
        height, width = frame_bgr.shape[:2]

        if not self._initialized:
            self._reset_invaders(width)
            self._initialized = True

        arcade = (frame_bgr * 0.65).astype(np.uint8)

        # Detect hands for laser cannon firing
        hands = detect_hands(frame_bgr)
        for hand in hands:
            hx, hy = hand.center
            # Draw laser cannon reticle
            cv2.circle(arcade, (hx, hy), 20, (0, 255, 120), 2, cv2.LINE_AA)
            cv2.line(arcade, (hx - 30, hy), (hx + 30, hy), (0, 255, 120), 2, cv2.LINE_AA)
            cv2.line(arcade, (hx, hy - 30), (hx, hy + 30), (0, 255, 120), 2, cv2.LINE_AA)

            # Fire laser shots from hands periodically
            if random.random() < 0.35:
                self._lasers.append(LaserShot(x=float(hx), y=float(hy)))

        # Update and draw lasers
        active_lasers: list[LaserShot] = []
        for laser in self._lasers:
            laser.y += laser.vy
            lx, ly = int(laser.x), int(laser.y)
            cv2.line(arcade, (lx, ly), (lx, ly - 18), (0, 255, 255), 3, cv2.LINE_AA)

            # Hit detection with invaders
            hit = False
            for invader in self._invaders:
                if invader.alive and abs(laser.x - invader.x) < 25 and abs(laser.y - invader.y) < 20:
                    invader.alive = False
                    hit = True
                    self._score += 200
                    # Explosion splash
                    cv2.circle(arcade, (invader.x, invader.y), 30, (0, 180, 255), -1, cv2.LINE_AA)
                    break

            if not hit and laser.y > 0:
                active_lasers.append(laser)

        self._lasers = active_lasers

        # Update and draw Space Invaders
        any_alive = False
        for invader in self._invaders:
            if invader.alive:
                any_alive = True
                ix, iy = invader.x, invader.y
                # Draw 8-bit alien box icon
                cv2.rectangle(arcade, (ix - 16, iy - 12), (ix + 16, iy + 12), (0, 255, 120), -1)
                cv2.rectangle(arcade, (ix - 18, iy - 14), (ix + 18, iy + 14), (255, 255, 255), 1, cv2.LINE_AA)

        if not any_alive:
            self._reset_invaders(width)

        # Draw Score HUD
        draw_text(arcade, f"INVADERS SCORE: {self._score:06d}", (width // 2, 40), scale=0.75, color=(0, 255, 120), font=FONT_BOLD, center=True)

        return arcade
