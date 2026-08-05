"""Pong Arcade - interactive 8-bit retro Pong game played with your hands."""

from __future__ import annotations

import math
import random
from typing import Any, Mapping

import cv2
import numpy as np

from omnivision.dimensions.base import Dimension, DimensionCategory, DimensionMeta
from omnivision.effects.hand_tracker import detect_hands
from omnivision.utils.drawing import FONT_BOLD, draw_text
from omnivision.utils.image import ensure_bgr
from omnivision.utils.types import Frame


class PongGameDimension(Dimension):
    """Interactive Arcade Pong played live using hand gestures."""

    meta = DimensionMeta(
        slug="pong_game",
        name="Pong Arcade Game",
        description="Interactive 8-bit arcade Pong bouncing off your hand movements",
        category=DimensionCategory.DIGITAL,
        work_scale=0.75,
        tags=("game", "arcade", "pong", "interactive", "retro"),
        custom_duration=10.0,
    )

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._ball_x = 320.0
        self._ball_y = 240.0
        self._vx = 8.0
        self._vy = 6.0
        self._score_l = 0
        self._score_r = 0
        self._initialized = False

    def render(self, frame: Frame, elapsed: float) -> Frame:
        frame_bgr = ensure_bgr(frame)
        height, width = frame_bgr.shape[:2]

        if not self._initialized:
            self._ball_x = width / 2.0
            self._ball_y = height / 2.0
            self._initialized = True

        # Render dark CRT scanline arcade backdrop
        arcade = (frame_bgr * 0.7).astype(np.uint8)

        # Draw green central dashed net line
        for y in range(0, height, 20):
            cv2.line(arcade, (width // 2, y), (width // 2, y + 10), (0, 255, 120), 2, cv2.LINE_AA)

        # Detect hands for left & right paddles
        hands = detect_hands(frame_bgr)
        left_paddle_y = height // 2
        right_paddle_y = height // 2

        for hand in hands:
            hx, hy = hand.center
            if hx < width // 2:
                left_paddle_y = hy
            else:
                right_paddle_y = hy

            # Draw glowing player paddles on hands
            px = max(10, min(width - 20, hx))
            cv2.rectangle(arcade, (px - 8, hy - 40), (px + 8, hy + 40), (0, 240, 255), -1)
            cv2.rectangle(arcade, (px - 10, hy - 42), (px + 10, hy + 42), (255, 255, 255), 2, cv2.LINE_AA)

        # Default AI paddles on margins if hands not present
        cv2.rectangle(arcade, (20, left_paddle_y - 35), (32, left_paddle_y + 35), (0, 255, 120), -1)
        cv2.rectangle(arcade, (width - 32, right_paddle_y - 35), (width - 20, right_paddle_y + 35), (0, 255, 120), -1)

        # Update ball position
        self._ball_x += self._vx
        self._ball_y += self._vy

        # Bounce top/bottom walls
        if self._ball_y <= 15 or self._ball_y >= height - 15:
            self._vy *= -1.0
            self._ball_y = max(15.0, min(height - 15.0, self._ball_y))

        # Check collision with paddles
        if self._ball_x <= 35 and abs(self._ball_y - left_paddle_y) < 50:
            self._vx = abs(self._vx) + 0.2
            self._score_l += 1
        elif self._ball_x >= width - 35 and abs(self._ball_y - right_paddle_y) < 50:
            self._vx = -abs(self._vx) - 0.2
            self._score_r += 1

        # Reset if ball out of bounds
        if self._ball_x < 0 or self._ball_x > width:
            self._ball_x = width / 2.0
            self._ball_y = height / 2.0
            self._vx = 8.0 if random.random() > 0.5 else -8.0
            self._vy = 6.0 if random.random() > 0.5 else -6.0

        # Draw glowing arcade ball
        bx, by = int(self._ball_x), int(self._ball_y)
        cv2.circle(arcade, (bx, by), 10, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(arcade, (bx, by), 16, (0, 255, 255), 2, cv2.LINE_AA)

        # Draw arcade score counter
        score_str = f"{self._score_l:02d}   ARCADE PONG   {self._score_r:02d}"
        draw_text(arcade, score_str, (width // 2, 40), scale=0.7, color=(0, 255, 255), font=FONT_BOLD, center=True)

        return arcade
