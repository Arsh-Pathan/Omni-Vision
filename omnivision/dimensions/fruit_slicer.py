"""Fruit Slicer Arcade - interactive fruit slicing arcade game."""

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
class FruitTarget:
    x: float
    y: float
    vx: float
    vy: float
    radius: int
    color: tuple[int, int, int]
    name: str
    sliced: bool = False


class FruitSlicerDimension(Dimension):
    """Interactive Fruit Slicer Arcade game played with your hands."""

    meta = DimensionMeta(
        slug="fruit_slicer",
        name="Fruit Slicer Arcade",
        description="Slash flying arcade fruits live with hand gestures",
        category=DimensionCategory.DIGITAL,
        work_scale=0.75,
        tags=("game", "arcade", "fruit", "interactive", "slash"),
        custom_duration=10.0,
    )

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._score = 0
        self._fruits: list[FruitTarget] = []
        self._colors = [
            ((0, 60, 255), "Apple"),      # Red
            ((0, 220, 255), "Orange"),    # Orange/Yellow
            ((0, 220, 60), "Watermelon"), # Green
            ((255, 60, 200), "Berry"),    # Magenta
        ]

    def render(self, frame: Frame, elapsed: float) -> Frame:
        frame_bgr = ensure_bgr(frame)
        height, width = frame_bgr.shape[:2]

        # Spawn new fruit target periodically
        if len(self._fruits) < 4 and random.random() < 0.15:
            color, name = random.choice(self._colors)
            fx = random.uniform(100, width - 100)
            fy = height + 30
            fvx = random.uniform(-3.5, 3.5)
            fvy = random.uniform(-14.0, -10.0)
            self._fruits.append(FruitTarget(x=fx, y=fy, vx=fvx, vy=fvy, radius=28, color=color, name=name))

        # Detect hands
        hands = detect_hands(frame_bgr)
        blade_pts: list[tuple[int, int]] = []
        for hand in hands:
            blade_pts.append(hand.center)
            blade_pts.extend(hand.fingertips)

        arcade = frame_bgr.copy()

        # Draw katana slash blade trails on hand positions
        for pt in blade_pts:
            cv2.circle(arcade, pt, 8, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(arcade, pt, 14, (0, 220, 255), 2, cv2.LINE_AA)

        # Update & draw fruits
        updated_fruits: list[FruitTarget] = []
        for fruit in self._fruits:
            fruit.x += fruit.vx
            fruit.y += fruit.vy
            fruit.vy += 0.45  # gravity

            # Check collision with blade points
            if not fruit.sliced:
                for pt in blade_pts:
                    dist = math.hypot(fruit.x - pt[0], fruit.y - pt[1])
                    if dist < fruit.radius + 15:
                        fruit.sliced = True
                        self._score += 100
                        # Splash effect
                        cv2.circle(arcade, (int(fruit.x), int(fruit.y)), 45, fruit.color, -1, cv2.LINE_AA)
                        break

            # Draw fruit or sliced halves
            fx, fy = int(fruit.x), int(fruit.y)
            if not fruit.sliced:
                cv2.circle(arcade, (fx, fy), fruit.radius, fruit.color, -1, cv2.LINE_AA)
                cv2.circle(arcade, (fx, fy), fruit.radius + 3, (255, 255, 255), 2, cv2.LINE_AA)
            else:
                # Sliced fruit halves moving apart
                cv2.circle(arcade, (fx - 15, fy), fruit.radius // 2, fruit.color, -1, cv2.LINE_AA)
                cv2.circle(arcade, (fx + 15, fy), fruit.radius // 2, fruit.color, -1, cv2.LINE_AA)

            if fruit.y < height + 60:
                updated_fruits.append(fruit)

        self._fruits = updated_fruits

        # Draw Arcade HUD
        score_txt = f"SCORE: {self._score:05d} PTS"
        draw_text(arcade, score_txt, (width // 2, 40), scale=0.75, color=(0, 240, 255), font=FONT_BOLD, center=True)

        return arcade
