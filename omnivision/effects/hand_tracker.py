"""Hand tracking and interactive gesture effect utilities.

Uses skin-tone color space analysis and motion contour tracking in OpenCV to locate
hands in real time without extra heavy ML dependencies.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import cv2
import numpy as np

from omnivision.utils.types import BGRColor, Frame


@dataclass(slots=True)
class HandPosition:
    """Detected hand centroid and fingertip info."""

    center: tuple[int, int]
    radius: int
    fingertips: list[tuple[int, int]]


def detect_hands(frame: Frame, min_area: int = 1200) -> list[HandPosition]:
    """Detect hand positions and fingertip clusters using YCrCb skin-color segmentation.

    Args:
        frame: Input BGR frame.
        min_area: Minimum contour area to count as a hand.

    Returns:
        List of detected HandPosition objects.
    """
    height, width = frame.shape[:2]
    ycrcb = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)

    # Skin color threshold bounds in YCrCb space
    min_YCrCb = np.array([0, 133, 77], dtype=np.uint8)
    max_YCrCb = np.array([255, 173, 127], dtype=np.uint8)

    skin_mask = cv2.inRange(ycrcb, min_YCrCb, max_YCrCb)

    # Morphological clean up
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    skin_mask = cv2.erode(skin_mask, kernel, iterations=1)
    skin_mask = cv2.dilate(skin_mask, kernel, iterations=2)
    skin_mask = cv2.GaussianBlur(skin_mask, (5, 5), 0)

    contours, _ = cv2.findContours(skin_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    hands: list[HandPosition] = []
    # Strict max area (15% of screen) to exclude full body, torso or background blobs
    max_area = int((width * height) * 0.15)

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if min_area <= area <= max_area:
            x, y, w, h = cv2.boundingRect(cnt)
            aspect_ratio = float(w) / max(1, float(h))
            hull = cv2.convexHull(cnt, returnPoints=True)
            hull_area = cv2.contourArea(hull) if hull is not None and len(hull) > 0 else area
            solidity = area / max(1.0, hull_area)

            # Strict hand shape checks: ignore torso/body blobs
            if 0.3 <= aspect_ratio <= 3.0 and 0.25 <= solidity <= 0.92:
                (cx, cy), radius = cv2.minEnclosingCircle(cnt)
                center = (int(cx), int(cy))
                rad = max(10, int(radius))

                # Convex hull to find fingertips
                fingertips: list[tuple[int, int]] = []
                if hull is not None and len(hull) > 0:
                    for pt in hull:
                        px, py = pt[0]
                        # Fingertips are points above or around the upper portion of the hand
                        if py < cy + rad * 0.35:
                            fingertips.append((int(px), int(py)))

                # Subsample fingertips to keep unique points
                unique_tips: list[tuple[int, int]] = []
                for tip in fingertips:
                    if not any(math.hypot(tip[0] - u[0], tip[1] - u[1]) < 25 for u in unique_tips):
                        unique_tips.append(tip)

                hands.append(HandPosition(center=center, radius=rad, fingertips=unique_tips[:5]))

    # Keep at most top 2 largest detected hands
    hands.sort(key=lambda h: h.radius, reverse=True)
    return hands[:2]


def draw_hand_energy_rings(
    frame: Frame,
    hands: Sequence[HandPosition],
    elapsed: float,
    *,
    color: BGRColor = (255, 120, 0),
    secondary_color: BGRColor = (255, 230, 80),
) -> Frame:
    """Draw glowing interactive energy rings and particle aura at hand positions.

    Args:
        frame: Target BGR frame, modified in place.
        hands: List of HandPosition objects from detect_hands.
        elapsed: Animation timestamp in seconds.
        color: Primary glowing ring color.
        secondary_color: Secondary accent color.
    """
    if not hands:
        return frame

    overlay = frame.copy()
    height, width = frame.shape[:2]

    for hand in hands:
        cx, cy = hand.center
        r = hand.radius

        # Pulsing concentric energy rings
        pulse = 1.0 + 0.15 * math.sin(elapsed * 8.0)
        r1 = max(5, int(r * 0.6 * pulse))
        r2 = max(10, int(r * 1.1 * pulse))
        r3 = max(15, int(r * 1.5 * pulse))

        cv2.circle(overlay, (cx, cy), r1, color, 2, cv2.LINE_AA)
        cv2.circle(overlay, (cx, cy), r2, secondary_color, 2, cv2.LINE_AA)
        cv2.circle(overlay, (cx, cy), r3, color, 1, cv2.LINE_AA)

        # Rotating crosshair reticle
        angle = elapsed * 3.0
        for i in range(4):
            a = angle + i * (math.pi / 2)
            x1 = int(cx + (r2 + 4) * math.cos(a))
            y1 = int(cy + (r2 + 4) * math.sin(a))
            x2 = int(cx + (r2 + 16) * math.cos(a))
            y2 = int(cy + (r2 + 16) * math.sin(a))
            cv2.line(overlay, (x1, y1), (x2, y2), secondary_color, 2, cv2.LINE_AA)

        # Sparkles on fingertips
        for tip in hand.fingertips:
            cv2.circle(overlay, tip, 5, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(overlay, tip, 9, color, 2, cv2.LINE_AA)

    # Soft alpha blend for glow effect
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, dst=frame)
    return frame
