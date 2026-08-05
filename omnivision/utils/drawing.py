"""Text and shape drawing helpers for the HUD and transition cards.

OpenCV's drawing API is low-level and verbose; these wrappers add the pieces the
UI actually needs — measured text, alpha-blended panels, rounded rectangles and
letter-spaced titles — so the HUD code stays declarative.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from omnivision.utils.types import BGRColor, Frame

#: Default face. Hershey fonts ship with OpenCV, so there is no asset to load
#: and the HUD renders identically on every platform.
FONT = cv2.FONT_HERSHEY_SIMPLEX
FONT_BOLD = cv2.FONT_HERSHEY_DUPLEX

WHITE: BGRColor = (255, 255, 255)
BLACK: BGRColor = (0, 0, 0)
ACCENT: BGRColor = (255, 200, 90)   # warm cyan-ish highlight in BGR
MUTED: BGRColor = (170, 170, 170)
SUCCESS: BGRColor = (120, 220, 120)
DANGER: BGRColor = (90, 90, 240)


@dataclass(frozen=True, slots=True)
class TextMetrics:
    """Measured size of a rendered string."""

    width: int
    height: int
    baseline: int

    @property
    def size(self) -> tuple[int, int]:
        return self.width, self.height


def measure_text(
    text: str, scale: float = 0.6, thickness: int = 1, font: int = FONT
) -> TextMetrics:
    """Return the pixel extents *text* would occupy."""
    (width, height), baseline = cv2.getTextSize(text, font, scale, thickness)
    return TextMetrics(width, height, baseline)


def draw_text(
    frame: Frame,
    text: str,
    origin: tuple[int, int],
    *,
    scale: float = 0.6,
    color: BGRColor = WHITE,
    thickness: int = 1,
    font: int = FONT,
    shadow: bool = True,
    shadow_color: BGRColor = BLACK,
    shadow_offset: int = 1,
    center: bool = False,
    alpha: float = 1.0,
) -> Frame:
    """Draw *text* onto *frame*, in place unless *alpha* is below 1.

    Args:
        frame: Target image, modified in place when ``alpha >= 1``.
        text: String to draw.
        origin: Baseline-left position, or the baseline-centre when *center*.
        scale: OpenCV font scale.
        color: Text colour.
        thickness: Stroke thickness.
        font: An OpenCV Hershey font constant.
        shadow: Draw a 1px offset dark copy first so text stays legible over
            bright or busy frames.
        shadow_color: Colour of that drop shadow.
        shadow_offset: Shadow displacement in pixels.
        center: Treat *origin* as the horizontal centre of the string.
        alpha: Opacity; values below 1 composite via a temporary copy.

    Returns:
        The frame that was drawn on.
    """
    if not text:
        return frame

    x, y = origin
    if center:
        x -= measure_text(text, scale, thickness, font).width // 2

    target = frame if alpha >= 1.0 else frame.copy()

    if shadow:
        cv2.putText(
            target,
            text,
            (x + shadow_offset, y + shadow_offset),
            font,
            scale,
            shadow_color,
            thickness,
            cv2.LINE_AA,
        )
    cv2.putText(target, text, (x, y), font, scale, color, thickness, cv2.LINE_AA)

    if alpha < 1.0:
        cv2.addWeighted(target, alpha, frame, 1.0 - alpha, 0.0, dst=frame)
    return frame


def draw_tracked_text(
    frame: Frame,
    text: str,
    origin: tuple[int, int],
    *,
    scale: float = 1.4,
    color: BGRColor = WHITE,
    thickness: int = 2,
    font: int = FONT_BOLD,
    tracking: int = 6,
    center: bool = True,
    alpha: float = 1.0,
) -> Frame:
    """Draw *text* with extra letter spacing, glyph by glyph.

    OpenCV has no tracking control, so the title cards get their airy look by
    positioning each character manually.

    Args:
        tracking: Additional pixels inserted between characters.
    """
    if not text:
        return frame

    widths = [measure_text(char, scale, thickness, font).width for char in text]
    total = sum(widths) + tracking * (len(text) - 1)

    x, y = origin
    if center:
        x -= total // 2

    target = frame if alpha >= 1.0 else frame.copy()
    for char, width in zip(text, widths):
        if char != " ":
            cv2.putText(
                target, char, (x + 2, y + 2), font, scale, BLACK, thickness, cv2.LINE_AA
            )
            cv2.putText(
                target, char, (x, y), font, scale, color, thickness, cv2.LINE_AA
            )
        x += width + tracking

    if alpha < 1.0:
        cv2.addWeighted(target, alpha, frame, 1.0 - alpha, 0.0, dst=frame)
    return frame


def draw_panel(
    frame: Frame,
    top_left: tuple[int, int],
    bottom_right: tuple[int, int],
    *,
    color: BGRColor = BLACK,
    alpha: float = 0.45,
    radius: int = 10,
    border_color: BGRColor | None = None,
    border_alpha: float = 0.25,
) -> Frame:
    """Draw a translucent rounded panel, clipped to the frame bounds.

    Used as the backdrop for HUD text so it stays readable regardless of what
    the camera is pointed at.
    """
    height, width = frame.shape[:2]
    x1 = max(0, min(top_left[0], width - 1))
    y1 = max(0, min(top_left[1], height - 1))
    x2 = max(0, min(bottom_right[0], width))
    y2 = max(0, min(bottom_right[1], height))
    if x2 <= x1 or y2 <= y1:
        return frame

    region = frame[y1:y2, x1:x2]
    shape = np.zeros_like(region)
    local = (0, 0, x2 - x1 - 1, y2 - y1 - 1)
    _rounded_rect(shape, local, color, radius, filled=True)

    # Blend only inside the rounded silhouette so corners stay transparent.
    mask = np.zeros(region.shape[:2], dtype=np.uint8)
    _rounded_rect(mask, local, 255, radius, filled=True)
    weight = (mask.astype(np.float32) / 255.0 * alpha)[:, :, np.newaxis]
    blended = region.astype(np.float32) * (1 - weight) + shape.astype(np.float32) * weight
    region[:] = np.clip(blended, 0, 255).astype(np.uint8)

    if border_color is not None:
        border = region.copy()
        _rounded_rect(border, local, border_color, radius, filled=False)
        cv2.addWeighted(border, border_alpha, region, 1 - border_alpha, 0, dst=region)
    return frame


def _rounded_rect(
    image: np.ndarray,
    box: tuple[int, int, int, int],
    color: BGRColor | int,
    radius: int,
    *,
    filled: bool,
) -> None:
    """Stroke or fill a rounded rectangle described by ``(x1, y1, x2, y2)``."""
    x1, y1, x2, y2 = box
    radius = max(0, min(radius, (x2 - x1) // 2, (y2 - y1) // 2))
    thickness = -1 if filled else 1

    if radius == 0:
        cv2.rectangle(image, (x1, y1), (x2, y2), color, thickness, cv2.LINE_AA)
        return

    if filled:
        cv2.rectangle(image, (x1 + radius, y1), (x2 - radius, y2), color, -1)
        cv2.rectangle(image, (x1, y1 + radius), (x2, y2 - radius), color, -1)
    else:
        cv2.line(image, (x1 + radius, y1), (x2 - radius, y1), color, 1, cv2.LINE_AA)
        cv2.line(image, (x1 + radius, y2), (x2 - radius, y2), color, 1, cv2.LINE_AA)
        cv2.line(image, (x1, y1 + radius), (x1, y2 - radius), color, 1, cv2.LINE_AA)
        cv2.line(image, (x2, y1 + radius), (x2, y2 - radius), color, 1, cv2.LINE_AA)

    for cx, cy, start in (
        (x1 + radius, y1 + radius, 180),
        (x2 - radius, y1 + radius, 270),
        (x2 - radius, y2 - radius, 0),
        (x1 + radius, y2 - radius, 90),
    ):
        cv2.ellipse(
            image, (cx, cy), (radius, radius), start, 0, 90, color, thickness, cv2.LINE_AA
        )


def draw_progress_bar(
    frame: Frame,
    top_left: tuple[int, int],
    size: tuple[int, int],
    progress: float,
    *,
    color: BGRColor = ACCENT,
    track_color: BGRColor = (60, 60, 60),
    alpha: float = 0.9,
) -> Frame:
    """Draw a horizontal progress bar showing *progress* in ``[0, 1]``."""
    x, y = top_left
    width, height = size
    progress = float(np.clip(progress, 0.0, 1.0))

    overlay = frame.copy()
    cv2.rectangle(overlay, (x, y), (x + width, y + height), track_color, -1, cv2.LINE_AA)
    filled = int(width * progress)
    if filled > 0:
        cv2.rectangle(overlay, (x, y), (x + filled, y + height), color, -1, cv2.LINE_AA)
    cv2.addWeighted(overlay, alpha, frame, 1.0 - alpha, 0.0, dst=frame)
    return frame


def draw_status_dot(
    frame: Frame,
    center: tuple[int, int],
    *,
    color: BGRColor = SUCCESS,
    radius: int = 4,
    pulse: float = 1.0,
) -> Frame:
    """Draw a filled dot with a soft halo, used for the camera status light.

    Args:
        pulse: Halo scale in ``[0, 1]``, typically driven by a sine wave so the
            indicator breathes.
    """
    cv2.circle(frame, center, radius, color, -1, cv2.LINE_AA)
    halo = max(radius + 1, int(radius * (1.6 + 0.8 * pulse)))
    overlay = frame.copy()
    cv2.circle(overlay, center, halo, color, 1, cv2.LINE_AA)
    cv2.addWeighted(overlay, 0.35 * pulse, frame, 1 - 0.35 * pulse, 0, dst=frame)
    return frame


def draw_ai_glyph(
    frame: Frame,
    center: tuple[int, int],
    *,
    size: int = 11,
    color: BGRColor = ACCENT,
    phase: float = 0.0,
) -> Frame:
    """Draw the small "AI" mark: a rotating node constellation.

    Purely decorative — it signals that the pipeline is live without needing an
    image asset.

    Args:
        center: Glyph centre.
        size: Radius of the orbiting nodes.
        phase: Rotation in radians; animate it for a slow spin.
    """
    cx, cy = center
    nodes = 3
    points: list[tuple[int, int]] = []
    for index in range(nodes):
        angle = phase + index * (2 * np.pi / nodes)
        points.append((int(cx + size * np.cos(angle)), int(cy + size * np.sin(angle))))

    overlay = frame.copy()
    for index, point in enumerate(points):
        cv2.line(overlay, point, points[(index + 1) % nodes], color, 1, cv2.LINE_AA)
    for point in points:
        cv2.circle(overlay, point, 2, color, -1, cv2.LINE_AA)
    cv2.circle(overlay, (cx, cy), 2, WHITE, -1, cv2.LINE_AA)
    cv2.addWeighted(overlay, 0.85, frame, 0.15, 0, dst=frame)
    return frame


def format_duration(seconds: float) -> str:
    """Format seconds as ``M:SS`` (or ``H:MM:SS`` past an hour)."""
    seconds = max(0, int(seconds))
    minutes, secs = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes}:{secs:02d}"
