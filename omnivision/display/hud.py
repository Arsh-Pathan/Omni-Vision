"""The heads-up display.

A deliberately minimal overlay: dimension name, dwell timer, FPS, camera status
and a small animated AI mark. Everything sits inside translucent panels so it
stays readable over any dimension, however bright or busy.

The HUD is a pure function of a :class:`HudState` snapshot. It reads no globals
and owns no timers, so it can be rendered for any state in a test.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from omnivision.utils.drawing import (
    ACCENT,
    DANGER,
    FONT,
    FONT_BOLD,
    MUTED,
    SUCCESS,
    WHITE,
    draw_ai_glyph,
    draw_panel,
    draw_progress_bar,
    draw_status_dot,
    draw_text,
    draw_tracked_text,
    format_duration,
    measure_text,
)
from omnivision.utils.types import BGRColor, Frame


@dataclass(frozen=True, slots=True)
class HudState:
    """Everything the HUD needs to draw one frame."""

    dimension_name: str = ""
    dimension_index: int = 0
    dimension_count: int = 0
    #: Seconds left in the current dimension.
    remaining: float = 0.0
    #: Total dwell time, used for the progress bar.
    duration: float = 30.0
    fps: float = 0.0
    camera_live: bool = True
    camera_label: str = "LIVE"
    paused: bool = False
    #: True in random mode, False in sequential loop.
    random_mode: bool = False
    #: Seconds since start, used to animate the glyph and status pulse.
    elapsed: float = 0.0
    #: Optional transient message, e.g. "Paused" or "Random mode".
    toast: str = ""
    #: Seconds of toast lifetime remaining; 0 hides it.
    toast_remaining: float = 0.0


@dataclass(slots=True)
class HudRenderer:
    """Draws the HUD onto frames.

    Args:
        scale: Multiplier for all text and spacing, for HiDPI or projection use.
        show_fps: Include the FPS readout.
        show_timer: Include the countdown and progress bar.
        show_camera_status: Include the camera indicator.
    """

    scale: float = 1.0
    show_fps: bool = True
    show_timer: bool = True
    show_camera_status: bool = True

    def render(self, frame: Frame, state: HudState) -> Frame:
        """Draw the HUD onto *frame* in place and return it."""
        height, width = frame.shape[:2]
        # Derive a base scale from frame height so the HUD keeps its proportions
        # from a 480p window up to 4K.
        base = (height / 720.0) * self.scale
        margin = int(24 * base)

        self._draw_dimension_panel(frame, state, base, margin)
        self._draw_status_panel(frame, state, base, margin)
        if state.toast and state.toast_remaining > 0:
            self._draw_toast(frame, state, base)
        return frame

    # ------------------------------------------------------------------ #
    # Panels
    # ------------------------------------------------------------------ #

    def _draw_dimension_panel(
        self, frame: Frame, state: HudState, base: float, margin: int
    ) -> None:
        """Bottom-left: dimension name, index and the dwell progress bar."""
        height, width = frame.shape[:2]
        title_scale = 0.78 * base
        meta_scale = 0.46 * base

        title = state.dimension_name or "-"
        title_metrics = measure_text(title, title_scale, 2, FONT_BOLD)

        counter = (
            f"{state.dimension_index + 1}/{state.dimension_count}"
            if state.dimension_count
            else ""
        )
        mode = "RANDOM" if state.random_mode else "SEQUENTIAL"
        subtitle = f"{counter}   {mode}" if counter else mode

        panel_w = max(
            int(300 * base),
            title_metrics.width + int(48 * base),
            measure_text(subtitle, meta_scale, 1).width + int(48 * base),
        )
        panel_h = int((self.show_timer and 108 or 84) * base)
        top = height - margin - panel_h
        left = margin

        draw_panel(
            frame,
            (left, top),
            (left + panel_w, top + panel_h),
            alpha=0.5,
            radius=int(12 * base),
            border_color=ACCENT,
            border_alpha=0.2,
        )

        inner = left + int(20 * base)
        cursor = top + int(34 * base)
        draw_text(
            frame, title, (inner, cursor), scale=title_scale,
            color=WHITE, thickness=2, font=FONT_BOLD,
        )

        cursor += int(24 * base)
        draw_text(frame, subtitle, (inner, cursor), scale=meta_scale, color=MUTED)

        if self.show_timer:
            cursor += int(18 * base)
            bar_w = panel_w - int(40 * base)
            bar_h = max(3, int(5 * base))
            # Bar fills as the dwell time elapses.
            progress = (
                1.0 - float(np.clip(state.remaining / state.duration, 0.0, 1.0))
                if state.duration > 0
                else 0.0
            )
            draw_progress_bar(
                frame, (inner, cursor), (bar_w, bar_h), progress,
                color=MUTED if state.paused else ACCENT,
            )

    def _draw_status_panel(
        self, frame: Frame, state: HudState, base: float, margin: int
    ) -> None:
        """Top-right: AI mark, camera status, FPS and the countdown."""
        width = frame.shape[1]
        text_scale = 0.5 * base

        entries: list[tuple[str, BGRColor]] = []
        if self.show_camera_status:
            entries.append(
                (
                    state.camera_label,
                    SUCCESS if state.camera_live else DANGER,
                )
            )
        if self.show_fps:
            # Amber below 24 FPS: a visible cue that the machine is struggling.
            fps_color = ACCENT if state.fps >= 24 else (90, 170, 250)
            entries.append((f"{state.fps:4.1f} FPS", fps_color))
        if self.show_timer:
            entries.append((format_duration(state.remaining), WHITE))
        if state.paused:
            entries.append(("PAUSED", DANGER))

        if not entries:
            return

        gap = int(18 * base)
        glyph_space = int(42 * base)
        widths = [measure_text(text, text_scale, 1).width for text, _ in entries]
        panel_w = sum(widths) + gap * len(entries) + glyph_space + int(20 * base)
        panel_h = int(46 * base)

        left = width - margin - panel_w
        top = margin

        draw_panel(
            frame,
            (left, top),
            (left + panel_w, top + panel_h),
            alpha=0.5,
            radius=int(12 * base),
            border_color=ACCENT,
            border_alpha=0.2,
        )

        # Animated AI mark: signals the pipeline is live.
        glyph_center = (left + int(26 * base), top + panel_h // 2)
        draw_ai_glyph(
            frame, glyph_center, size=int(9 * base), color=ACCENT,
            phase=state.elapsed * 1.4,
        )

        cursor = left + glyph_space + int(6 * base)
        baseline = top + panel_h // 2 + int(6 * base)
        for (text, color), text_width in zip(entries, widths):
            if text in {"LIVE", "NO SIGNAL", "RECONNECTING"}:
                # Breathing dot for the camera indicator.
                pulse = 0.5 + 0.5 * float(np.sin(state.elapsed * 3.0))
                draw_status_dot(
                    frame,
                    (cursor + int(5 * base), top + panel_h // 2),
                    color=color,
                    radius=max(2, int(4 * base)),
                    pulse=pulse if state.camera_live else 1.0,
                )
                cursor += int(18 * base)
            draw_text(frame, text, (cursor, baseline), scale=text_scale, color=color)
            cursor += text_width + gap

    def _draw_toast(self, frame: Frame, state: HudState, base: float) -> None:
        """Modern, glassmorphic bottom-left notification card with smooth slide animation."""
        import math

        height, width = frame.shape[:2]
        margin = int(24 * base)
        scale = 0.60 * base
        meta_scale = 0.38 * base

        # Lifetime total is 2.0s: slide in during first 0.3s, fade out during last 0.4s
        life = state.toast_remaining
        if life > 1.7:
            slide = (2.0 - life) / 0.3  # 0 to 1
        elif life < 0.4:
            slide = life / 0.4  # 1 to 0
        else:
            slide = 1.0

        alpha = float(np.clip(slide, 0.0, 1.0))
        if alpha <= 0.01:
            return

        slide_offset = int((1.0 - alpha) * 20 * base)

        title = state.toast or "DIMENSION"
        title_metrics = measure_text(title, scale, 2, FONT_BOLD)
        meta_metrics = measure_text("NOW ENTERING", meta_scale, 1, FONT)

        content_w = max(title_metrics.width, meta_metrics.width)
        dot_space = int(28 * base)
        panel_w = content_w + dot_space + int(36 * base)
        panel_h = int(52 * base)

        left = margin
        top = height - margin - panel_h + slide_offset

        # Glassmorphic dark rounded panel
        draw_panel(
            frame,
            (left, top),
            (left + panel_w, top + panel_h),
            alpha=0.75 * alpha,
            radius=int(14 * base),
            border_color=ACCENT,
            border_alpha=0.45 * alpha,
        )

        # Left accent vertical indicator bar
        bar_x = left + int(4 * base)
        cv2.line(
            frame,
            (bar_x, top + int(10 * base)),
            (bar_x, top + panel_h - int(10 * base)),
            ACCENT,
            int(3 * base),
            cv2.LINE_AA,
        )

        # Pulsing active neon dot
        pulse = 0.5 + 0.5 * math.sin(state.elapsed * 6.0)
        draw_status_dot(
            frame,
            (left + int(22 * base), top + panel_h // 2),
            color=SUCCESS,
            radius=max(2, int(4 * base)),
            pulse=pulse,
        )

        # Draw "NOW ENTERING" sub-label
        text_x = left + int(36 * base)
        draw_text(
            frame,
            "NOW ENTERING",
            (text_x, top + int(20 * base)),
            scale=meta_scale,
            color=MUTED,
            font=FONT,
            alpha=alpha,
        )

        # Draw Dimension Name
        draw_text(
            frame,
            title,
            (text_x, top + int(40 * base)),
            scale=scale,
            color=WHITE,
            thickness=2,
            font=FONT_BOLD,
            alpha=alpha,
        )


@dataclass(slots=True)
class AnnouncementRenderer:
    """Draws the full-screen "Entering... <Dimension>" card.

    Shown for ~2 seconds before each switch. It fades in and out on a sine
    envelope, and dims the underlying frame so the text always reads clearly.
    """

    #: Fraction of the card's lifetime spent fading in and out.
    fade_fraction: float = 0.25

    def render(
        self, frame: Frame, dimension_name: str, progress: float, *, scale: float = 1.0
    ) -> Frame:
        """Draw the card over *frame*.

        Args:
            frame: Background frame, modified in place.
            dimension_name: Name of the dimension being entered.
            progress: Position through the announcement in ``[0, 1]``.
            scale: HUD scale multiplier.
        """
        alpha = self._envelope(progress)
        if alpha <= 0.01:
            return frame

        height, width = frame.shape[:2]
        base = (height / 720.0) * scale

        # Dim the frame so the text is legible over any dimension.
        overlay = frame.copy()
        overlay[:] = (0, 0, 0)
        import cv2

        cv2.addWeighted(overlay, 0.55 * alpha, frame, 1.0 - 0.55 * alpha, 0, dst=frame)

        center_y = height // 2

        draw_tracked_text(
            frame,
            "ENTERING",
            (width // 2, center_y - int(38 * base)),
            scale=0.62 * base,
            color=MUTED,
            thickness=1,
            font=FONT,
            tracking=int(9 * base),
            center=True,
            alpha=alpha,
        )
        draw_tracked_text(
            frame,
            dimension_name.upper(),
            (width // 2, center_y + int(34 * base)),
            scale=1.5 * base,
            color=WHITE,
            thickness=2,
            font=FONT_BOLD,
            tracking=int(6 * base),
            center=True,
            alpha=alpha,
        )

        # Thin accent rule beneath the title.
        rule_half = int(min(width * 0.28, 380 * base))
        rule_y = center_y + int(60 * base)
        line = frame.copy()
        cv2.line(
            line,
            (width // 2 - rule_half, rule_y),
            (width // 2 + rule_half, rule_y),
            ACCENT, max(1, int(2 * base)), cv2.LINE_AA,
        )
        cv2.addWeighted(line, alpha * 0.9, frame, 1 - alpha * 0.9, 0, dst=frame)
        return frame

    def _envelope(self, progress: float) -> float:
        """Opacity over the card's lifetime: fade in, hold, fade out."""
        t = float(np.clip(progress, 0.0, 1.0))
        fade = max(1e-3, self.fade_fraction)
        if t < fade:
            return t / fade
        if t > 1.0 - fade:
            return (1.0 - t) / fade
        return 1.0
