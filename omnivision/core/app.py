"""The OmniVision application.

Owns the render loop and wires the subsystems together. Every collaborator —
frame source, window, registries, model manager — is injected, so the same class
runs the real mirror, a headless benchmark, or a unit test with a scripted
camera.

The loop is deliberately linear and does exactly one thing per frame:

1. Read a frame from the source.
2. Ask the scheduler what phase we are in.
3. Render the dimension(s) that phase requires.
4. Draw the HUD and any announcement.
5. Present, then handle input.

Every stage is wrapped so a failure degrades the output rather than ending the
session.
"""

from __future__ import annotations

import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from omnivision.camera import Camera, CameraError, CameraState, FrameSource
from omnivision.config.settings import AppConfig
from omnivision.core.scheduler import Phase, Scheduler
from omnivision.dimensions.base import Dimension
from omnivision.dimensions.registry import DimensionRegistry
from omnivision.display.hud import AnnouncementRenderer, HudRenderer, HudState
from omnivision.display.window import DisplayWindow, Key
from omnivision.models.manager import ModelManager
from omnivision.transitions.registry import TransitionRegistry
from omnivision.utils.drawing import WHITE, draw_text, draw_tracked_text
from omnivision.utils.logger import get_logger
from omnivision.utils.timing import FpsMeter
from omnivision.utils.types import Frame

logger = get_logger(__name__)


@dataclass(slots=True)
class RunStats:
    """Totals for one session, logged on exit."""

    frames: int = 0
    dropped: int = 0
    switches: int = 0
    started_at: float = field(default_factory=time.perf_counter)

    @property
    def duration(self) -> float:
        return time.perf_counter() - self.started_at

    @property
    def average_fps(self) -> float:
        return self.frames / self.duration if self.duration > 0 else 0.0


class OmniVisionApp:
    """The multidimensional mirror.

    Args:
        config: Application configuration.
        source: Frame source. A real :class:`~omnivision.camera.Camera` is built
            from the config when omitted.
        window: Output window. A real :class:`DisplayWindow` when omitted; pass
            a :class:`~omnivision.display.window.HeadlessWindow` for tests.
        dimension_registry: Dimension registry; discovered when omitted.
        transition_registry: Transition registry; discovered when omitted.
        models: Model manager; built from the config when omitted.
        rng: Random source, injectable for deterministic tests.
    """

    def __init__(
        self,
        config: AppConfig,
        *,
        source: FrameSource | None = None,
        window: Any | None = None,
        dimension_registry: DimensionRegistry | None = None,
        transition_registry: TransitionRegistry | None = None,
        models: ModelManager | None = None,
        rng: random.Random | None = None,
    ) -> None:
        self._config = config
        self._rng = rng or random.Random()

        # Registries: discover unless one was supplied.
        if dimension_registry is None:
            from omnivision.dimensions.registry import get_registry as dimension_get

            dimension_registry = dimension_get()
        if transition_registry is None:
            from omnivision.transitions.registry import get_registry as transition_get

            transition_registry = transition_get()
        self._dimension_registry = dimension_registry
        self._transition_registry = transition_registry

        self._models = models if models is not None else ModelManager(config)
        self._owns_models = models is None

        self._source = source if source is not None else Camera(config.camera)
        self._owns_source = source is None

        self._window = window if window is not None else DisplayWindow(config.display)
        self._owns_window = window is None

        self._hud = HudRenderer(
            scale=config.display.ui_scale,
            show_fps=config.display.show_fps,
            show_timer=config.display.show_timer,
            show_camera_status=config.display.show_camera_status,
        )
        self._announcer = AnnouncementRenderer()
        self._show_ui = config.display.show_ui

        self._fps = FpsMeter(window=config.display.fps_smoothing)
        self._stats = RunStats()
        self._scheduler: Scheduler | None = None
        self._running = False

        #: Last successfully rendered frame, shown if the camera drops out.
        self._last_good: Frame | None = None
        #: Transient HUD message and its expiry.
        self._toast = ""
        self._toast_until = 0.0
        self._active_dimension_slug = ""
        #: Wall-clock of the last periodic FPS log.
        self._last_fps_log = time.perf_counter()

    # ------------------------------------------------------------------ #
    # Setup
    # ------------------------------------------------------------------ #

    def _build_scheduler(self) -> Scheduler:
        """Instantiate the dimension rotation and its scheduler."""
        config = self._config.dimensions

        order = self._dimension_registry.resolve_order(
            enabled=config.enabled, disabled=config.disabled
        )
        if not order:
            raise RuntimeError(
                "No dimensions available. Check 'dimensions.enabled' and "
                "'dimensions.disabled' in your configuration."
            )

        dimensions = self._dimension_registry.create_all(
            order,
            options=config.options,
            models=self._models,
            max_errors=self._config.performance.max_dimension_errors,
        )
        if not dimensions:
            raise RuntimeError("No dimensions could be instantiated")

        start_index = 0
        if config.start_with:
            for position, dimension in enumerate(dimensions):
                if dimension.slug == config.start_with:
                    start_index = position
                    break
            else:
                logger.warning(
                    "start_with='%s' is not in the rotation; starting at the beginning",
                    config.start_with,
                )

        return Scheduler(
            dimensions,
            self._transition_registry,
            dimension_duration=config.duration,
            announce_duration=self._config.transition.announce_duration,
            transition_duration=self._config.transition.duration,
            transition_pool=self._config.transition.enabled,
            random_transitions=self._config.transition.random_order,
            random_dimensions=config.random_order,
            start_index=start_index,
            rng=self._rng,
        )

    # ------------------------------------------------------------------ #
    # Main loop
    # ------------------------------------------------------------------ #

    def run(self, *, max_frames: int | None = None) -> RunStats:
        """Run the mirror until the user exits.

        Args:
            max_frames: Stop after this many frames. Used by tests and
                benchmarks; ``None`` runs until Esc or window close.

        Returns:
            Statistics for the session.
        """
        logger.info("OmniVision starting")
        self._running = True

        try:
            self._start_source()
            self._scheduler = self._build_scheduler()
            self._window.open()
            self._preload_models()

            self._loop(max_frames)

        except CameraError as exc:
            logger.error("Camera unavailable: %s", exc)
            raise
        except KeyboardInterrupt:
            logger.info("Interrupted by user")
        finally:
            self._shutdown()

        logger.info(
            "Session ended: %d frames in %.1fs (%.1f FPS average), %d switches",
            self._stats.frames,
            self._stats.duration,
            self._stats.average_fps,
            self._stats.switches,
        )
        return self._stats

    def _sync_switch_count(self) -> None:
        """Copy the scheduler's switch tally into the session stats.

        The scheduler is the single source of truth here, since switches happen
        both automatically on the timer and manually via hotkeys.
        """
        if self._scheduler is not None:
            self._stats.switches = self._scheduler.switch_count

    def _start_source(self) -> None:
        """Bring the frame source online."""
        self._source.start()
        if not self._source.is_live:
            logger.warning(
                "Frame source is not live yet (state=%s); continuing anyway",
                self._source.state.value,
            )

    def _preload_models(self) -> None:
        """Queue background loads for models the rotation might want."""
        if self._scheduler is None:
            return
        wanted: set[str] = set()
        for dimension in self._scheduler.dimensions:
            wanted.update(dimension.meta.requires_models)
        if wanted:
            logger.debug("Preloading models: %s", ", ".join(sorted(wanted)))
            self._models.preload(tuple(wanted))

    def _loop(self, max_frames: int | None) -> None:
        """The render loop."""
        assert self._scheduler is not None
        # Frame interval used to pace waitKey, so we neither spin nor lag.
        target_interval = 1.0 / max(1, self._config.camera.target_fps)

        while self._running:
            frame_start = time.perf_counter()

            frame = self._acquire_frame()
            if frame is None:
                # No frame yet: show a holding screen rather than freezing.
                frame = self._placeholder_frame()

            state = self._scheduler.update()
            output = self._render(frame, state)

            # Trigger 2-second bottom-left notification toast whenever dimension switches
            if state.current.slug != self._active_dimension_slug:
                self._active_dimension_slug = state.current.slug
                self._show_toast(state.current.name, duration=2.0)

            now = time.perf_counter()
            toast_remaining = max(0.0, self._toast_until - now)

            if self._show_ui:
                output = self._draw_overlays(output, state)
            elif toast_remaining > 0:
                # Draw the bottom-left notification toast even when main UI is hidden
                base = (output.shape[0] / 720.0) * self._config.display.ui_scale
                self._hud._draw_toast(
                    output,
                    HudState(
                        toast=self._toast,
                        toast_remaining=toast_remaining,
                    ),
                    base,
                )

            self._window.show(output)
            self._stats.frames += 1
            self._fps.tick()
            self._sync_switch_count()
            self._log_fps_periodically()

            # Pace the loop: sleep the remaining budget inside waitKey so the GUI
            # stays responsive instead of using time.sleep.
            spent = time.perf_counter() - frame_start
            wait_ms = max(1, int((target_interval - spent) * 1000))
            command = self._window.poll(wait_ms)
            if command is not Key.NONE:
                self._handle_command(command)

            if self._window.closed_by_user:
                logger.info("Window closed by user")
                break
            if max_frames is not None and self._stats.frames >= max_frames:
                logger.debug("Reached max_frames=%d", max_frames)
                break

    def _acquire_frame(self) -> Frame | None:
        """Read the newest frame, falling back to the last good one."""
        try:
            frame = self._source.read()
        except Exception as exc:  # pragma: no cover - driver-level failure
            logger.error("Frame source raised: %s", exc)
            frame = None

        if frame is None or frame.size == 0:
            self._stats.dropped += 1
            return self._last_good

        if self._config.performance.processing_scale < 1.0:
            scale = self._config.performance.processing_scale
            height, width = frame.shape[:2]
            frame = cv2.resize(
                frame,
                (max(1, int(width * scale)), max(1, int(height * scale))),
                interpolation=cv2.INTER_AREA,
            )
        else:
            target_w, target_h = self._config.camera.resolution.as_tuple
            if frame.shape[1] < target_w or frame.shape[0] < target_h:
                frame = cv2.resize(frame, (target_w, target_h), interpolation=cv2.INTER_CUBIC)

        self._last_good = frame
        return frame

    # ------------------------------------------------------------------ #
    # Rendering
    # ------------------------------------------------------------------ #

    def _render(self, frame: Frame, state: Any) -> Frame:
        """Produce the dimension output for this frame."""
        if state.phase is Phase.TRANSITIONING and state.incoming is not None:
            before = state.current.process(frame)
            after = state.incoming.process(frame)
            if state.transition is not None:
                return state.transition.apply(before, after, state.phase_progress)
            # No transition available: hard cut at the midpoint.
            return after if state.phase_progress >= 0.5 else before

        # ACTIVE and ANNOUNCING both show the current dimension. During the
        # announcement the outgoing dimension keeps running underneath the card,
        # so the mirror never goes dead.
        return state.current.process(frame)

    def _draw_overlays(self, frame: Frame, state: Any) -> Frame:
        """Draw the announcement card and HUD."""
        assert self._scheduler is not None

        if state.phase is Phase.ANNOUNCING and state.incoming is not None:
            self._announcer.render(
                frame,
                state.incoming.name,
                state.phase_progress,
                scale=self._config.display.ui_scale,
            )

        now = time.perf_counter()
        toast_remaining = max(0.0, self._toast_until - now)

        self._hud.render(
            frame,
            HudState(
                dimension_name=state.current.name,
                dimension_index=state.index,
                dimension_count=self._scheduler.count,
                remaining=state.remaining,
                duration=self._scheduler.dimension_duration,
                fps=self._fps.fps,
                camera_live=self._source.is_live,
                camera_label=self._camera_label(),
                paused=self._scheduler.paused,
                random_mode=self._scheduler.random_mode,
                elapsed=self._stats.duration,
                toast=self._toast if toast_remaining > 0 else "",
                toast_remaining=toast_remaining,
            ),
        )
        return frame

    def _camera_label(self) -> str:
        """Short status word for the HUD camera indicator."""
        state = self._source.state
        if state is CameraState.LIVE:
            return "LIVE"
        if state is CameraState.RECONNECTING:
            return "RECONNECTING"
        if state is CameraState.CONNECTING:
            return "CONNECTING"
        return "NO SIGNAL"

    def _placeholder_frame(self) -> Frame:
        """Build a holding screen shown before the first frame arrives."""
        width, height = self._config.camera.resolution.as_tuple
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        # Subtle vertical gradient so it does not look like a crash.
        ramp = np.linspace(28, 6, height, dtype=np.uint8)
        frame[:] = ramp[:, np.newaxis, np.newaxis]

        draw_tracked_text(
            frame, "OMNIVISION", (width // 2, height // 2 - 10),
            scale=1.1, color=WHITE, thickness=2, tracking=8, center=True,
        )
        draw_text(
            frame,
            f"Waiting for camera ({self._camera_label().lower()})...",
            (width // 2, height // 2 + 30),
            scale=0.6, color=(170, 170, 170), center=True,
        )
        return frame

    def _log_fps_periodically(self) -> None:
        """Emit an FPS sample at the configured interval."""
        interval = self._config.logging.fps_log_interval
        if interval <= 0:
            return
        now = time.perf_counter()
        if now - self._last_fps_log < interval:
            return
        self._last_fps_log = now

        current = self._scheduler.current if self._scheduler else None
        if current is not None:
            logger.info(
                "FPS %.1f | dimension '%s' avg %.1fms peak %.1fms | dropped %d",
                self._fps.fps,
                current.slug,
                current.stats.average_ms,
                current.stats.peak_ms,
                self._stats.dropped,
            )
        else:  # pragma: no cover - scheduler always exists in the loop
            logger.info("FPS %.1f", self._fps.fps)

    # ------------------------------------------------------------------ #
    # Input
    # ------------------------------------------------------------------ #

    def _handle_command(self, command: Key) -> None:
        """Apply a user command."""
        assert self._scheduler is not None

        if command is Key.QUIT:
            logger.info("Exit requested")
            self._running = False

        elif command is Key.NEXT:
            # The scheduler owns the switch tally; _sync_switch_count picks it up.
            self._scheduler.advance()

        elif command is Key.PREVIOUS:
            self._scheduler.go_back()
            self._show_toast(f"< {self._scheduler.current.name}")

        elif command is Key.PAUSE:
            paused = self._scheduler.toggle_pause()
            self._show_toast("Paused" if paused else "Resumed")

        elif command is Key.RANDOM:
            self._scheduler.set_random_mode(True)
            self._show_toast("Random mode")

        elif command is Key.SEQUENTIAL:
            self._scheduler.set_random_mode(False)
            self._show_toast("Sequential loop")

        elif command is Key.FULLSCREEN:
            fullscreen = self._window.toggle_fullscreen()
            self._show_toast("Fullscreen" if fullscreen else "Windowed")

        elif command is Key.TOGGLE_UI:
            self._show_ui = not self._show_ui
            logger.debug("HUD %s", "shown" if self._show_ui else "hidden")

        elif command is Key.SCREENSHOT:
            self._save_screenshot()

        elif command is Key.SPEED_UP:
            new_dur = self._scheduler.adjust_speed(-0.3)
            self._show_toast(f"SPEED: FASTER ({new_dur:.1f}s)")

        elif command is Key.SPEED_DOWN:
            new_dur = self._scheduler.adjust_speed(0.4)
            self._show_toast(f"SPEED: SLOWER ({new_dur:.1f}s)")

        elif command is Key.SPEED_RESET:
            new_dur = self._scheduler.adjust_speed(1.2 - self._scheduler.dimension_duration)
            self._show_toast(f"SPEED: RESET ({new_dur:.1f}s)")

    def _show_toast(self, message: str, *, duration: float = 1.6) -> None:
        """Display a transient HUD message."""
        self._toast = message
        self._toast_until = time.perf_counter() + duration

    def _save_screenshot(self) -> None:
        """Write the current frame to the screenshots directory."""
        frame = getattr(self._window, "last_frame", None) or self._last_good
        if frame is None:
            return

        directory = self._config.resolve("screenshots")
        try:
            directory.mkdir(parents=True, exist_ok=True)
            slug = self._scheduler.current.slug if self._scheduler else "frame"
            path = directory / f"omnivision_{slug}_{int(time.time())}.png"
            cv2.imwrite(str(path), frame)
            logger.info("Screenshot saved to %s", path)
            self._show_toast("Screenshot saved")
        except Exception as exc:
            logger.error("Could not save screenshot: %s", exc)

    # ------------------------------------------------------------------ #
    # Shutdown
    # ------------------------------------------------------------------ #

    def _shutdown(self) -> None:
        """Release everything this app owns, in reverse order of creation."""
        self._running = False

        if self._scheduler is not None:
            self._log_dimension_report()
            self._scheduler.release()

        if self._owns_window:
            self._window.close()
        if self._owns_source:
            self._source.release()
        if self._owns_models:
            self._models.release()

    def _log_dimension_report(self) -> None:
        """Log per-dimension timings, and warn about any that self-disabled."""
        assert self._scheduler is not None
        budget = self._config.performance.frame_budget_ms

        for dimension in self._scheduler.dimensions:
            stats = dimension.stats
            if stats.frames == 0 and stats.errors == 0:
                continue
            if stats.disabled:
                logger.warning(
                    "Dimension '%s' was disabled: %s",
                    dimension.slug,
                    stats.disabled_reason,
                )
            elif stats.average_ms > budget:
                logger.warning(
                    "Dimension '%s' averaged %.1fms, over the %.0fms budget",
                    dimension.slug,
                    stats.average_ms,
                    budget,
                )
            else:
                logger.debug(
                    "Dimension '%s': %d frames, avg %.1fms, peak %.1fms, %d errors",
                    dimension.slug,
                    stats.frames,
                    stats.average_ms,
                    stats.peak_ms,
                    stats.errors,
                )

    def stop(self) -> None:
        """Request a graceful shutdown from another thread or a signal handler."""
        logger.debug("Stop requested")
        self._running = False
