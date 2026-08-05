"""Output window management and keyboard input.

Wraps the OpenCV HighGUI window: fullscreen toggling, frame presentation and
key polling. Keeping it behind :class:`DisplayWindow` means the application
loop never touches ``cv2.imshow`` directly, which is what will allow a different
backend (a Qt widget, a web stream, a VR compositor) to be substituted later.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from types import TracebackType

import cv2

from omnivision.config.settings import DisplayConfig
from omnivision.utils.logger import get_logger
from omnivision.utils.types import Frame

logger = get_logger(__name__)


class Key(str, Enum):
    """Recognised user commands, decoupled from raw key codes."""

    NONE = "none"
    QUIT = "quit"
    NEXT = "next"
    PREVIOUS = "previous"
    PAUSE = "pause"
    RANDOM = "random"
    SEQUENTIAL = "sequential"
    FULLSCREEN = "fullscreen"
    TOGGLE_UI = "toggle_ui"
    SCREENSHOT = "screenshot"
    SPEED_UP = "speed_up"
    SPEED_DOWN = "speed_down"
    SPEED_RESET = "speed_reset"


#: Key code -> command. Both cases are mapped so Caps Lock does not break input.
_KEY_MAP: dict[int, Key] = {
    27: Key.QUIT,           # Esc
    ord("q"): Key.QUIT,
    ord("Q"): Key.QUIT,
    32: Key.NEXT,           # Space
    ord("n"): Key.NEXT,
    ord("N"): Key.NEXT,
    ord("b"): Key.PREVIOUS,
    ord("B"): Key.PREVIOUS,
    ord("p"): Key.PAUSE,
    ord("P"): Key.PAUSE,
    ord("r"): Key.RANDOM,
    ord("R"): Key.RANDOM,
    ord("l"): Key.SEQUENTIAL,
    ord("L"): Key.SEQUENTIAL,
    ord("f"): Key.FULLSCREEN,
    ord("F"): Key.FULLSCREEN,
    ord("h"): Key.TOGGLE_UI,
    ord("H"): Key.TOGGLE_UI,
    ord("s"): Key.SCREENSHOT,
    ord("S"): Key.SCREENSHOT,
    ord("+"): Key.SPEED_UP,
    ord("="): Key.SPEED_UP,
    ord("-"): Key.SPEED_DOWN,
    ord("_"): Key.SPEED_DOWN,
    ord("0"): Key.SPEED_RESET,
}


@dataclass(slots=True)
class DisplayWindow:
    """An OpenCV output window.

    Args:
        config: Window settings (name, fullscreen).
    """

    config: DisplayConfig
    _created: bool = False
    _fullscreen: bool = False
    _closed: bool = False

    def __post_init__(self) -> None:
        self._fullscreen = self.config.fullscreen

    # ------------------------------------------------------------------ #
    # Lifecycle
    # ------------------------------------------------------------------ #

    def open(self) -> "DisplayWindow":
        """Create the window and apply the initial fullscreen state."""
        if self._created:
            return self

        # WINDOW_NORMAL is required for fullscreen toggling to work at all.
        cv2.namedWindow(self.config.window_name, cv2.WINDOW_NORMAL)
        self._created = True
        self._closed = False

        if self._fullscreen:
            self._apply_fullscreen(True)
        else:
            width, height = 1280, 720
            cv2.resizeWindow(self.config.window_name, width, height)

        logger.info(
            "Display window '%s' opened (fullscreen=%s)",
            self.config.window_name,
            self._fullscreen,
        )
        return self

    def close(self) -> None:
        """Destroy the window. Safe to call more than once."""
        if not self._created:
            return
        try:
            cv2.destroyWindow(self.config.window_name)
            # Several HighGUI backends need extra event-loop iterations before
            # the window actually disappears.
            for _ in range(4):
                cv2.waitKey(1)
        except cv2.error as exc:  # pragma: no cover - backend dependent
            logger.debug("Error closing window: %s", exc)
        self._created = False
        self._closed = True
        logger.debug("Display window closed")

    def __enter__(self) -> "DisplayWindow":
        return self.open()

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    # ------------------------------------------------------------------ #
    # Presentation
    # ------------------------------------------------------------------ #

    def show(self, frame: Frame) -> None:
        """Present *frame* in the window."""
        if not self._created:
            self.open()
        try:
            cv2.imshow(self.config.window_name, frame)
        except cv2.error as exc:  # pragma: no cover - e.g. headless environment
            logger.error("Cannot display frame: %s", exc)
            self._closed = True

    def poll(self, delay_ms: int = 1) -> Key:
        """Pump the event loop and return any pending command.

        Args:
            delay_ms: Milliseconds to wait for a key. Must be at least 1 —
                ``waitKey(0)`` blocks forever, which would freeze the mirror.
        """
        try:
            code = cv2.waitKey(max(1, delay_ms)) & 0xFF
        except cv2.error:  # pragma: no cover
            return Key.NONE

        if code in (255, 0):  # no key pressed
            return Key.NONE
        return _KEY_MAP.get(code, Key.NONE)

    @property
    def closed_by_user(self) -> bool:
        """True if the window was dismissed via its title-bar close button.

        Polled so clicking the X shuts the app down cleanly rather than leaving
        it rendering to a destroyed window.
        """
        if not self._created:
            return self._closed
        try:
            # getWindowProperty returns <1 once the window is gone.
            return cv2.getWindowProperty(self.config.window_name, cv2.WND_PROP_VISIBLE) < 1
        except cv2.error:  # pragma: no cover
            return True

    # ------------------------------------------------------------------ #
    # Fullscreen
    # ------------------------------------------------------------------ #

    @property
    def fullscreen(self) -> bool:
        """Current fullscreen state."""
        return self._fullscreen

    def toggle_fullscreen(self) -> bool:
        """Flip between fullscreen and windowed; returns the new state."""
        self._apply_fullscreen(not self._fullscreen)
        return self._fullscreen

    def _apply_fullscreen(self, enabled: bool) -> None:
        """Set the window's fullscreen property."""
        if not self._created:
            self._fullscreen = enabled
            return
        try:
            cv2.setWindowProperty(
                self.config.window_name,
                cv2.WND_PROP_FULLSCREEN,
                cv2.WINDOW_FULLSCREEN if enabled else cv2.WINDOW_NORMAL,
            )
            if not enabled:
                cv2.resizeWindow(self.config.window_name, 1280, 720)
            self._fullscreen = enabled
            logger.debug("Fullscreen %s", "enabled" if enabled else "disabled")
        except cv2.error as exc:  # pragma: no cover - backend dependent
            logger.warning("Cannot change fullscreen state: %s", exc)


class HeadlessWindow:
    """A no-op window for tests, CI and benchmarking.

    Satisfies the same interface as :class:`DisplayWindow` but never touches
    HighGUI, so the full pipeline can run where no display exists.
    """

    def __init__(self, config: DisplayConfig | None = None) -> None:
        self.config = config or DisplayConfig()
        self.frames_shown = 0
        #: Commands returned by successive :meth:`poll` calls, for scripted tests.
        self.scripted_keys: list[Key] = []
        self._last_frame: Frame | None = None
        self._fullscreen = False

    def open(self) -> "HeadlessWindow":
        return self

    def close(self) -> None:
        return None

    def __enter__(self) -> "HeadlessWindow":
        return self

    def __exit__(self, *exc_info: object) -> None:
        return None

    def show(self, frame: Frame) -> None:
        """Record the frame without displaying it."""
        self.frames_shown += 1
        self._last_frame = frame

    def poll(self, delay_ms: int = 1) -> Key:
        """Return the next scripted command, or ``Key.NONE``.

        Deliberately ignores *delay_ms* and returns immediately. The real window
        paces the render loop inside ``cv2.waitKey``; skipping that here lets
        tests and benchmarks run as fast as the CPU allows, so wall-clock time
        advances much faster than frame count would suggest.
        """
        return self.scripted_keys.pop(0) if self.scripted_keys else Key.NONE

    @property
    def last_frame(self) -> Frame | None:
        """The most recently shown frame, for assertions."""
        return self._last_frame

    @property
    def closed_by_user(self) -> bool:
        return False

    @property
    def fullscreen(self) -> bool:
        return self._fullscreen

    def toggle_fullscreen(self) -> bool:
        self._fullscreen = not self._fullscreen
        return self._fullscreen
