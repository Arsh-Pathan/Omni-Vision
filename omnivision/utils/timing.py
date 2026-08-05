"""Frame-rate measurement and timing helpers."""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from types import TracebackType
from typing import Deque


@dataclass(slots=True)
class FpsMeter:
    """Rolling-average frame-rate counter.

    Averaging over a window rather than the last delta keeps the HUD number
    readable; a single slow frame would otherwise make it jump around.

    Args:
        window: Number of recent frame intervals to average.
    """

    window: int = 30
    _intervals: Deque[float] = field(default_factory=deque, init=False, repr=False)
    _last_tick: float | None = field(default=None, init=False, repr=False)
    _frame_count: int = field(default=0, init=False)
    _started_at: float = field(default_factory=time.perf_counter, init=False)

    def __post_init__(self) -> None:
        self._intervals = deque(maxlen=max(1, self.window))

    def tick(self) -> float:
        """Record a frame boundary and return the smoothed FPS."""
        now = time.perf_counter()
        if self._last_tick is not None:
            delta = now - self._last_tick
            if delta > 0:
                self._intervals.append(delta)
        self._last_tick = now
        self._frame_count += 1
        return self.fps

    @property
    def fps(self) -> float:
        """Smoothed frames per second; 0.0 until two frames have been seen."""
        if not self._intervals:
            return 0.0
        mean_interval = sum(self._intervals) / len(self._intervals)
        return 1.0 / mean_interval if mean_interval > 0 else 0.0

    @property
    def frame_time_ms(self) -> float:
        """Average milliseconds per frame over the window."""
        if not self._intervals:
            return 0.0
        return 1000.0 * sum(self._intervals) / len(self._intervals)

    @property
    def frame_count(self) -> int:
        """Total frames counted since construction or the last :meth:`reset`."""
        return self._frame_count

    @property
    def elapsed(self) -> float:
        """Seconds since construction or the last :meth:`reset`."""
        return time.perf_counter() - self._started_at

    @property
    def average_fps(self) -> float:
        """Lifetime average FPS, unaffected by the smoothing window."""
        elapsed = self.elapsed
        return self._frame_count / elapsed if elapsed > 0 else 0.0

    def reset(self) -> None:
        """Clear all accumulated samples."""
        self._intervals.clear()
        self._last_tick = None
        self._frame_count = 0
        self._started_at = time.perf_counter()


@dataclass(slots=True)
class Stopwatch:
    """Monotonic elapsed-time tracker with pause support.

    Used for the dimension dwell timer, which must freeze when the user
    pauses the mirror.
    """

    _origin: float = field(default_factory=time.perf_counter, init=False)
    _paused_at: float | None = field(default=None, init=False)

    def reset(self) -> None:
        """Restart from zero, preserving the paused state."""
        was_paused = self.paused
        self._origin = time.perf_counter()
        self._paused_at = self._origin if was_paused else None

    @property
    def elapsed(self) -> float:
        """Seconds of unpaused time since the last reset."""
        end = self._paused_at if self._paused_at is not None else time.perf_counter()
        return end - self._origin

    @property
    def paused(self) -> bool:
        return self._paused_at is not None

    def pause(self) -> None:
        """Freeze the clock; a no-op when already paused."""
        if self._paused_at is None:
            self._paused_at = time.perf_counter()

    def resume(self) -> None:
        """Unfreeze the clock, discarding the time spent paused."""
        if self._paused_at is not None:
            self._origin += time.perf_counter() - self._paused_at
            self._paused_at = None

    def toggle(self) -> bool:
        """Flip between paused and running; returns the new paused state."""
        if self.paused:
            self.resume()
        else:
            self.pause()
        return self.paused

    def remaining(self, duration: float) -> float:
        """Seconds left of *duration*, clamped at zero."""
        return max(0.0, duration - self.elapsed)

    def expired(self, duration: float) -> bool:
        """True once :attr:`elapsed` reaches *duration*."""
        return self.elapsed >= duration


class Timer:
    """Context manager measuring a block's wall-clock duration.

    Example:
        >>> with Timer() as t:
        ...     pass
        >>> t.elapsed_ms >= 0
        True
    """

    __slots__ = ("_start", "_end")

    def __init__(self) -> None:
        self._start = 0.0
        self._end: float | None = None

    def __enter__(self) -> "Timer":
        self._start = time.perf_counter()
        self._end = None
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self._end = time.perf_counter()

    @property
    def elapsed(self) -> float:
        """Seconds elapsed; live while the block is still running."""
        end = self._end if self._end is not None else time.perf_counter()
        return end - self._start

    @property
    def elapsed_ms(self) -> float:
        """Milliseconds elapsed."""
        return self.elapsed * 1000.0
