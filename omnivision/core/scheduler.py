"""Dimension scheduling and the display state machine.

The mirror is always in exactly one of three phases:

``ACTIVE``
    Showing a dimension. Advances when the dwell timer expires.
``ANNOUNCING``
    Showing the "Entering... <Dimension>" card over the *outgoing* dimension,
    while the incoming one is already being rendered off-screen.
``TRANSITIONING``
    Cross-blending the outgoing and incoming dimensions.

Splitting announcement from transition is what makes the sequence read as
intentional: the card tells you where you are going, then the transition takes
you there. Announcing over the outgoing frame (rather than a black screen) keeps
the mirror feeling continuous.

The scheduler holds no OpenCV or camera state — it decides *what* should be
shown, and :class:`~omnivision.core.app.OmniVisionApp` does the rendering. That
separation keeps the timing logic unit-testable without a camera or display.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from enum import Enum
from typing import Sequence

from omnivision.dimensions.base import Dimension
from omnivision.transitions.base import Transition
from omnivision.transitions.registry import TransitionRegistry
from omnivision.utils.logger import get_logger
from omnivision.utils.timing import Stopwatch

logger = get_logger(__name__)


class Phase(str, Enum):
    """Which part of the cycle the mirror is in."""

    ACTIVE = "active"
    ANNOUNCING = "announcing"
    TRANSITIONING = "transitioning"


@dataclass(slots=True)
class ScheduleState:
    """A snapshot of what the renderer should draw this frame."""

    phase: Phase
    #: The dimension currently being displayed (outgoing during a switch).
    current: Dimension
    #: The dimension being switched to; ``None`` outside a switch.
    incoming: Dimension | None = None
    #: Transition to apply; ``None`` outside ``TRANSITIONING``.
    transition: Transition | None = None
    #: Position through the current phase, in ``[0, 1]``.
    phase_progress: float = 0.0
    #: Seconds until the current dimension's dwell time expires.
    remaining: float = 0.0
    #: Index of :attr:`current` in the rotation, for the HUD.
    index: int = 0


class Scheduler:
    """Cycles through dimensions on a timer, with announcements and transitions.

    Args:
        dimensions: The rotation. Must be non-empty.
        transitions: Registry used to pick transitions.
        dimension_duration: Seconds to dwell in each dimension.
        announce_duration: Seconds to show the announcement card. 0 skips it.
        transition_duration: Seconds each transition lasts.
        transition_pool: Candidate transition slugs; empty means all.
        random_transitions: Shuffle transitions rather than cycling.
        random_dimensions: Start in random dimension order.
        start_index: Index of the first dimension to show.
        rng: Random source, injectable for deterministic tests.
    """

    def __init__(
        self,
        dimensions: Sequence[Dimension],
        transitions: TransitionRegistry,
        *,
        dimension_duration: float = 30.0,
        announce_duration: float = 2.0,
        transition_duration: float = 1.5,
        transition_pool: Sequence[str] = (),
        random_transitions: bool = True,
        random_dimensions: bool = False,
        start_index: int = 0,
        rng: random.Random | None = None,
    ) -> None:
        if not dimensions:
            raise ValueError("Scheduler requires at least one dimension")

        self._dimensions = list(dimensions)
        self._transitions = transitions
        # Floors are low enough to keep fast-forward testing usable while still
        # preventing a zero or negative duration from spinning the state machine.
        self._dimension_duration = max(0.05, dimension_duration)
        self._announce_duration = max(0.0, announce_duration)
        self._transition_duration = max(0.05, transition_duration)
        self._transition_pool = transitions.resolve_pool(transition_pool)
        self._random_transitions = random_transitions
        self._random_dimensions = random_dimensions
        self._rng = rng or random.Random()

        self._index = start_index % len(self._dimensions)
        #: History of recent indices, so random mode does not repeat immediately.
        self._recent: list[int] = [self._index]
        self._next_index = self._pick_next_index()
        self._phase = Phase.ACTIVE
        self._clock = Stopwatch()
        self._transition: Transition | None = None

        #: Total completed dimension switches, for session reporting.
        self._switch_count = 0

        self._dimensions[self._index].activate()
        logger.info(
            "Scheduler started on '%s' (%d dimensions, %.1fs each)",
            self.current.slug,
            len(self._dimensions),
            self._dimension_duration,
        )

    # ------------------------------------------------------------------ #
    # Introspection
    # ------------------------------------------------------------------ #

    @property
    def current(self) -> Dimension:
        """The dimension currently displayed."""
        return self._dimensions[self._index]

    @property
    def incoming(self) -> Dimension | None:
        """The dimension being switched to, if a switch is underway."""
        if self._phase is Phase.ACTIVE:
            return None
        return self._dimensions[self._next_index]

    @property
    def index(self) -> int:
        """Index of the current dimension."""
        return self._index

    @property
    def count(self) -> int:
        """Number of dimensions in the rotation."""
        return len(self._dimensions)

    @property
    def phase(self) -> Phase:
        """Current cycle phase."""
        return self._phase

    @property
    def paused(self) -> bool:
        """True when the dwell timer is frozen."""
        return self._clock.paused

    @property
    def random_mode(self) -> bool:
        """True when dimensions are chosen at random."""
        return self._random_dimensions

    @property
    def dimension_duration(self) -> float:
        """Configured dwell time in seconds."""
        return self._dimension_duration

    def adjust_speed(self, delta: float) -> float:
        """Adjust the base dimension dwell duration by delta seconds (clamped in [0.1, 15.0])."""
        new_dur = round(max(0.1, min(15.0, self._dimension_duration + delta)), 2)
        self._dimension_duration = new_dur
        logger.info("Dimension duration set to %.2fs", new_dur)
        return new_dur

    @property
    def switch_count(self) -> int:
        """Dimension switches completed since start, automatic or manual."""
        return self._switch_count

    @property
    def dimensions(self) -> tuple[Dimension, ...]:
        """The rotation, in order."""
        return tuple(self._dimensions)

    # ------------------------------------------------------------------ #
    # Frame-by-frame update
    # ------------------------------------------------------------------ #

    @property
    def current_duration(self) -> float:
        """Effective dwell duration for the currently active dimension."""
        if self.current.meta.custom_duration is not None:
            return self.current.meta.custom_duration
        return self._dimension_duration

    def update(self) -> ScheduleState:
        """Advance the state machine and report what to draw.

        Called once per frame, before rendering.
        """
        elapsed = self._clock.elapsed

        if self._phase is Phase.ACTIVE:
            if elapsed >= self.current_duration:
                self._begin_switch()
            return self._snapshot(elapsed)

        if self._phase is Phase.ANNOUNCING:
            if elapsed >= self._announce_duration:
                self._begin_transition()
            return self._snapshot(self._clock.elapsed)

        # TRANSITIONING
        if elapsed >= self._transition_duration:
            self._complete_switch()
        return self._snapshot(self._clock.elapsed)

    def _snapshot(self, elapsed: float) -> ScheduleState:
        """Build the state object for the current instant."""
        if self._phase is Phase.ACTIVE:
            dur = self.current_duration
            progress = min(1.0, elapsed / dur)
            remaining = max(0.0, dur - elapsed)
        elif self._phase is Phase.ANNOUNCING:
            progress = (
                min(1.0, elapsed / self._announce_duration)
                if self._announce_duration > 0
                else 1.0
            )
            remaining = 0.0
        else:
            progress = min(1.0, elapsed / self._transition_duration)
            remaining = 0.0

        return ScheduleState(
            phase=self._phase,
            current=self.current,
            incoming=self.incoming,
            transition=self._transition,
            phase_progress=progress,
            remaining=remaining,
            index=self._index,
        )

    # ------------------------------------------------------------------ #
    # Phase transitions
    # ------------------------------------------------------------------ #

    def _begin_switch(self) -> None:
        """Leave ACTIVE: start announcing, or go straight to transitioning."""
        self._next_index = self._pick_next_index()
        incoming = self._dimensions[self._next_index]
        # Activate now so the incoming dimension's animation clock is already
        # running when it first appears mid-transition.
        incoming.activate()

        if self._announce_duration > 0:
            self._phase = Phase.ANNOUNCING
            self._clock.reset()
            logger.info(
                "Announcing '%s' -> '%s'", self.current.slug, incoming.slug
            )
        else:
            self._begin_transition()

    def _begin_transition(self) -> None:
        """Enter TRANSITIONING and choose the transition to play."""
        self._phase = Phase.TRANSITIONING
        self._clock.reset()
        self._transition = self._transitions.next_transition(
            self._transition_pool,
            random_order=self._random_transitions,
            rng=self._rng,
        )
        logger.debug(
            "Transition '%s' begins",
            self._transition.slug if self._transition else "none",
        )

    def _complete_switch(self) -> None:
        """Finish the switch: the incoming dimension becomes current."""
        outgoing = self.current
        outgoing.deactivate()

        self._index = self._next_index
        self._phase = Phase.ACTIVE
        self._transition = None
        self._clock.reset()
        self._switch_count += 1

        self._remember(self._index)
        logger.info(
            "Now showing '%s' (%d/%d)",
            self.current.slug,
            self._index + 1,
            len(self._dimensions),
        )

    # ------------------------------------------------------------------ #
    # Commands
    # ------------------------------------------------------------------ #

    def advance(self, *, immediate: bool = False) -> None:
        """Skip to the next dimension.

        Args:
            immediate: Switch with no announcement or transition. Used when the
                user is pressing Space repeatedly and wants responsiveness.
        """
        if immediate:
            self._next_index = self._pick_next_index()
            self._dimensions[self._next_index].activate()
            self._complete_switch()
            return

        if self._phase is Phase.ACTIVE:
            self._begin_switch()
        elif self._phase is Phase.ANNOUNCING:
            # Second press during the card: cut straight to the transition.
            self._begin_transition()
        else:
            # Pressed mid-transition: land on the incoming dimension now.
            self._complete_switch()

    def go_back(self) -> None:
        """Jump to the previous dimension in the rotation, without ceremony."""
        self._next_index = (self._index - 1) % len(self._dimensions)
        self._dimensions[self._next_index].activate()
        self._complete_switch()

    def jump_to(self, slug: str) -> bool:
        """Switch directly to a dimension by slug.

        Returns:
            True if the slug was found.
        """
        for position, dimension in enumerate(self._dimensions):
            if dimension.slug == slug:
                self._next_index = position
                dimension.activate()
                self._complete_switch()
                return True
        logger.warning("Cannot jump to unknown dimension '%s'", slug)
        return False

    def toggle_pause(self) -> bool:
        """Freeze or resume the dwell timer; returns the new paused state."""
        paused = self._clock.toggle()
        logger.info("Scheduler %s", "paused" if paused else "resumed")
        return paused

    def set_random_mode(self, enabled: bool) -> None:
        """Switch between random and sequential dimension order."""
        if self._random_dimensions == enabled:
            return
        self._random_dimensions = enabled
        # Recompute the upcoming index under the new policy.
        self._next_index = self._pick_next_index()
        logger.info("Dimension order: %s", "random" if enabled else "sequential")

    # ------------------------------------------------------------------ #
    # Selection
    # ------------------------------------------------------------------ #

    def _pick_next_index(self) -> int:
        """Choose the next dimension index, skipping disabled ones."""
        available = [
            position
            for position, dimension in enumerate(self._dimensions)
            if dimension.enabled
        ]
        if not available:
            # Everything self-disabled; keep showing the current one (which will
            # pass frames through untouched) rather than crashing.
            logger.error("All dimensions are disabled; staying on the current one")
            return self._index

        if not self._random_dimensions:
            # Next enabled index, wrapping around.
            for offset in range(1, len(self._dimensions) + 1):
                candidate = (self._index + offset) % len(self._dimensions)
                if self._dimensions[candidate].enabled:
                    return candidate
            return self._index

        # Random mode: avoid anything shown recently so variety is perceptible.
        history = min(len(available) - 1, max(1, len(available) // 3))
        recent = set(self._recent[-history:]) if history else set()
        candidates = [position for position in available if position not in recent]
        return self._rng.choice(candidates or available)

    def _remember(self, index: int) -> None:
        """Record *index* in the recency history used by random mode."""
        self._recent.append(index)
        # Bound the history so it cannot grow without limit over a long session.
        limit = max(4, len(self._dimensions) // 2)
        if len(self._recent) > limit:
            del self._recent[:-limit]

    # ------------------------------------------------------------------ #
    # Shutdown
    # ------------------------------------------------------------------ #

    def release(self) -> None:
        """Deactivate every dimension."""
        for dimension in self._dimensions:
            try:
                dimension.deactivate()
            except Exception as exc:  # pragma: no cover
                logger.debug("Deactivating '%s' raised: %s", dimension.slug, exc)
