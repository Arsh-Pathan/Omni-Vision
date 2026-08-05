"""The Transition contract.

A transition blends the outgoing dimension into the incoming one over 1-2
seconds. Like dimensions, transitions are auto-discovered: one new file in
:mod:`omnivision.transitions` is all it takes to add one.

Every transition is a pure function of ``(before, after, progress)``. Holding no
frame-to-frame state means a transition can be restarted, previewed, or unit
tested at any progress value, and there is no risk of one leaking state into the
next switch.
"""

from __future__ import annotations

import abc
from dataclasses import dataclass
from enum import Enum

import numpy as np

from omnivision.utils.image import match_size
from omnivision.utils.logger import get_logger
from omnivision.utils.types import Frame

logger = get_logger(__name__)


class Easing(str, Enum):
    """Named easing curves applied to raw linear progress."""

    LINEAR = "linear"
    EASE_IN = "ease_in"
    EASE_OUT = "ease_out"
    EASE_IN_OUT = "ease_in_out"
    #: Fast start, long tail — good for flashes that should decay slowly.
    EXPO_OUT = "expo_out"


def ease(progress: float, curve: Easing = Easing.EASE_IN_OUT) -> float:
    """Apply an easing *curve* to linear *progress* in ``[0, 1]``.

    Linear motion looks mechanical; easing is what makes a transition feel
    cinematic rather than like a slider being dragged.
    """
    t = float(np.clip(progress, 0.0, 1.0))
    if curve is Easing.LINEAR:
        return t
    if curve is Easing.EASE_IN:
        return t * t
    if curve is Easing.EASE_OUT:
        return 1.0 - (1.0 - t) ** 2
    if curve is Easing.EXPO_OUT:
        return 1.0 - float(np.exp(-5.0 * t))
    # EASE_IN_OUT: smoothstep.
    return t * t * (3.0 - 2.0 * t)


@dataclass(frozen=True, slots=True)
class TransitionMeta:
    """Static description of a transition."""

    #: Stable identifier used in config.
    slug: str
    #: Display name for logs.
    name: str
    description: str = ""
    #: Suggested duration in seconds; the config value normally wins.
    preferred_duration: float = 1.5
    #: Fraction of the frame this renders at, in ``(0, 1]``. Transitions are
    #: brief and busy, so reduced resolution is rarely noticeable.
    work_scale: float = 1.0

    def __post_init__(self) -> None:
        if not self.slug or not self.slug.replace("_", "").isalnum():
            raise ValueError(f"transition slug must be alphanumeric, got {self.slug!r}")
        if not 0.1 <= self.work_scale <= 1.0:
            raise ValueError(f"work_scale must be in [0.1, 1.0], got {self.work_scale}")


class Transition(abc.ABC):
    """Base class for a cinematic transition.

    Subclasses define :attr:`meta` and implement :meth:`blend`::

        class MyWipe(Transition):
            meta = TransitionMeta(slug="my_wipe", name="My Wipe")

            def blend(self, before, after, progress):
                return before if progress < 0.5 else after
    """

    #: Static metadata. Every concrete subclass must override this.
    meta: TransitionMeta

    def __init__(self) -> None:
        if not hasattr(self, "meta"):
            raise TypeError(
                f"{type(self).__name__} must define a class-level 'meta' attribute"
            )

    @property
    def slug(self) -> str:
        return self.meta.slug

    @property
    def name(self) -> str:
        return self.meta.name

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"<{type(self).__name__} slug={self.slug!r}>"

    @abc.abstractmethod
    def blend(self, before: Frame, after: Frame, progress: float) -> Frame:
        """Combine the two frames at a given point in the transition.

        Args:
            before: Frame from the outgoing dimension.
            after: Frame from the incoming dimension, guaranteed to match
                ``before``'s size.
            progress: Position through the transition in ``[0, 1]``. Must return
                something very close to ``before`` at 0 and ``after`` at 1, or
                the switch will visibly pop.

        Returns:
            The blended frame.
        """

    def apply(self, before: Frame, after: Frame, progress: float) -> Frame:
        """Run :meth:`blend` with scaling, size alignment and error containment.

        Called by the pipeline. Never raises: on failure it falls back to a plain
        cross-fade so a broken transition cannot interrupt the experience.
        Honours :attr:`TransitionMeta.work_scale`, rendering at reduced size and
        upscaling the result.
        """
        import cv2

        aligned = match_size(after, before)
        clamped = float(np.clip(progress, 0.0, 1.0))

        scale = self.meta.work_scale
        work_before, work_after = before, aligned
        if scale < 1.0:
            height, width = before.shape[:2]
            size = (max(1, int(width * scale)), max(1, int(height * scale)))
            work_before = cv2.resize(before, size, interpolation=cv2.INTER_AREA)
            work_after = cv2.resize(aligned, size, interpolation=cv2.INTER_AREA)

        try:
            result = self.blend(work_before, work_after, clamped)
        except Exception as exc:
            logger.error(
                "Transition '%s' failed at progress %.2f: %s",
                self.slug,
                clamped,
                exc,
                exc_info=True,
            )
            return _crossfade(before, aligned, clamped)

        if result is None:
            logger.error("Transition '%s' returned None", self.slug)
            return _crossfade(before, aligned, clamped)
        return match_size(result, before)

    def on_start(self) -> None:
        """Called once when the transition begins. Reset any scratch state."""


def _crossfade(before: Frame, after: Frame, progress: float) -> Frame:
    """Plain linear cross-fade, used as the universal fallback."""
    import cv2

    if progress <= 0.0:
        return before
    if progress >= 1.0:
        return after
    return cv2.addWeighted(before, 1.0 - progress, after, progress, 0.0)
