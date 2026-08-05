"""The Dimension contract.

A dimension is one alternate reality the mirror can show. Subclasses implement
:meth:`Dimension.render` and declare metadata; everything operational — timing,
downscaling, error isolation, per-frame animation clock — is handled here so a
new dimension file stays a short, declarative recipe.

Key design points:

* **``render`` is the only required method.** The public entry point is
  :meth:`process`, which wraps ``render`` with scaling and error handling. A
  dimension never has to think about either.
* **``work_scale`` bounds cost.** Several OpenCV photo filters cost 100 ms+ at
  720p. Declaring ``work_scale = 0.5`` makes the base class run ``render`` on a
  half-size frame and upscale the result, cutting the cost ~4x. The visual
  difference is small because these filters are smoothing operations anyway.
* **Failures are contained.** An exception in ``render`` is caught, counted, and
  the untouched frame is returned. After ``max_dimension_errors`` consecutive
  failures the dimension disables itself and the scheduler skips it.
"""

from __future__ import annotations

import abc
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Mapping

import cv2

from omnivision.utils.image import ensure_bgr
from omnivision.utils.logger import get_logger
from omnivision.utils.types import Frame

logger = get_logger(__name__)


class DimensionCategory(str, Enum):
    """Grouping used for logging and future UI filtering."""

    REALITY = "reality"
    PAINTERLY = "painterly"
    ILLUSTRATION = "illustration"
    RETRO = "retro"
    DIGITAL = "digital"
    GEOMETRIC = "geometric"
    VISION = "vision"
    SURREAL = "surreal"
    MATERIAL = "material"


@dataclass(frozen=True, slots=True)
class DimensionMeta:
    """Static description of a dimension.

    Args:
        slug: Stable identifier used in config and hotkeys. Must be unique.
        name: Display name shown on the announcement card.
        description: One-line summary for the README and logs.
        category: Grouping for organisation.
        work_scale: Fraction of the frame size ``render`` receives, in
            ``(0, 1]``. Values below 1 trade a little sharpness for speed.
        requires_models: Model names this dimension would like. Absence is not
            fatal — the dimension must still work without them.
        tags: Free-form labels for future filtering.
    """

    slug: str
    name: str
    description: str = ""
    category: DimensionCategory = DimensionCategory.REALITY
    work_scale: float = 1.0
    requires_models: tuple[str, ...] = ()
    tags: tuple[str, ...] = ()
    custom_duration: float | None = None

    def __post_init__(self) -> None:
        if not self.slug or not self.slug.replace("_", "").isalnum():
            raise ValueError(
                f"dimension slug must be alphanumeric/underscore, got {self.slug!r}"
            )
        if not 0.1 <= self.work_scale <= 1.0:
            raise ValueError(
                f"work_scale must be in [0.1, 1.0], got {self.work_scale}"
            )


@dataclass(slots=True)
class DimensionStats:
    """Runtime metrics for one dimension."""

    frames: int = 0
    total_ms: float = 0.0
    peak_ms: float = 0.0
    errors: int = 0
    consecutive_errors: int = 0
    disabled: bool = False
    disabled_reason: str = ""

    @property
    def average_ms(self) -> float:
        """Mean milliseconds per processed frame."""
        return self.total_ms / self.frames if self.frames else 0.0


class Dimension(abc.ABC):
    """Base class for every dimension.

    Subclasses must define a class-level :attr:`meta` and implement
    :meth:`render`. A minimal example::

        class MyDimension(Dimension):
            meta = DimensionMeta(
                slug="my_dimension",
                name="My Dimension",
                category=DimensionCategory.DIGITAL,
            )

            def render(self, frame: Frame, elapsed: float) -> Frame:
                return cv2.bitwise_not(frame)

    Dropping that file into ``omnivision/dimensions/`` is all that is required;
    the registry discovers it automatically.
    """

    #: Static metadata. Every concrete subclass must override this.
    meta: DimensionMeta

    def __init__(
        self,
        *,
        options: Mapping[str, Any] | None = None,
        models: Any | None = None,
        max_errors: int = 3,
    ) -> None:
        """
        Args:
            options: Per-dimension overrides from ``dimensions.options`` in the
                config file, forwarded to :meth:`configure`.
            models: The :class:`~omnivision.models.manager.ModelManager`, or
                ``None``. Injected rather than imported so dimensions stay
                testable and decoupled from model loading.
            max_errors: Consecutive failures tolerated before self-disabling.
        """
        if not hasattr(self, "meta"):
            raise TypeError(
                f"{type(self).__name__} must define a class-level 'meta' attribute"
            )
        self._models = models
        self._max_errors = max(1, max_errors)
        self._stats = DimensionStats()
        #: Wall-clock instant the dimension was last activated, for `elapsed`.
        self._activated_at = time.perf_counter()
        self._options: dict[str, Any] = dict(options or {})

        if self._options:
            try:
                self.configure(self._options)
            except Exception as exc:
                logger.error(
                    "Dimension '%s' rejected options %s: %s",
                    self.slug,
                    self._options,
                    exc,
                )

    # ------------------------------------------------------------------ #
    # Identity
    # ------------------------------------------------------------------ #

    @property
    def slug(self) -> str:
        """Stable identifier."""
        return self.meta.slug

    @property
    def name(self) -> str:
        """Display name."""
        return self.meta.name

    @property
    def stats(self) -> DimensionStats:
        """Live performance and error metrics."""
        return self._stats

    @property
    def enabled(self) -> bool:
        """False once the dimension has disabled itself after repeated errors."""
        return not self._stats.disabled

    @property
    def options(self) -> Mapping[str, Any]:
        """The options this dimension was configured with."""
        return dict(self._options)

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"<{type(self).__name__} slug={self.slug!r}>"

    # ------------------------------------------------------------------ #
    # Subclass hooks
    # ------------------------------------------------------------------ #

    @abc.abstractmethod
    def render(self, frame: Frame, elapsed: float) -> Frame:
        """Transform *frame* into this dimension's reality.

        Args:
            frame: BGR ``uint8`` frame. Already downscaled when
                :attr:`DimensionMeta.work_scale` is below 1, so implementations
                should never assume a specific resolution and must derive any
                pixel-unit parameters from ``frame.shape``.
            elapsed: Seconds since this dimension became active. Use it to drive
                animation; never call ``time`` directly, so behaviour stays
                reproducible in tests.

        Returns:
            The transformed frame. May differ in size from the input; the base
            class rescales as needed.
        """

    def configure(self, options: Mapping[str, Any]) -> None:
        """Apply config-file overrides.

        Override to accept tuning parameters. Raise ``ValueError`` for invalid
        values — the base class logs and continues with defaults rather than
        letting a typo take the app down.
        """

    def on_enter(self) -> None:
        """Called when this dimension becomes active.

        Reset any per-activation state here. The animation clock is reset
        automatically.
        """

    def on_exit(self) -> None:
        """Called when this dimension stops being active. Release scratch buffers."""

    # ------------------------------------------------------------------ #
    # Runtime
    # ------------------------------------------------------------------ #

    def activate(self) -> None:
        """Mark the dimension active and restart its animation clock."""
        self._activated_at = time.perf_counter()
        try:
            self.on_enter()
        except Exception as exc:
            logger.error("Dimension '%s' on_enter failed: %s", self.slug, exc)

    def deactivate(self) -> None:
        """Mark the dimension inactive."""
        try:
            self.on_exit()
        except Exception as exc:
            logger.error("Dimension '%s' on_exit failed: %s", self.slug, exc)

    def process(self, frame: Frame, *, elapsed: float | None = None) -> Frame:
        """Run :meth:`render` with scaling, timing and error containment.

        This is what the pipeline calls. It never raises and never returns
        ``None``: on failure the input frame is passed through unchanged, so a
        broken dimension degrades to "no effect" instead of a crash.

        Args:
            frame: Full-resolution BGR frame.
            elapsed: Override the animation clock, for deterministic tests.

        Returns:
            A frame the same size as the input.
        """
        if self._stats.disabled:
            return frame

        source = ensure_bgr(frame)
        height, width = source.shape[:2]
        clock = (
            elapsed
            if elapsed is not None
            else time.perf_counter() - self._activated_at
        )

        scale = self.meta.work_scale
        work = source
        if scale < 1.0:
            work = cv2.resize(
                source,
                (max(1, int(width * scale)), max(1, int(height * scale))),
                interpolation=cv2.INTER_AREA,
            )

        started = time.perf_counter()
        try:
            result = self.render(work, clock)
        except Exception as exc:
            self._record_error(exc)
            return frame

        duration_ms = (time.perf_counter() - started) * 1000.0

        if result is None:
            self._record_error(RuntimeError("render() returned None"))
            return frame

        try:
            result = ensure_bgr(result)
            if result.shape[:2] != (height, width):
                result = cv2.resize(
                    result, (width, height), interpolation=cv2.INTER_LINEAR
                )
        except Exception as exc:
            self._record_error(exc)
            return frame

        self._stats.frames += 1
        self._stats.total_ms += duration_ms
        self._stats.peak_ms = max(self._stats.peak_ms, duration_ms)
        self._stats.consecutive_errors = 0
        return result

    def _record_error(self, exc: BaseException) -> None:
        """Count a failure and disable the dimension if it keeps happening."""
        self._stats.errors += 1
        self._stats.consecutive_errors += 1

        logger.error(
            "Dimension '%s' failed (%d consecutive): %s",
            self.slug,
            self._stats.consecutive_errors,
            exc,
            # Only the first failure gets a traceback; repeats would flood the log.
            exc_info=self._stats.consecutive_errors == 1,
        )

        if self._stats.consecutive_errors >= self._max_errors:
            self.disable(f"{self._max_errors} consecutive render failures: {exc}")

    def disable(self, reason: str) -> None:
        """Take this dimension out of rotation."""
        if self._stats.disabled:
            return
        self._stats.disabled = True
        self._stats.disabled_reason = reason
        logger.warning("Dimension '%s' disabled: %s", self.slug, reason)

    def reset_errors(self) -> None:
        """Clear error counters and re-enable the dimension."""
        self._stats.consecutive_errors = 0
        self._stats.disabled = False
        self._stats.disabled_reason = ""

    # ------------------------------------------------------------------ #
    # Model helpers
    # ------------------------------------------------------------------ #

    def model(self, name: str) -> Any | None:
        """Return a ready model by name, or ``None``.

        Always returns ``None`` when weights are missing, still loading, or the
        load failed — so the correct pattern is::

            model = self.model("style_candy")
            if model is not None:
                return model.infer(frame)
            return self._classical_fallback(frame)
        """
        if self._models is None:
            return None
        return self._models.get(name)

    def option(self, key: str, default: Any = None) -> Any:
        """Read a configured option with a fallback."""
        return self._options.get(key, default)
