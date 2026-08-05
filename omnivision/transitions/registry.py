"""Transition discovery and selection.

Mirrors :mod:`omnivision.dimensions.registry`: modules in
:mod:`omnivision.transitions` are imported and scanned for
:class:`~omnivision.transitions.base.Transition` subclasses.
"""

from __future__ import annotations

import importlib
import inspect
import pkgutil
import random
from types import ModuleType
from typing import Iterator, Sequence

from omnivision.transitions.base import Transition, TransitionMeta
from omnivision.utils.logger import get_logger

logger = get_logger(__name__)

_EXCLUDED_MODULES = frozenset({"base", "registry", "__init__"})


class TransitionRegistry:
    """Discovers transitions and picks the next one to play."""

    def __init__(self) -> None:
        self._classes: dict[str, type[Transition]] = {}
        self._instances: dict[str, Transition] = {}
        self._discovered = False
        #: Cursor for sequential selection.
        self._cursor = 0
        #: Last slug played, so random mode avoids immediate repeats.
        self._last_slug: str | None = None

    # ------------------------------------------------------------------ #
    # Discovery
    # ------------------------------------------------------------------ #

    def discover(
        self, package: str = "omnivision.transitions", *, force: bool = False
    ) -> int:
        """Import *package* and register every transition found."""
        if self._discovered and not force:
            return len(self._classes)

        try:
            pkg = importlib.import_module(package)
        except ImportError as exc:
            logger.error("Cannot import transition package '%s': %s", package, exc)
            return 0

        for module in self._iter_modules(pkg, package):
            for _, obj in inspect.getmembers(module, inspect.isclass):
                if obj.__module__ != module.__name__:
                    continue
                if not issubclass(obj, Transition) or obj is Transition:
                    continue
                if inspect.isabstract(obj):
                    continue
                self.register(obj)

        self._discovered = True
        logger.info(
            "Discovered %d transition(s): %s",
            len(self._classes),
            ", ".join(sorted(self._classes)),
        )
        return len(self._classes)

    @staticmethod
    def _iter_modules(pkg: ModuleType, package: str) -> Iterator[ModuleType]:
        """Import and yield candidate submodules, skipping any that fail."""
        paths = getattr(pkg, "__path__", None)
        if paths is None:  # pragma: no cover
            return
        for info in pkgutil.iter_modules(paths):
            if info.name in _EXCLUDED_MODULES or info.name.startswith("_"):
                continue
            try:
                yield importlib.import_module(f"{package}.{info.name}")
            except Exception as exc:
                logger.error(
                    "Skipping transition module '%s.%s': %s",
                    package, info.name, exc, exc_info=True,
                )

    def register(self, cls: type[Transition]) -> bool:
        """Register a transition class explicitly."""
        meta = getattr(cls, "meta", None)
        if not isinstance(meta, TransitionMeta):
            logger.error("Transition %s has no valid 'meta'; skipping", cls.__name__)
            return False

        if meta.slug in self._classes and self._classes[meta.slug] is not cls:
            logger.warning(
                "Duplicate transition slug '%s'; keeping the first", meta.slug
            )
            return False

        self._classes[meta.slug] = cls
        logger.debug("Registered transition '%s'", meta.slug)
        return True

    # ------------------------------------------------------------------ #
    # Queries
    # ------------------------------------------------------------------ #

    def __len__(self) -> int:
        return len(self._classes)

    def __contains__(self, slug: object) -> bool:
        return slug in self._classes

    @property
    def slugs(self) -> tuple[str, ...]:
        """Registered slugs, alphabetically."""
        return tuple(sorted(self._classes))

    def get(self, slug: str) -> Transition | None:
        """Return a cached instance of *slug*, building it on first use.

        Transitions are stateless, so a single shared instance per slug is safe
        and avoids reconstructing one on every dimension switch.
        """
        instance = self._instances.get(slug)
        if instance is not None:
            return instance

        cls = self._classes.get(slug)
        if cls is None:
            logger.warning("Unknown transition '%s'", slug)
            return None

        try:
            instance = cls()
        except Exception as exc:
            logger.error(
                "Transition '%s' failed to initialise: %s", slug, exc, exc_info=True
            )
            return None

        self._instances[slug] = instance
        return instance

    def describe(self) -> list[tuple[str, str, str]]:
        """Return ``(slug, name, description)`` for each transition."""
        result = []
        for slug in self.slugs:
            meta = self._classes[slug].meta
            result.append((slug, meta.name, meta.description))
        return result

    # ------------------------------------------------------------------ #
    # Selection
    # ------------------------------------------------------------------ #

    def resolve_pool(self, enabled: Sequence[str] = ()) -> list[str]:
        """Determine which transitions may be played.

        Args:
            enabled: Explicit slugs; empty means "all registered".
        """
        if not enabled:
            return list(self.slugs)

        pool = []
        for slug in enabled:
            if slug not in self._classes:
                logger.warning("Ignoring unknown transition '%s'", slug)
            elif slug not in pool:
                pool.append(slug)

        if not pool:
            logger.warning(
                "No valid transitions in 'enabled'; falling back to all available"
            )
            return list(self.slugs)
        return pool

    def next_transition(
        self,
        pool: Sequence[str],
        *,
        random_order: bool = True,
        rng: random.Random | None = None,
    ) -> Transition | None:
        """Pick the next transition from *pool*.

        Args:
            pool: Candidate slugs.
            random_order: Shuffle instead of cycling. Consecutive repeats are
                avoided so the variety is actually perceptible.
            rng: Random source, injectable for deterministic tests.

        Returns:
            A transition instance, or ``None`` if the pool is empty.
        """
        if not pool:
            return None

        if random_order:
            source = rng or random
            candidates = [slug for slug in pool if slug != self._last_slug] or list(pool)
            slug = source.choice(candidates)
        else:
            slug = pool[self._cursor % len(pool)]
            self._cursor += 1

        self._last_slug = slug
        transition = self.get(slug)
        if transition is not None:
            transition.on_start()
        return transition

    def reset(self) -> None:
        """Reset the sequential cursor and repeat history."""
        self._cursor = 0
        self._last_slug = None


#: Process-wide registry; transitions are stateless so sharing is safe.
_REGISTRY = TransitionRegistry()


def get_registry(*, discover: bool = True) -> TransitionRegistry:
    """Return the shared transition registry, discovering on first use."""
    if discover:
        _REGISTRY.discover()
    return _REGISTRY
