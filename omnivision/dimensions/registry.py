"""Automatic dimension discovery.

Every module in :mod:`omnivision.dimensions` is imported and scanned for
:class:`~omnivision.dimensions.base.Dimension` subclasses. Dropping a new file in
that package is therefore the *only* step needed to add a dimension — no
registration list to update, no import to add.

Discovery is deliberately forgiving: a module that fails to import is logged and
skipped, so one broken dimension cannot prevent the other twenty-five from
loading.
"""

from __future__ import annotations

import importlib
import inspect
import pkgutil
from dataclasses import dataclass
from types import ModuleType
from typing import Any, Iterator, Mapping, Sequence

from omnivision.dimensions.base import Dimension, DimensionMeta
from omnivision.utils.logger import get_logger

logger = get_logger(__name__)

#: Modules inside the dimensions package that are infrastructure, not dimensions.
_EXCLUDED_MODULES = frozenset({"base", "registry", "__init__"})


@dataclass(frozen=True, slots=True)
class DimensionEntry:
    """A discovered dimension class and where it came from."""

    meta: DimensionMeta
    cls: type[Dimension]
    module: str

    @property
    def slug(self) -> str:
        return self.meta.slug


class DimensionRegistry:
    """Discovers, filters and instantiates dimensions.

    The registry holds classes, not instances, so discovery is cheap and the
    caller decides when to build objects (and with which options and models).
    """

    def __init__(self) -> None:
        self._entries: dict[str, DimensionEntry] = {}
        self._discovered = False

    # ------------------------------------------------------------------ #
    # Discovery
    # ------------------------------------------------------------------ #

    def discover(self, package: str = "omnivision.dimensions", *, force: bool = False) -> int:
        """Import every module in *package* and register the dimensions found.

        Args:
            package: Dotted package path to scan.
            force: Re-scan even if discovery already ran.

        Returns:
            The number of dimensions registered.
        """
        if self._discovered and not force:
            return len(self._entries)

        try:
            pkg = importlib.import_module(package)
        except ImportError as exc:
            logger.error("Cannot import dimension package '%s': %s", package, exc)
            return 0

        for module in self._iter_modules(pkg, package):
            self._register_from_module(module)

        self._discovered = True
        logger.info(
            "Discovered %d dimension(s): %s",
            len(self._entries),
            ", ".join(sorted(self._entries)),
        )
        return len(self._entries)

    @staticmethod
    def _iter_modules(pkg: ModuleType, package: str) -> Iterator[ModuleType]:
        """Import and yield each candidate submodule, skipping failures."""
        search_paths = getattr(pkg, "__path__", None)
        if search_paths is None:  # pragma: no cover - not a package
            logger.error("'%s' is not a package", package)
            return

        for info in pkgutil.iter_modules(search_paths):
            if info.name in _EXCLUDED_MODULES or info.name.startswith("_"):
                continue
            full_name = f"{package}.{info.name}"
            try:
                yield importlib.import_module(full_name)
            except Exception as exc:
                # A syntax error or bad import in one dimension must not stop
                # the rest from loading.
                logger.error(
                    "Skipping dimension module '%s': %s", full_name, exc, exc_info=True
                )

    def _register_from_module(self, module: ModuleType) -> None:
        """Register every concrete Dimension subclass defined in *module*."""
        for _, obj in inspect.getmembers(module, inspect.isclass):
            # Only classes defined here, so imported base classes are ignored.
            if obj.__module__ != module.__name__:
                continue
            if not issubclass(obj, Dimension) or obj is Dimension:
                continue
            if inspect.isabstract(obj):
                logger.debug("Skipping abstract dimension %s", obj.__name__)
                continue
            self.register(obj)

    def register(self, cls: type[Dimension]) -> bool:
        """Register a dimension class explicitly.

        Returns:
            True if it was registered, False if it was rejected (missing or
            invalid metadata, or a duplicate slug).
        """
        meta = getattr(cls, "meta", None)
        if not isinstance(meta, DimensionMeta):
            logger.error(
                "Dimension %s has no valid 'meta' attribute; skipping", cls.__name__
            )
            return False

        existing = self._entries.get(meta.slug)
        if existing is not None:
            if existing.cls is cls:
                return True  # idempotent re-registration
            logger.warning(
                "Duplicate dimension slug '%s' (%s vs %s); keeping the first",
                meta.slug,
                existing.cls.__name__,
                cls.__name__,
            )
            return False

        self._entries[meta.slug] = DimensionEntry(
            meta=meta, cls=cls, module=cls.__module__
        )
        logger.debug("Registered dimension '%s' (%s)", meta.slug, cls.__name__)
        return True

    # ------------------------------------------------------------------ #
    # Queries
    # ------------------------------------------------------------------ #

    def __len__(self) -> int:
        return len(self._entries)

    def __contains__(self, slug: object) -> bool:
        return slug in self._entries

    @property
    def slugs(self) -> tuple[str, ...]:
        """Registered slugs in alphabetical order."""
        return tuple(sorted(self._entries))

    def entries(self) -> tuple[DimensionEntry, ...]:
        """All entries, sorted by slug."""
        return tuple(self._entries[slug] for slug in self.slugs)

    def get(self, slug: str) -> DimensionEntry | None:
        """Look up one entry by slug."""
        return self._entries.get(slug)

    def describe(self) -> list[tuple[str, str, str]]:
        """Return ``(slug, name, description)`` for every dimension.

        Used by the ``--list-dimensions`` CLI flag.
        """
        return [
            (entry.slug, entry.meta.name, entry.meta.description)
            for entry in self.entries()
        ]

    # ------------------------------------------------------------------ #
    # Instantiation
    # ------------------------------------------------------------------ #

    def resolve_order(
        self,
        *,
        enabled: Sequence[str] = (),
        disabled: Sequence[str] = (),
    ) -> list[str]:
        """Work out which dimensions to run, and in what order.

        Args:
            enabled: Explicit slugs. When non-empty this both selects *and*
                orders the dimensions, so a user can curate a sequence. Unknown
                slugs are warned about and dropped.
            disabled: Slugs to exclude. Applied in both modes.

        Returns:
            An ordered list of slugs.
        """
        excluded = set(disabled)
        for slug in excluded - set(self._entries):
            logger.warning("Ignoring unknown dimension in 'disabled': '%s'", slug)

        if enabled:
            order: list[str] = []
            for slug in enabled:
                if slug not in self._entries:
                    logger.warning("Ignoring unknown dimension in 'enabled': '%s'", slug)
                elif slug in excluded:
                    logger.debug("Dimension '%s' is both enabled and disabled; skipping", slug)
                elif slug in order:
                    logger.debug("Dimension '%s' listed twice in 'enabled'", slug)
                else:
                    order.append(slug)
        else:
            # Default order: alphabetical, but Original Reality leads so the
            # mirror opens on an undistorted view of the user.
            order = [slug for slug in self.slugs if slug not in excluded]
            if "original" in order:
                order.remove("original")
                order.insert(0, "original")

        if not order:
            logger.error("No dimensions enabled after filtering")
        return order

    def create(
        self,
        slug: str,
        *,
        options: Mapping[str, Any] | None = None,
        models: Any | None = None,
        max_errors: int = 3,
    ) -> Dimension | None:
        """Instantiate one dimension, returning ``None`` if construction fails."""
        entry = self._entries.get(slug)
        if entry is None:
            logger.warning("Cannot create unknown dimension '%s'", slug)
            return None

        try:
            return entry.cls(options=options, models=models, max_errors=max_errors)
        except Exception as exc:
            logger.error(
                "Dimension '%s' failed to initialise: %s", slug, exc, exc_info=True
            )
            return None

    def create_all(
        self,
        slugs: Sequence[str],
        *,
        options: Mapping[str, Mapping[str, Any]] | None = None,
        models: Any | None = None,
        max_errors: int = 3,
    ) -> list[Dimension]:
        """Instantiate several dimensions, skipping any that fail.

        Args:
            slugs: Ordered slugs to build.
            options: Per-slug option mappings from the config file.
            models: Model manager to inject into each dimension.
            max_errors: Consecutive failures each may tolerate.

        Returns:
            The successfully built dimensions, preserving the requested order.
        """
        all_options = options or {}
        built: list[Dimension] = []
        for slug in slugs:
            dimension = self.create(
                slug,
                options=all_options.get(slug),
                models=models,
                max_errors=max_errors,
            )
            if dimension is not None:
                built.append(dimension)

        if not built:
            logger.error("No dimensions could be instantiated")
        elif len(built) < len(slugs):
            logger.warning(
                "Built %d of %d requested dimensions", len(built), len(slugs)
            )
        return built


#: Process-wide registry. Dimensions are stateless classes until instantiated,
#: so a shared registry is safe and avoids repeating discovery.
_REGISTRY = DimensionRegistry()


def get_registry(*, discover: bool = True) -> DimensionRegistry:
    """Return the shared registry, running discovery on first use."""
    if discover:
        _REGISTRY.discover()
    return _REGISTRY
