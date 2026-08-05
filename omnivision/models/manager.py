"""Asynchronous model loading and lookup.

Models load on a background thread pool so the mirror starts instantly and never
freezes while weights are read from disk. Dimensions ask for a model by name and
get either a ready model or ``None`` — a dimension must always cope with
``None``, which is what lets OmniVision run with zero weights installed.
"""

from __future__ import annotations

import threading
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from omnivision.config.settings import AppConfig
from omnivision.models.base import BaseModel, ModelSpec, ModelState
from omnivision.models.device import DeviceInfo, configure_opencv, detect_device
from omnivision.models.style_transfer import (
    STYLE_MODEL_SPECS,
    OnnxStyleModel,
    TorchStyleModel,
)
from omnivision.utils.logger import get_logger

logger = get_logger(__name__)

#: Builds a model instance from its spec, device and weights directory.
ModelFactory = Callable[[ModelSpec, DeviceInfo, Path], BaseModel]


@dataclass(frozen=True, slots=True)
class ModelRegistration:
    """A model the manager knows how to build."""

    spec: ModelSpec
    factory: ModelFactory


class ModelManager:
    """Owns model lifecycles and hands loaded models to dimensions.

    Args:
        config: Application config, for the weights directory and GPU settings.
        device: Pre-detected hardware info. Detected automatically when omitted;
            injecting it makes tests deterministic.
    """

    def __init__(self, config: AppConfig, device: DeviceInfo | None = None) -> None:
        self._config = config
        self._device = device or detect_device(config.gpu)
        self._weights_dir = config.resolve(config.models.directory)

        self._registrations: dict[str, ModelRegistration] = {}
        self._models: dict[str, BaseModel] = {}
        self._futures: dict[str, Future[bool]] = {}
        #: Names already warned about, so a bad lookup logs once, not per frame.
        self._warned_unknown: set[str] = set()
        self._lock = threading.RLock()
        # A single worker keeps disk/GPU contention predictable; loads are rare.
        self._executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="omnivision-models"
        )
        self._closed = False

        configure_opencv(config.gpu)
        logger.info("Hardware: %s", self._device.summary())
        self._register_builtin()

    # ------------------------------------------------------------------ #
    # Registration
    # ------------------------------------------------------------------ #

    def _register_builtin(self) -> None:
        """Register the style-transfer models shipped with the project."""
        for spec in STYLE_MODEL_SPECS:
            self.register(spec, _build_style_model)

    def register(self, spec: ModelSpec, factory: ModelFactory) -> None:
        """Make a model available for later loading.

        Registering never loads anything, so it is cheap and safe at import time.
        """
        with self._lock:
            if spec.name in self._registrations:
                logger.debug("Model '%s' already registered; replacing", spec.name)
            self._registrations[spec.name] = ModelRegistration(spec, factory)
        logger.debug("Registered model '%s' (%s)", spec.name, spec.filename)

    @property
    def device(self) -> DeviceInfo:
        """Hardware the manager is loading models onto."""
        return self._device

    @property
    def weights_dir(self) -> Path:
        """Directory searched for model weights."""
        return self._weights_dir

    def registered_names(self) -> tuple[str, ...]:
        """Names of all registered models."""
        with self._lock:
            return tuple(self._registrations)

    # ------------------------------------------------------------------ #
    # Loading
    # ------------------------------------------------------------------ #

    def request(self, name: str) -> None:
        """Start loading *name* in the background if it is not already underway.

        Returns immediately. Use :meth:`get` to collect the result later.
        """
        if self._closed:
            return

        with self._lock:
            if name not in self._registrations:
                logger.warning("Unknown model '%s' requested", name)
                return
            if name in self._models or name in self._futures:
                return  # already loaded or in flight

            registration = self._registrations[name]
            if not self._config.performance.async_model_loading:
                self._load_now(name, registration)
                return

            logger.debug("Queued background load for model '%s'", name)
            self._futures[name] = self._executor.submit(
                self._load_blocking, name, registration
            )

    def _load_now(self, name: str, registration: ModelRegistration) -> bool:
        """Load synchronously (used when async loading is disabled)."""
        model = registration.factory(
            registration.spec, self._device, self._weights_dir
        )
        loaded = model.load()
        with self._lock:
            self._models[name] = model
        return loaded

    def _load_blocking(self, name: str, registration: ModelRegistration) -> bool:
        """Worker body: build and load the model, then publish it."""
        try:
            model = registration.factory(
                registration.spec, self._device, self._weights_dir
            )
            loaded = model.load()
        except Exception as exc:  # pragma: no cover - factory bugs
            logger.error("Model factory for '%s' raised: %s", name, exc, exc_info=True)
            return False

        with self._lock:
            self._models[name] = model
            self._futures.pop(name, None)
        return loaded

    def get(self, name: str) -> BaseModel | None:
        """Return the model if it is loaded and ready, else ``None``.

        Never blocks and never raises. A ``None`` result means "not ready yet",
        "weights missing" or "load failed" — callers treat all three the same by
        falling back to their classical implementation.
        """
        # The lock is reentrant, so `request` can be called while holding it.
        with self._lock:
            model = self._models.get(name)
            if model is None:
                # First ask kicks off the load; the caller falls back this frame.
                # Guarded so an unregistered name does not log once per frame.
                if name in self._registrations:
                    self.request(name)
                elif name not in self._warned_unknown:
                    self._warned_unknown.add(name)
                    logger.warning("Unknown model '%s' requested", name)
                return None
            return model if model.is_ready else None

    def state_of(self, name: str) -> ModelState:
        """Report a model's lifecycle state without triggering a load."""
        with self._lock:
            model = self._models.get(name)
            if model is not None:
                return model.state
            if name in self._futures:
                return ModelState.LOADING
            return ModelState.UNLOADED

    def wait_for(self, name: str, timeout: float | None = None) -> BaseModel | None:
        """Block until *name* finishes loading, then return it or ``None``.

        Only for startup preloads and tests; never call this from the render loop.
        """
        with self._lock:
            future = self._futures.get(name)
        if future is not None:
            try:
                future.result(timeout if timeout is not None else self._config.models.load_timeout)
            except Exception as exc:
                logger.warning("Waiting for model '%s' failed: %s", name, exc)
        return self.get(name)

    def preload(self, names: tuple[str, ...] | None = None) -> None:
        """Queue background loads for *names*, or every registered model."""
        targets = names if names is not None else self.registered_names()
        for name in targets:
            self.request(name)

    def status_report(self) -> dict[str, str]:
        """Map every registered model name to its current state, for logging."""
        with self._lock:
            names = tuple(self._registrations)
        return {name: self.state_of(name).value for name in names}

    # ------------------------------------------------------------------ #
    # Shutdown
    # ------------------------------------------------------------------ #

    def release(self) -> None:
        """Release every loaded model and stop the loader thread."""
        if self._closed:
            return
        self._closed = True

        # Do not wait on in-flight loads; shutdown should be immediate.
        self._executor.shutdown(wait=False, cancel_futures=True)

        with self._lock:
            models = list(self._models.values())
            self._models.clear()
            self._futures.clear()

        for model in models:
            try:
                model.release()
            except Exception as exc:  # pragma: no cover
                logger.debug("Releasing model '%s' raised: %s", model.name, exc)

        logger.debug("Model manager released %d model(s)", len(models))

    def __enter__(self) -> "ModelManager":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.release()


def _build_style_model(
    spec: ModelSpec, device: DeviceInfo, weights_dir: Path
) -> BaseModel:
    """Pick the right backend for a style model based on its file extension."""
    if spec.filename.endswith(".onnx"):
        return OnnxStyleModel(spec, device, weights_dir)
    return TorchStyleModel(spec, device, weights_dir)
