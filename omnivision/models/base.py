"""Model abstraction shared by every AI backend.

A "model" here is anything that needs slow one-time setup before it can process
frames — an ONNX style-transfer network, a segmentation model, later perhaps a
distilled diffusion pipeline. They all implement :class:`BaseModel` so
:class:`~omnivision.models.manager.ModelManager` can load them off-thread,
report status, and hand them to dimensions without those dimensions knowing
which runtime is underneath.
"""

from __future__ import annotations

import abc
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

from omnivision.models.device import DeviceInfo
from omnivision.utils.logger import get_logger
from omnivision.utils.types import Frame

logger = get_logger(__name__)


class ModelState(str, Enum):
    """Lifecycle of a model load."""

    UNLOADED = "unloaded"
    LOADING = "loading"
    READY = "ready"
    FAILED = "failed"
    #: Weights are absent and downloading is disabled — an expected, benign
    #: outcome that must not be logged as an error.
    UNAVAILABLE = "unavailable"


class ModelLoadError(RuntimeError):
    """Raised when a model cannot be loaded."""


@dataclass(frozen=True, slots=True)
class ModelSpec:
    """Declarative description of a model, independent of its runtime."""

    #: Stable identifier used by dimensions to request the model.
    name: str
    #: Weight filename, resolved against the configured models directory.
    filename: str
    #: Human-readable description for logs and the README.
    description: str = ""
    #: Optional download URL, used only when ``models.allow_download`` is true.
    url: str | None = None
    #: SHA-256 of the weights, verified after download when provided.
    sha256: str | None = None
    #: Input size the network expects, ``(width, height)``.
    input_size: tuple[int, int] = (256, 256)
    #: Extra runtime-specific options.
    options: dict[str, Any] = field(default_factory=dict)


class BaseModel(abc.ABC):
    """Base class for a lazily-loaded inference model.

    Subclasses implement :meth:`_load` and :meth:`infer`. Loading is separate
    from construction so a model can be created cheaply on the main thread and
    loaded on a worker.
    """

    def __init__(self, spec: ModelSpec, device: DeviceInfo, weights_dir: Path) -> None:
        self.spec = spec
        self.device = device
        self.weights_dir = weights_dir
        self._state = ModelState.UNLOADED
        self._error: str | None = None

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #

    @property
    def name(self) -> str:
        return self.spec.name

    @property
    def state(self) -> ModelState:
        return self._state

    @property
    def is_ready(self) -> bool:
        """True when :meth:`infer` may be called."""
        return self._state is ModelState.READY

    @property
    def error(self) -> str | None:
        """Failure reason, when :attr:`state` is ``FAILED``."""
        return self._error

    @property
    def weights_path(self) -> Path:
        """Absolute path where this model's weights are expected."""
        return self.weights_dir / self.spec.filename

    def load(self) -> bool:
        """Load the model, returning True on success.

        Never raises: a failed load marks the model ``FAILED`` (or
        ``UNAVAILABLE`` for missing weights) so the dimension depending on it is
        skipped while the rest of the app keeps running.
        """
        if self._state is ModelState.READY:
            return True

        self._state = ModelState.LOADING
        try:
            if not self.weights_path.exists():
                self._state = ModelState.UNAVAILABLE
                self._error = f"weights not found at {self.weights_path}"
                logger.info(
                    "Model '%s' unavailable: %s (see README for how to fetch weights)",
                    self.name,
                    self._error,
                )
                return False

            self._load()
            self._state = ModelState.READY
            logger.info(
                "Model '%s' ready on %s", self.name, self.device.torch_device
            )
            return True

        except Exception as exc:
            self._state = ModelState.FAILED
            self._error = str(exc)
            logger.error("Model '%s' failed to load: %s", self.name, exc, exc_info=True)
            return False

    def release(self) -> None:
        """Free the model's resources. Safe to call more than once."""
        self._state = ModelState.UNLOADED

    # ------------------------------------------------------------------ #
    # Subclass hooks
    # ------------------------------------------------------------------ #

    @abc.abstractmethod
    def _load(self) -> None:
        """Perform the actual load. Raise on failure."""

    @abc.abstractmethod
    def infer(self, frame: Frame) -> Frame:
        """Run inference on *frame* and return the result."""
