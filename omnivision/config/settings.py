"""Typed configuration objects and YAML loading.

The whole application is configured through :class:`AppConfig`. Every section is
a frozen dataclass so config is safe to share across threads, and every field
has a sensible default, which means OmniVision runs with no config file at all.

``load_config`` merges (in increasing order of precedence):

1. dataclass defaults
2. the YAML file
3. ``OMNIVISION_*`` environment variables
4. explicit CLI overrides
"""

from __future__ import annotations

import dataclasses
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

try:  # pragma: no cover - exercised implicitly by the import
    import yaml
except ModuleNotFoundError:  # pragma: no cover - optional dependency
    yaml = None  # type: ignore[assignment]

#: Location searched for a config file when none is given explicitly.
_root_config = Path(__file__).resolve().parents[2] / "configs" / "default_config.yaml"
_pkg_config = Path(__file__).resolve().parent / "default_config.yaml"
DEFAULT_CONFIG_PATH = _root_config if _root_config.exists() else _pkg_config

#: Environment variable prefix for scalar overrides, e.g. ``OMNIVISION_CAMERA_INDEX``.
ENV_PREFIX = "OMNIVISION_"


class ConfigError(ValueError):
    """Raised when configuration values are structurally invalid."""


@dataclass(frozen=True, slots=True)
class Resolution:
    """A frame size in pixels."""

    width: int = 2560
    height: int = 1440

    def __post_init__(self) -> None:
        if self.width <= 0 or self.height <= 0:
            raise ConfigError(f"resolution must be positive, got {self.width}x{self.height}")

    @property
    def as_tuple(self) -> tuple[int, int]:
        return self.width, self.height

    @property
    def aspect_ratio(self) -> float:
        return self.width / self.height

    def __str__(self) -> str:  # pragma: no cover - cosmetic
        return f"{self.width}x{self.height}"


@dataclass(frozen=True, slots=True)
class CameraConfig:
    """Webcam capture settings."""

    index: int = 0
    resolution: Resolution = field(default_factory=Resolution)
    target_fps: int = 30
    mirror: bool = True
    #: OpenCV capture backend: ``auto``, ``dshow``, ``msmf``, ``v4l2``, ``avfoundation``.
    backend: str = "auto"
    #: Frames the grab thread may buffer. 1 keeps latency minimal.
    buffer_size: int = 1
    #: Seconds between reconnect attempts after the device drops out.
    reconnect_delay: float = 2.0
    max_reconnect_attempts: int = 0  # 0 == retry forever

    def __post_init__(self) -> None:
        if self.index < 0:
            raise ConfigError(f"camera.index must be >= 0, got {self.index}")
        if self.target_fps <= 0:
            raise ConfigError(f"camera.target_fps must be > 0, got {self.target_fps}")


@dataclass(frozen=True, slots=True)
class DisplayConfig:
    """Window and HUD settings."""

    window_name: str = "OmniVision"
    fullscreen: bool = True
    show_ui: bool = False
    #: Render the HUD at a fixed scale independent of frame size.
    ui_scale: float = 1.0
    #: Show the FPS counter in the HUD.
    show_fps: bool = True
    show_timer: bool = True
    show_camera_status: bool = True
    #: Rolling window (frames) used to smooth the displayed FPS number.
    fps_smoothing: int = 30


@dataclass(frozen=True, slots=True)
class TransitionConfig:
    """Cinematic transition settings."""

    #: Seconds a transition takes from start to finish.
    duration: float = 0.2
    #: Seconds the "Entering... <Dimension>" card is shown before the wipe.
    announce_duration: float = 0.0
    #: Transition names to draw from; empty means "all registered transitions".
    enabled: tuple[str, ...] = ()
    #: Pick randomly from ``enabled`` instead of cycling in order.
    random_order: bool = True

    def __post_init__(self) -> None:
        if self.duration <= 0:
            raise ConfigError(f"transition.duration must be > 0, got {self.duration}")
        if self.announce_duration < 0:
            raise ConfigError("transition.announce_duration must be >= 0")


@dataclass(frozen=True, slots=True)
class DimensionConfig:
    """Which dimensions run, for how long, and in what order."""

    #: Seconds spent in a dimension before advancing.
    duration: float = 1.2
    #: Dimension slugs to run; empty means "every discovered dimension".
    enabled: tuple[str, ...] = ()
    #: Slugs to skip even when ``enabled`` is empty.
    disabled: tuple[str, ...] = ()
    #: Start in random mode rather than sequential loop.
    random_order: bool = False
    #: Slug to show first; ``None`` starts at the beginning of the order.
    start_with: str | None = None
    #: Per-dimension option overrides, keyed by slug.
    options: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.duration <= 0:
            raise ConfigError(f"dimensions.duration must be > 0, got {self.duration}")


@dataclass(frozen=True, slots=True)
class GpuConfig:
    """Hardware acceleration preferences."""

    enabled: bool = True
    #: Torch device preference: ``auto``, ``cuda``, ``mps``, ``cpu``.
    device: str = "auto"
    #: Use FP16 weights on CUDA when supported.
    half_precision: bool = True
    #: Allow OpenCV's OpenCL (T-API) path for classical filters.
    use_opencl: bool = True
    #: ONNX Runtime execution providers, highest priority first.
    onnx_providers: tuple[str, ...] = (
        "CUDAExecutionProvider",
        "CoreMLExecutionProvider",
        "DmlExecutionProvider",
        "CPUExecutionProvider",
    )


@dataclass(frozen=True, slots=True)
class PerformanceConfig:
    """Throughput and latency tuning."""

    #: Longest a dimension may spend on one frame before it is auto-disabled.
    frame_budget_ms: float = 250.0
    #: Consecutive failures tolerated before a dimension is skipped for good.
    max_dimension_errors: int = 3
    #: Downscale factor applied before expensive effects, then upscaled back.
    processing_scale: float = 1.0
    #: Load models in a background thread so startup never blocks the feed.
    async_model_loading: bool = True

    def __post_init__(self) -> None:
        if not 0.1 <= self.processing_scale <= 1.0:
            raise ConfigError(
                f"performance.processing_scale must be in [0.1, 1.0], got {self.processing_scale}"
            )


@dataclass(frozen=True, slots=True)
class LoggingConfig:
    """Logging destinations and verbosity."""

    level: str = "INFO"
    #: Log file path; ``None`` disables file logging.
    file: str | None = "logs/omnivision.log"
    console: bool = True
    #: Emit a periodic FPS sample at this interval; 0 disables.
    fps_log_interval: float = 10.0
    max_bytes: int = 5 * 1024 * 1024
    backup_count: int = 3


@dataclass(frozen=True, slots=True)
class ModelConfig:
    """Where model weights live and whether they may be fetched."""

    #: Directory holding downloaded weights.
    directory: str = "assets/models"
    #: Allow network downloads for missing weights.
    allow_download: bool = False
    #: Seconds to wait for a model load before giving up.
    load_timeout: float = 60.0


@dataclass(frozen=True, slots=True)
class AppConfig:
    """Root configuration object."""

    camera: CameraConfig = field(default_factory=CameraConfig)
    display: DisplayConfig = field(default_factory=DisplayConfig)
    transition: TransitionConfig = field(default_factory=TransitionConfig)
    dimensions: DimensionConfig = field(default_factory=DimensionConfig)
    gpu: GpuConfig = field(default_factory=GpuConfig)
    performance: PerformanceConfig = field(default_factory=PerformanceConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    models: ModelConfig = field(default_factory=ModelConfig)
    #: Directory used to resolve relative asset/model/log paths.
    root: Path = field(default_factory=Path.cwd)

    def resolve(self, relative: str | Path) -> Path:
        """Resolve *relative* against :attr:`root` (absolute paths pass through)."""
        candidate = Path(relative)
        return candidate if candidate.is_absolute() else self.root / candidate

    def to_dict(self) -> dict[str, Any]:
        """Return a plain-dict view, suitable for logging or serialisation."""
        return _asdict_shallow(self)


# --------------------------------------------------------------------------- #
# Loading helpers
# --------------------------------------------------------------------------- #

#: Maps a dataclass field name to its nested dataclass type.
_SECTIONS: dict[str, type] = {
    "camera": CameraConfig,
    "display": DisplayConfig,
    "transition": TransitionConfig,
    "dimensions": DimensionConfig,
    "gpu": GpuConfig,
    "performance": PerformanceConfig,
    "logging": LoggingConfig,
    "models": ModelConfig,
}


def load_config(
    path: str | Path | None = None,
    *,
    overrides: Mapping[str, Any] | None = None,
    use_env: bool = True,
) -> AppConfig:
    """Build an :class:`AppConfig`.

    Args:
        path: YAML file to read. Defaults to the bundled ``default_config.yaml``
            when it exists; a missing file is not an error.
        overrides: Nested mapping applied last, e.g.
            ``{"camera": {"index": 1}}``. Highest precedence.
        use_env: Apply ``OMNIVISION_*`` environment variables.

    Raises:
        ConfigError: if the file is malformed or a value fails validation.
    """
    data: dict[str, Any] = {}

    config_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    if config_path.exists():
        data = _read_yaml(config_path)

    if use_env:
        _deep_update(data, _env_overrides())

    if overrides:
        _deep_update(data, _prune_none(overrides))

    root = Path(data.pop("root", Path.cwd()))
    return _build(AppConfig, {**data, "root": root})


def _read_yaml(path: Path) -> dict[str, Any]:
    if yaml is None:  # pragma: no cover - depends on environment
        raise ConfigError(
            f"cannot read {path}: PyYAML is not installed (pip install pyyaml)"
        )
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:  # pragma: no cover - malformed user file
        raise ConfigError(f"invalid YAML in {path}: {exc}") from exc
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ConfigError(f"{path} must contain a mapping at the top level")
    return raw


def _build(cls: type, values: Mapping[str, Any]) -> Any:
    """Recursively instantiate dataclass *cls* from a nested mapping."""
    kwargs: dict[str, Any] = {}
    known = {f.name: f for f in dataclasses.fields(cls)}

    for key, value in values.items():
        if key not in known:
            raise ConfigError(f"unknown config key '{key}' for {cls.__name__}")
        kwargs[key] = _coerce(key, value, cls)

    try:
        return cls(**kwargs)
    except TypeError as exc:  # pragma: no cover - guarded by the check above
        raise ConfigError(f"cannot build {cls.__name__}: {exc}") from exc


def _coerce(key: str, value: Any, parent: type) -> Any:
    """Convert a raw YAML value into the type the dataclass field expects."""
    if parent is AppConfig and key in _SECTIONS:
        if not isinstance(value, Mapping):
            raise ConfigError(f"config section '{key}' must be a mapping")
        return _build(_SECTIONS[key], value)

    # Resolution accepts a mapping, a [w, h] pair, or a "1280x720" string.
    if key == "resolution":
        return _parse_resolution(value)

    # Tuple-typed fields accept any YAML sequence.
    if key in {"enabled", "disabled", "onnx_providers"} and isinstance(value, Sequence):
        if isinstance(value, str):
            return tuple(part.strip() for part in value.split(",") if part.strip())
        return tuple(value)

    return value


def _parse_resolution(value: Any) -> Resolution:
    if isinstance(value, Resolution):
        return value
    if isinstance(value, Mapping):
        return Resolution(**{k: int(v) for k, v in value.items()})
    if isinstance(value, str):
        parts = value.replace("X", "x").split("x")
        if len(parts) != 2:
            raise ConfigError(f"cannot parse resolution '{value}', expected WIDTHxHEIGHT")
        return Resolution(int(parts[0]), int(parts[1]))
    if isinstance(value, Sequence) and len(value) == 2:
        return Resolution(int(value[0]), int(value[1]))
    raise ConfigError(f"cannot parse resolution from {value!r}")


def _env_overrides() -> dict[str, Any]:
    """Translate ``OMNIVISION_SECTION_FIELD`` variables into a nested mapping.

    Only scalar leaves are supported; ``OMNIVISION_CAMERA_INDEX=1`` becomes
    ``{"camera": {"index": 1}}``. Section names containing underscores are
    matched greedily against the known sections.
    """
    result: dict[str, Any] = {}
    for raw_key, raw_value in os.environ.items():
        if not raw_key.startswith(ENV_PREFIX):
            continue
        remainder = raw_key[len(ENV_PREFIX) :].lower()
        section, _, leaf = remainder.partition("_")
        if section in _SECTIONS and leaf:
            field_names = {f.name for f in dataclasses.fields(_SECTIONS[section])}
            if leaf in field_names:
                result.setdefault(section, {})[leaf] = _parse_scalar(raw_value)
    return result


def _parse_scalar(text: str) -> Any:
    """Best-effort conversion of an environment string to bool/int/float/str."""
    lowered = text.strip().lower()
    if lowered in {"true", "yes", "on", "1"}:
        return True
    if lowered in {"false", "no", "off", "0"}:
        return False
    if lowered in {"none", "null", ""}:
        return None
    try:
        return int(text)
    except ValueError:
        pass
    try:
        return float(text)
    except ValueError:
        return text


def _deep_update(target: dict[str, Any], updates: Mapping[str, Any]) -> dict[str, Any]:
    """Recursively merge *updates* into *target*, in place."""
    for key, value in updates.items():
        if isinstance(value, Mapping) and isinstance(target.get(key), dict):
            _deep_update(target[key], value)
        else:
            target[key] = value
    return target


def _prune_none(mapping: Mapping[str, Any]) -> dict[str, Any]:
    """Drop ``None`` leaves so unset CLI flags do not clobber file values.

    ``None`` is preserved for fields that treat it as meaningful.
    """
    nullable = {"start_with", "file"}
    result: dict[str, Any] = {}
    for key, value in mapping.items():
        if isinstance(value, Mapping):
            nested = _prune_none(value)
            if nested:
                result[key] = nested
        elif value is not None or key in nullable:
            result[key] = value
    return result


def _asdict_shallow(obj: Any) -> Any:
    """Like ``dataclasses.asdict`` but renders ``Path`` as ``str``."""
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {
            f.name: _asdict_shallow(getattr(obj, f.name)) for f in dataclasses.fields(obj)
        }
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, Mapping):
        return {k: _asdict_shallow(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_asdict_shallow(v) for v in obj]
    return obj
