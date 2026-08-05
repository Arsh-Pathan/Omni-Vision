"""AI model loading, device detection and inference backends."""

from __future__ import annotations

from omnivision.models.base import (
    BaseModel,
    ModelLoadError,
    ModelSpec,
    ModelState,
)
from omnivision.models.device import (
    DeviceInfo,
    configure_opencv,
    detect_device,
    resolve_onnx_providers,
)
from omnivision.models.manager import ModelManager
from omnivision.models.style_transfer import (
    STYLE_MODEL_SPECS,
    OnnxStyleModel,
    TorchStyleModel,
)

__all__ = [
    "STYLE_MODEL_SPECS",
    "BaseModel",
    "DeviceInfo",
    "ModelLoadError",
    "ModelManager",
    "ModelSpec",
    "ModelState",
    "OnnxStyleModel",
    "TorchStyleModel",
    "configure_opencv",
    "detect_device",
    "resolve_onnx_providers",
]
