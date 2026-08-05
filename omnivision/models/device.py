"""Hardware detection and device selection.

Probing for CUDA / MPS / OpenCL is slow and noisy, so it happens exactly once
and the result is cached. Every backend is optional: OmniVision runs on plain
CPU OpenCV with nothing else installed, and the classical dimensions never need
more than that.
"""

from __future__ import annotations

import platform
from dataclasses import dataclass, field
from functools import lru_cache

import cv2

from omnivision.config.settings import GpuConfig
from omnivision.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass(frozen=True, slots=True)
class DeviceInfo:
    """What acceleration is actually available on this machine."""

    #: Torch device string: ``cuda``, ``mps`` or ``cpu``.
    torch_device: str = "cpu"
    #: True when a CUDA GPU is usable through PyTorch.
    has_cuda: bool = False
    #: True when Apple Metal Performance Shaders are usable.
    has_mps: bool = False
    #: True when OpenCV can use OpenCL (T-API) acceleration.
    has_opencl: bool = False
    #: True when PyTorch is importable at all.
    has_torch: bool = False
    #: True when onnxruntime is importable.
    has_onnx: bool = False
    #: GPU name, when one was detected.
    device_name: str = "CPU"
    #: Total GPU memory in MiB, when known.
    total_memory_mb: int = 0
    #: ONNX Runtime providers available, in the runtime's own priority order.
    onnx_providers: tuple[str, ...] = field(default_factory=tuple)

    @property
    def accelerated(self) -> bool:
        """True when any GPU path is available."""
        return self.has_cuda or self.has_mps

    def summary(self) -> str:
        """One-line human-readable description for the startup log."""
        parts = [f"device={self.torch_device}", f"name={self.device_name}"]
        if self.total_memory_mb:
            parts.append(f"vram={self.total_memory_mb}MiB")
        backends = [
            name
            for name, present in (
                ("torch", self.has_torch),
                ("onnx", self.has_onnx),
                ("opencl", self.has_opencl),
            )
            if present
        ]
        parts.append(f"backends={'+'.join(backends) if backends else 'opencv-cpu'}")
        return " ".join(parts)


@lru_cache(maxsize=1)
def _probe_hardware() -> DeviceInfo:
    """Detect available accelerators. Cached; call :func:`detect_device` instead."""
    has_torch = False
    has_cuda = False
    has_mps = False
    device_name = platform.processor() or "CPU"
    total_memory = 0

    try:
        import torch

        has_torch = True
        if torch.cuda.is_available():
            has_cuda = True
            index = torch.cuda.current_device()
            props = torch.cuda.get_device_properties(index)
            device_name = props.name
            total_memory = int(props.total_memory / (1024 * 1024))
        elif getattr(torch.backends, "mps", None) is not None and (
            torch.backends.mps.is_available()
        ):
            has_mps = True
            device_name = "Apple Silicon GPU (MPS)"
    except ImportError:
        logger.debug("PyTorch not installed; neural dimensions will be unavailable")
    except Exception as exc:  # pragma: no cover - driver-level failures
        logger.warning("PyTorch device probe failed: %s", exc)

    has_onnx = False
    onnx_providers: tuple[str, ...] = ()
    try:
        import onnxruntime

        has_onnx = True
        onnx_providers = tuple(onnxruntime.get_available_providers())
    except ImportError:
        logger.debug("onnxruntime not installed; ONNX dimensions will be unavailable")
    except Exception as exc:  # pragma: no cover
        logger.warning("ONNX Runtime probe failed: %s", exc)

    has_opencl = False
    try:
        has_opencl = bool(cv2.ocl.haveOpenCL())
    except Exception:  # pragma: no cover - very old OpenCV builds
        pass

    torch_device = "cuda" if has_cuda else "mps" if has_mps else "cpu"

    return DeviceInfo(
        torch_device=torch_device,
        has_cuda=has_cuda,
        has_mps=has_mps,
        has_opencl=has_opencl,
        has_torch=has_torch,
        has_onnx=has_onnx,
        device_name=device_name,
        total_memory_mb=total_memory,
        onnx_providers=onnx_providers,
    )


def detect_device(config: GpuConfig | None = None) -> DeviceInfo:
    """Return the effective device, honouring *config* preferences.

    Falls back to CPU whenever acceleration is disabled or the requested device
    is not actually present, rather than failing.
    """
    config = config or GpuConfig()
    detected = _probe_hardware()

    if not config.enabled:
        logger.info("GPU disabled by configuration; using CPU")
        return _as_cpu(detected)

    requested = config.device.lower()
    if requested == "cpu":
        return _as_cpu(detected)

    if requested == "cuda" and not detected.has_cuda:
        logger.warning("CUDA requested but unavailable; falling back to CPU")
        return _as_cpu(detected)

    if requested == "mps" and not detected.has_mps:
        logger.warning("MPS requested but unavailable; falling back to CPU")
        return _as_cpu(detected)

    if requested not in {"auto", "cuda", "mps"}:
        logger.warning("Unknown gpu.device '%s'; using auto", config.device)

    return detected


def _as_cpu(info: DeviceInfo) -> DeviceInfo:
    """Return *info* with GPU paths forced off, preserving library availability."""
    return DeviceInfo(
        torch_device="cpu",
        has_cuda=False,
        has_mps=False,
        has_opencl=info.has_opencl,
        has_torch=info.has_torch,
        has_onnx=info.has_onnx,
        device_name=platform.processor() or "CPU",
        onnx_providers=info.onnx_providers,
    )


def configure_opencv(config: GpuConfig | None = None, *, threads: int | None = None) -> None:
    """Apply OpenCV-level acceleration settings.

    OpenCL (T-API) speeds up several classical filters on integrated GPUs at no
    code cost, but on some driver/version combinations it is slower or unstable,
    hence the config switch.
    """
    config = config or GpuConfig()
    want_opencl = config.enabled and config.use_opencl

    try:
        if cv2.ocl.haveOpenCL():
            cv2.ocl.setUseOpenCL(want_opencl)
            logger.info("OpenCV OpenCL acceleration %s", "on" if want_opencl else "off")
        elif want_opencl:
            logger.debug("OpenCL requested but not available in this OpenCV build")
    except Exception as exc:  # pragma: no cover
        logger.warning("Could not configure OpenCL: %s", exc)

    if threads is not None:
        cv2.setNumThreads(threads)
        logger.debug("OpenCV thread count set to %d", threads)


def resolve_onnx_providers(
    config: GpuConfig, available: tuple[str, ...]
) -> list[str]:
    """Intersect the configured provider preference with what is installed.

    Returns:
        Providers in configured priority order, always ending with
        ``CPUExecutionProvider`` so a session can still be created.
    """
    if not config.enabled:
        return ["CPUExecutionProvider"]

    chosen = [name for name in config.onnx_providers if name in available]
    if "CPUExecutionProvider" not in chosen:
        chosen.append("CPUExecutionProvider")
    return chosen
