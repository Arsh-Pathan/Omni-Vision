"""Fast neural style transfer via OpenCV's DNN module.

Uses the Johnson et al. feed-forward networks, which run in roughly 20-40 ms per
frame at 480p on CPU and are the standard "fast style transfer" weights. Reading
them through ``cv2.dnn`` means the only hard dependency is OpenCV itself — no
PyTorch needed for these — while :class:`OnnxStyleModel` covers the ONNX path for
anything exported later.

Weights are not bundled (they are ~7 MB each and separately licensed); see
``assets/models/README.md`` for the fetch instructions. Without them the
dependent dimensions simply report ``UNAVAILABLE`` and are skipped.
"""

from __future__ import annotations

import cv2
import numpy as np

from omnivision.models.base import BaseModel, ModelLoadError, ModelSpec
from omnivision.models.device import DeviceInfo, resolve_onnx_providers
from omnivision.utils.image import ensure_bgr, to_uint8
from omnivision.utils.logger import get_logger
from omnivision.utils.types import Frame

logger = get_logger(__name__)

#: Per-channel mean subtracted by the Johnson-style networks (BGR order).
_TORCH_MEAN = (103.939, 116.779, 123.680)


class TorchStyleModel(BaseModel):
    """A Johnson-style feed-forward network loaded from a ``.t7`` file.

    Args:
        spec: Model description. ``spec.input_size`` sets the inference
            resolution — smaller is faster, and the output is scaled back to the
            source size afterwards.
    """

    def __init__(self, spec: ModelSpec, device: DeviceInfo, weights_dir) -> None:
        super().__init__(spec, device, weights_dir)
        self._net: cv2.dnn.Net | None = None

    def _load(self) -> None:
        try:
            net = cv2.dnn.readNetFromTorch(str(self.weights_path))
        except cv2.error as exc:
            raise ModelLoadError(f"cv2.dnn cannot read {self.weights_path}: {exc}") from exc

        self._apply_backend(net)
        self._net = net

    def _apply_backend(self, net: cv2.dnn.Net) -> None:
        """Select the fastest DNN backend the build and hardware support."""
        if self.device.has_cuda:
            try:
                net.setPreferableBackend(cv2.dnn.DNN_BACKEND_CUDA)
                net.setPreferableTarget(cv2.dnn.DNN_TARGET_CUDA)
                logger.debug("Style model '%s' using CUDA DNN backend", self.name)
                return
            except cv2.error:
                # Most pip-installed OpenCV wheels are built without CUDA DNN.
                logger.debug("CUDA DNN backend unavailable; using CPU for '%s'", self.name)

        net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        target = (
            cv2.dnn.DNN_TARGET_OPENCL
            if self.device.has_opencl and cv2.ocl.useOpenCL()
            else cv2.dnn.DNN_TARGET_CPU
        )
        net.setPreferableTarget(target)

    def infer(self, frame: Frame) -> Frame:
        """Stylise *frame*, returning an image of the original size."""
        if self._net is None:
            raise RuntimeError(f"model '{self.name}' is not loaded")

        source = ensure_bgr(frame)
        height, width = source.shape[:2]
        infer_w, infer_h = self.spec.input_size

        blob = cv2.dnn.blobFromImage(
            source, scalefactor=1.0, size=(infer_w, infer_h), mean=_TORCH_MEAN,
            swapRB=False, crop=False,
        )
        self._net.setInput(blob)
        output = self._net.forward()

        # (1, 3, H, W) planar float -> HWC uint8, with the mean added back.
        result = output[0].transpose(1, 2, 0)
        result += np.array(_TORCH_MEAN, dtype=np.float32)
        stylised = to_uint8(result)

        if stylised.shape[:2] != (height, width):
            stylised = cv2.resize(
                stylised, (width, height), interpolation=cv2.INTER_LINEAR
            )
        return stylised

    def release(self) -> None:
        self._net = None
        super().release()


class OnnxStyleModel(BaseModel):
    """An image-to-image ONNX network run through ONNX Runtime.

    This is the intended seam for future models: export any img2img network to
    ONNX, drop it in ``assets/models``, register a :class:`ModelSpec`, and a
    dimension can use it with no other code changes.
    """

    def __init__(self, spec: ModelSpec, device: DeviceInfo, weights_dir) -> None:
        super().__init__(spec, device, weights_dir)
        self._session = None
        self._input_name = ""
        self._output_name = ""
        #: Whether the network wants NCHW (True) or NHWC layout.
        self._channels_first = True
        #: Divisor applied to pixels before inference.
        self._scale = float(spec.options.get("scale", 255.0))

    def _load(self) -> None:
        try:
            import onnxruntime
        except ImportError as exc:
            raise ModelLoadError(
                "onnxruntime is not installed (pip install onnxruntime)"
            ) from exc

        providers = resolve_onnx_providers(
            self.spec.options.get("gpu_config") or _default_gpu_config(),
            tuple(onnxruntime.get_available_providers()),
        )

        options = onnxruntime.SessionOptions()
        options.graph_optimization_level = (
            onnxruntime.GraphOptimizationLevel.ORT_ENABLE_ALL
        )
        # Real-time single-frame inference: latency matters, batching does not.
        options.execution_mode = onnxruntime.ExecutionMode.ORT_SEQUENTIAL

        session = onnxruntime.InferenceSession(
            str(self.weights_path), sess_options=options, providers=providers
        )

        inputs = session.get_inputs()
        if not inputs:
            raise ModelLoadError(f"{self.spec.filename} declares no inputs")
        self._input_name = inputs[0].name
        self._output_name = session.get_outputs()[0].name

        # Infer layout from the declared shape: NCHW has 3 in dimension 1.
        shape = inputs[0].shape
        self._channels_first = len(shape) == 4 and shape[1] == 3
        self._session = session

        logger.debug(
            "ONNX model '%s' loaded (providers=%s, layout=%s)",
            self.name,
            session.get_providers(),
            "NCHW" if self._channels_first else "NHWC",
        )

    def infer(self, frame: Frame) -> Frame:
        """Run the network on *frame* and return an image of the same size."""
        if self._session is None:
            raise RuntimeError(f"model '{self.name}' is not loaded")

        source = ensure_bgr(frame)
        height, width = source.shape[:2]
        infer_w, infer_h = self.spec.input_size

        resized = cv2.resize(source, (infer_w, infer_h), interpolation=cv2.INTER_AREA)
        tensor = resized.astype(np.float32) / self._scale
        tensor = tensor[np.newaxis, ...]
        if self._channels_first:
            tensor = tensor.transpose(0, 3, 1, 2)

        output = self._session.run([self._output_name], {self._input_name: tensor})[0]

        result = output[0]
        if self._channels_first:
            result = result.transpose(1, 2, 0)
        stylised = to_uint8(result * self._scale if result.max() <= 1.5 else result)

        if stylised.shape[:2] != (height, width):
            stylised = cv2.resize(
                stylised, (width, height), interpolation=cv2.INTER_LINEAR
            )
        return stylised

    def release(self) -> None:
        self._session = None
        super().release()


def _default_gpu_config():
    """Lazy import to keep this module importable without the config package."""
    from omnivision.config.settings import GpuConfig

    return GpuConfig()


#: Optional style-transfer models. Each becomes usable the moment its weights
#: appear in the models directory; until then dependent dimensions are skipped.
STYLE_MODEL_SPECS: tuple[ModelSpec, ...] = (
    ModelSpec(
        name="style_candy",
        filename="candy.t7",
        description="Fast neural style transfer - bright, candy-like palette",
        input_size=(480, 270),
    ),
    ModelSpec(
        name="style_mosaic",
        filename="mosaic.t7",
        description="Fast neural style transfer - mosaic tiling",
        input_size=(480, 270),
    ),
    ModelSpec(
        name="style_starry_night",
        filename="starry_night.t7",
        description="Fast neural style transfer - Van Gogh brushwork",
        input_size=(480, 270),
    ),
    ModelSpec(
        name="style_udnie",
        filename="udnie.t7",
        description="Fast neural style transfer - soft abstract washes",
        input_size=(480, 270),
    ),
)
