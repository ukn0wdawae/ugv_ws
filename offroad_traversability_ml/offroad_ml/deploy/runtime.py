"""Production inference runtime for off-road semantic traversability models.

Designed to run lean in ROS 2 deployment nodes (6-30 Hz on Jetson Orin Nano /
RTX GPUs) with **zero PyTorch import** when using ``ONNXSegmenter`` or
``TensorRTSegmenter``, and **zero pycuda dependency** (uses ``cuda-python``
``cuda.bindings.runtime`` or direct ``ctypes`` ``libcudart`` bindings).

Supported backends:
  - ``pytorch_fp32``: PyTorch FP32 reference checkpoint (lazy ``torch`` import)
  - ``onnx_gpu``:     ONNX Runtime CUDAExecutionProvider (auto-preloads CUDA DLLs)
  - ``onnx_cpu``:     ONNX Runtime CPUExecutionProvider
  - ``tensorrt_fp32``: TensorRT 10.x ``execute_async_v3`` FP32 engine
  - ``tensorrt_fp16``: TensorRT 10.x ``execute_async_v3`` FP16 engine
  - ``tensorrt_int8``: TensorRT 10.x ``execute_async_v3`` INT8 engine
"""

from __future__ import annotations

import abc
import ctypes
import glob
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple, Union

import cv2
import numpy as np

from offroad_ml import taxonomy as _taxonomy
from offroad_ml.taxonomy import NUM_CLASSES, TRAVERSABILITY_COSTS

# Canonical ImageNet RGB normalization (matches offroad_dataset.py & model factory)
IMAGENET_MEAN: Tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: Tuple[float, float, float] = (0.229, 0.224, 0.225)

_IMAGENET_MEAN_ARR: np.ndarray = np.asarray(IMAGENET_MEAN, dtype=np.float32)
_IMAGENET_STD_ARR: np.ndarray = np.asarray(IMAGENET_STD, dtype=np.float32)
_IMAGENET_SCALE_U8: np.ndarray = (1.0 / (255.0 * _IMAGENET_STD_ARR)).astype(np.float32)
_IMAGENET_OFFSET_U8: np.ndarray = (_IMAGENET_MEAN_ARR / _IMAGENET_STD_ARR).astype(np.float32)

# Support both taxonomy.TRAVERSABILITY_COSTS and any future taxonomy.CLASS_COSTS alias
CLASS_COSTS: np.ndarray = np.asarray(
    getattr(_taxonomy, "CLASS_COSTS", TRAVERSABILITY_COSTS),
    dtype=np.float32,
)

SUPPORTED_BACKENDS: Tuple[str, ...] = (
    "pytorch_fp32",
    "onnx_gpu",
    "onnx_cpu",
    "tensorrt_fp32",
    "tensorrt_fp16",
    "tensorrt_int8",
)

_ORT_DLLS_PRELOADED: bool = False


def normalize_image_size(
    img_size: Union[int, Sequence[int]],
) -> Tuple[int, int]:
    """Normalize ``int`` or ``(H, W)`` into a strict ``(height, width)`` int pair."""
    if isinstance(img_size, int):
        return (int(img_size), int(img_size))
    vals = tuple(int(v) for v in img_size)
    if len(vals) != 2 or vals[0] <= 0 or vals[1] <= 0:
        raise ValueError(f"Expected positive (H, W) image size, got {img_size!r}")
    return (vals[0], vals[1])


# =============================================================================
# Vectorized Preprocessing & Postprocessing
# =============================================================================


def preprocess_image(
    image: np.ndarray,
    input_size: Tuple[int, int],
    *,
    input_format: str = "rgb",
    mean: Sequence[float] = IMAGENET_MEAN,
    std: Sequence[float] = IMAGENET_STD,
) -> np.ndarray:
    """Fast vectorized preprocessing: color conversion + resize + ImageNet norm -> NCHW float32.

    Accepts RGB or BGR NumPy frames directly (e.g. from ROS 2 ``sensor_msgs/Image``
    ``bgr8`` / ``rgb8`` via ``cv_bridge`` or ``np.frombuffer``).

    Parameters
    ----------
    image:
        ``(H, W, 3)`` or ``(H, W, 4)`` uint8/float32 image, or ``(B, H, W, 3)`` batch.
    input_size:
        Target ``(height, width)`` expected by the network.
    input_format:
        One of ``"rgb"``, ``"bgr"``, ``"rgba"``, ``"bgra"``.
    mean, std:
        Channel-wise RGB normalization statistics.

    Returns
    -------
    np.ndarray
        Contiguous ``float32`` tensor of shape ``(B, 3, target_h, target_w)``
        (with ``B = 1`` for a single 3D frame).
    """
    arr = np.asarray(image)
    if arr.ndim == 4:
        return np.ascontiguousarray(
            np.concatenate(
                [
                    preprocess_image(
                        arr[i],
                        input_size,
                        input_format=input_format,
                        mean=mean,
                        std=std,
                    )
                    for i in range(arr.shape[0])
                ],
                axis=0,
            ),
            dtype=np.float32,
        )
    if arr.ndim != 3 or arr.shape[2] not in (3, 4):
        raise ValueError(
            f"Expected (H, W, 3|4) image or (B, H, W, 3|4) batch, got shape {arr.shape}"
        )

    fmt = input_format.lower()
    if fmt == "rgb":
        rgb = arr[..., :3]
    elif fmt == "rgba":
        rgb = arr[..., :3]
    elif fmt == "bgr":
        rgb = cv2.cvtColor(arr[..., :3], cv2.COLOR_BGR2RGB)
    elif fmt == "bgra":
        rgb = cv2.cvtColor(arr, cv2.COLOR_BGRA2RGB)
    else:
        raise ValueError(
            f"Unsupported input_format {input_format!r}. Expected 'rgb', 'bgr', 'rgba', or 'bgra'."
        )

    target_h, target_w = normalize_image_size(input_size)
    if rgb.shape[0] != target_h or rgb.shape[1] != target_w:
        rgb = cv2.resize(rgb, (target_w, target_h), interpolation=cv2.INTER_LINEAR)

    use_default_stats = (
        tuple(float(x) for x in mean) == IMAGENET_MEAN
        and tuple(float(x) for x in std) == IMAGENET_STD
    )

    if rgb.dtype == np.uint8:
        if use_default_stats:
            norm = rgb.astype(np.float32) * _IMAGENET_SCALE_U8 - _IMAGENET_OFFSET_U8
        else:
            m = np.asarray(mean, dtype=np.float32)
            s = np.asarray(std, dtype=np.float32)
            norm = rgb.astype(np.float32) * (1.0 / (255.0 * s)) - (m / s)
    else:
        rgb_f = rgb.astype(np.float32, copy=False)
        # Heuristic: float images with values > 1.5 are assumed [0, 255]
        if rgb_f.size > 0 and float(np.nanmax(rgb_f)) > 1.5:
            rgb_f = rgb_f * (1.0 / 255.0)
        m = _IMAGENET_MEAN_ARR if use_default_stats else np.asarray(mean, dtype=np.float32)
        s = _IMAGENET_STD_ARR if use_default_stats else np.asarray(std, dtype=np.float32)
        norm = (rgb_f - m) / s

    chw = np.transpose(norm, (2, 0, 1))  # (3, H, W)
    return np.ascontiguousarray(chw[None, ...], dtype=np.float32)


def _softmax_chw(logits_chw: np.ndarray) -> np.ndarray:
    """Numerically stable float32 softmax over channel axis 0 for ``(C, H, W)`` logits."""
    logits_f32 = np.asarray(logits_chw, dtype=np.float32)
    max_val = np.max(logits_f32, axis=0, keepdims=True)
    exp_l = np.exp(logits_f32 - max_val)
    denom = np.sum(exp_l, axis=0, keepdims=True)
    return exp_l / np.maximum(denom, 1e-12)


def _normalize_logits_to_chw(
    logits: np.ndarray,
    *,
    output_size: Optional[Tuple[int, int]] = None,
) -> np.ndarray:
    """Normalize ``(1, C, H, W)`` or ``(C, H, W)`` logits to float32 ``(C, H', W')``."""
    arr = np.asarray(logits, dtype=np.float32)
    if arr.ndim == 4:
        if arr.shape[0] != 1:
            raise ValueError(
                f"postprocess_logits expects batch size 1 or 3D (C, H, W), got {arr.shape}"
            )
        arr = arr[0]
    elif arr.ndim != 3:
        raise ValueError(f"Expected 3D (C, H, W) or 4D (1, C, H, W) logits, got shape {arr.shape}")

    if output_size is not None:
        out_h, out_w = normalize_image_size(output_size)
        if arr.shape[1] != out_h or arr.shape[2] != out_w:
            hwc = np.transpose(arr, (1, 2, 0))
            resized = cv2.resize(hwc, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
            if resized.ndim == 2:
                resized = resized[..., None]
            arr = np.transpose(resized, (2, 0, 1))
    return arr


def expected_valid_traversability_cost(
    logits: np.ndarray,
    *,
    class_costs: Optional[np.ndarray] = None,
    output_size: Optional[Tuple[int, int]] = None,
) -> np.ndarray:
    """Compute continuous expected traversability cost over non-ignore classes ``(cost >= 0)``.

    For the unified 7-class taxonomy, computes:

    .. math::
        \\hat{c}(y, x) = \\frac{\\sum_{k=1}^{6} p_k(y, x) \\cdot c_k}{\\sum_{k=1}^{6} p_k(y, x)}

    which is guaranteed to lie in ``[0.0, 100.0]`` for every pixel. Useful for
    evaluating Cost MAE on non-sky ground-truth pixels without ``-1`` contamination.
    """
    logits_chw = _normalize_logits_to_chw(logits, output_size=output_size)
    probs = _softmax_chw(logits_chw)

    costs = CLASS_COSTS if class_costs is None else np.asarray(class_costs, dtype=np.float32)
    if costs.shape != (logits_chw.shape[0],):
        raise ValueError(
            f"class_costs length ({costs.shape}) must match logit channels ({logits_chw.shape[0]})"
        )

    valid_mask = costs >= 0.0
    if not np.any(valid_mask):
        return np.full(logits_chw.shape[1:], -1.0, dtype=np.float32)

    valid_probs = probs[valid_mask]
    valid_costs = costs[valid_mask]
    valid_mass = np.sum(valid_probs, axis=0)
    weighted = np.einsum("c,chw->hw", valid_costs, valid_probs)
    expected = weighted / np.maximum(valid_mass, 1e-8)
    lo = float(np.min(valid_costs))
    hi = float(np.max(valid_costs))
    return np.clip(expected, lo, hi).astype(np.float32, copy=False)


def postprocess_logits(
    logits: np.ndarray,
    *,
    class_costs: Optional[np.ndarray] = None,
    output_size: Optional[Tuple[int, int]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert raw network logits into ``(class_ids, confidence, traversability_cost)``.

    Parameters
    ----------
    logits:
        Raw float logits of shape ``(1, C, H, W)`` or ``(C, H, W)``.
    class_costs:
        1D array of length ``C`` mapping class IDs to traversability costs
        (defaults to ``taxonomy.TRAVERSABILITY_COSTS`` = ``[-1, 0, 12, 38, 74, 100, 100]``).
        Negative entries indicate non-ground/ignore classes (``sky_void`` -> ``-1.0``).
    output_size:
        Optional target ``(out_h, out_w)``; when supplied, logits are bilinearly
        upsampled prior to softmax/argmax so edges stay smooth at camera resolution.

    Returns
    -------
    class_ids : np.ndarray
        ``uint8`` array of shape ``(H, W)`` with argmax class IDs in ``[0, C-1]``.
    confidence : np.ndarray
        ``float32`` array of shape ``(H, W)`` with max softmax probability in ``[0.0, 1.0]``.
    traversability_cost : np.ndarray
        ``float32`` array of shape ``(H, W)`` with ``-1.0`` where ``class_costs[class_ids] < 0``
        (``sky_void``) and continuous conditional expected cost in ``[0.0, 100.0]`` elsewhere.
    """
    logits_chw = _normalize_logits_to_chw(logits, output_size=output_size)
    probs = _softmax_chw(logits_chw)

    class_ids = np.argmax(probs, axis=0).astype(np.uint8)
    confidence = np.clip(np.max(probs, axis=0), 0.0, 1.0).astype(np.float32)

    costs = CLASS_COSTS if class_costs is None else np.asarray(class_costs, dtype=np.float32)
    if costs.shape != (logits_chw.shape[0],):
        raise ValueError(
            f"class_costs length ({costs.shape}) must match logit channels ({logits_chw.shape[0]})"
        )

    valid_mask = costs >= 0.0
    if not np.any(valid_mask):
        trav_cost = np.full(class_ids.shape, -1.0, dtype=np.float32)
    else:
        valid_probs = probs[valid_mask]
        valid_costs = costs[valid_mask]
        valid_mass = np.sum(valid_probs, axis=0)
        weighted = np.einsum("c,chw->hw", valid_costs, valid_probs)
        expected_valid = np.clip(
            weighted / np.maximum(valid_mass, 1e-8),
            float(np.min(valid_costs)),
            float(np.max(valid_costs)),
        ).astype(np.float32)
        ignore_pixels = costs[class_ids] < 0.0
        trav_cost = np.where(ignore_pixels, np.float32(-1.0), expected_valid).astype(np.float32)

    return class_ids, confidence, trav_cost


@dataclass
class SegmentationResult:
    """Structured inference result returned by :meth:`BaseSegmenter.predict_full`."""

    class_ids: np.ndarray            # uint8 (H, W)
    confidence: np.ndarray           # float32 (H, W) in [0, 1]
    traversability_cost: np.ndarray  # float32 (H, W), -1.0 for sky_void, [0, 100] otherwise
    logits: Optional[np.ndarray] = None  # optional float32 (C, H, W)
    inference_ms: float = 0.0        # pure backend forward time (ms)

    def as_tuple(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        return (self.class_ids, self.confidence, self.traversability_cost)


# =============================================================================
# Zero-pycuda, Zero-PyTorch CUDA Runtime Wrapper (cuda-python / ctypes libcudart)
# =============================================================================


@dataclass
class CudaStream:
    """Thin wrapper pairing a native stream handle with its integer pointer for TRT v3."""

    raw: Any
    ptr: int

    def __int__(self) -> int:
        return self.ptr


class CudaRuntime:
    """Minimal CUDA runtime wrapper supporting ``cuda-python`` and ``ctypes`` ``libcudart``.

    Eliminates both ``pycuda`` and ``torch`` dependencies for TensorRT inference
    and INT8 calibration.
    """

    def __init__(self, backend: str = "auto") -> None:
        self._mode: str = ""
        self._cudart: Any = None
        self._lib: Any = None
        self._torch: Any = None
        self._torch_buffers: Dict[int, Any] = {}

        if backend == "auto":
            if self._try_init_cuda_python():
                return
            if self._try_init_ctypes():
                return
            if self._try_init_torch():
                return
            raise RuntimeError(
                "No CUDA runtime backend available (tried cuda.bindings.runtime, "
                "ctypes libcudart, and torch.cuda)."
            )
        if backend == "cuda_python":
            if not self._try_init_cuda_python():
                raise RuntimeError("cuda.bindings.runtime is not available.")
        elif backend == "ctypes":
            if not self._try_init_ctypes():
                raise RuntimeError("libcudart shared library could not be loaded via ctypes.")
        elif backend == "torch":
            if not self._try_init_torch():
                raise RuntimeError("PyTorch CUDA runtime is not available.")
        else:
            raise ValueError(f"Unknown CudaRuntime backend: {backend!r}")

    @property
    def mode(self) -> str:
        return self._mode

    def _try_init_cuda_python(self) -> bool:
        try:
            from cuda.bindings import runtime as cudart  # type: ignore

            # Verify core callables exist
            for fn in (
                "cudaMalloc",
                "cudaFree",
                "cudaMemcpy",
                "cudaMemcpyAsync",
                "cudaStreamCreate",
                "cudaStreamSynchronize",
                "cudaStreamDestroy",
            ):
                if not hasattr(cudart, fn):
                    return False
            self._cudart = cudart
            self._mode = "cuda_python"
            return True
        except Exception:
            return False

    def _try_init_ctypes(self) -> bool:
        candidates = [
            "libcudart.so.12",
            "libcudart.so",
            "libcudart.so.13",
            "libcudart.so.11.0",
        ]
        # Search venv nvidia wheels and common CUDA / Jetson library directories
        search_globs = [
            f"{sys.prefix}/lib/python*/site-packages/nvidia/cuda_runtime/lib/libcudart.so*",
            f"{sys.prefix}/lib/python*/site-packages/nvidia/cu13/lib/libcudart.so*",
            "/usr/local/cuda/lib64/libcudart.so*",
            "/usr/local/cuda-12*/lib64/libcudart.so*",
            "/usr/lib/aarch64-linux-gnu/libcudart.so*",
            "/usr/lib/x86_64-linux-gnu/libcudart.so*",
        ]
        for pattern in search_globs:
            candidates.extend(sorted(glob.glob(pattern)))

        lib = None
        for cand in candidates:
            try:
                lib = ctypes.CDLL(cand)
                break
            except OSError:
                continue
        if lib is None:
            return False

        # Configure strict 64-bit signatures so pointers are never truncated
        lib.cudaMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
        lib.cudaMalloc.restype = ctypes.c_int

        lib.cudaFree.argtypes = [ctypes.c_void_p]
        lib.cudaFree.restype = ctypes.c_int

        lib.cudaMemcpy.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_int,
        ]
        lib.cudaMemcpy.restype = ctypes.c_int

        lib.cudaMemcpyAsync.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        lib.cudaMemcpyAsync.restype = ctypes.c_int

        lib.cudaStreamCreate.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
        lib.cudaStreamCreate.restype = ctypes.c_int

        lib.cudaStreamSynchronize.argtypes = [ctypes.c_void_p]
        lib.cudaStreamSynchronize.restype = ctypes.c_int

        lib.cudaStreamDestroy.argtypes = [ctypes.c_void_p]
        lib.cudaStreamDestroy.restype = ctypes.c_int

        lib.cudaDeviceSynchronize.argtypes = []
        lib.cudaDeviceSynchronize.restype = ctypes.c_int

        lib.cudaMemGetInfo.argtypes = [
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.POINTER(ctypes.c_size_t),
        ]
        lib.cudaMemGetInfo.restype = ctypes.c_int

        self._lib = lib
        self._mode = "ctypes"
        return True

    def _try_init_torch(self) -> bool:
        try:
            import torch

            if not torch.cuda.is_available():
                return False
            self._torch = torch
            self._mode = "torch"
            return True
        except Exception:
            return False

    def _check_err(self, err: Any, op: str) -> None:
        if isinstance(err, tuple):
            err = err[0]
        if self._mode == "cuda_python":
            if err != self._cudart.cudaError_t.cudaSuccess:
                raise RuntimeError(f"CUDA error in {op}: {err}")
        elif self._mode == "ctypes":
            if int(err) != 0:
                raise RuntimeError(f"CUDA error in {op}: code {int(err)}")

    def alloc(self, nbytes: int) -> int:
        """Allocate ``nbytes`` of device memory and return its 64-bit integer pointer."""
        size = max(1, int(nbytes))
        if self._mode == "cuda_python":
            err, ptr = self._cudart.cudaMalloc(size)
            self._check_err(err, f"cudaMalloc({size})")
            return int(ptr)
        if self._mode == "ctypes":
            ptr = ctypes.c_void_p()
            err = self._lib.cudaMalloc(ctypes.byref(ptr), ctypes.c_size_t(size))
            self._check_err(err, f"cudaMalloc({size})")
            return int(ptr.value or 0)
        # torch fallback
        buf = self._torch.empty(size, dtype=self._torch.uint8, device="cuda")
        ptr_int = int(buf.data_ptr())
        self._torch_buffers[ptr_int] = buf
        return ptr_int

    def free(self, ptr: int) -> None:
        """Free a previously allocated device pointer."""
        if not ptr:
            return
        if self._mode == "cuda_python":
            err = self._cudart.cudaFree(int(ptr))[0]
            self._check_err(err, "cudaFree")
        elif self._mode == "ctypes":
            err = self._lib.cudaFree(ctypes.c_void_p(int(ptr)))
            self._check_err(err, "cudaFree")
        else:
            self._torch_buffers.pop(int(ptr), None)

    def create_stream(self) -> CudaStream:
        """Create a CUDA stream wrapped as :class:`CudaStream`."""
        if self._mode == "cuda_python":
            err, stream = self._cudart.cudaStreamCreate()
            self._check_err(err, "cudaStreamCreate")
            return CudaStream(raw=stream, ptr=int(stream))
        if self._mode == "ctypes":
            stream = ctypes.c_void_p()
            err = self._lib.cudaStreamCreate(ctypes.byref(stream))
            self._check_err(err, "cudaStreamCreate")
            return CudaStream(raw=stream, ptr=int(stream.value or 0))
        stream = self._torch.cuda.Stream()
        return CudaStream(raw=stream, ptr=int(stream.cuda_stream))

    def synchronize_stream(self, stream: CudaStream) -> None:
        if self._mode == "cuda_python":
            err = self._cudart.cudaStreamSynchronize(stream.raw)[0]
            self._check_err(err, "cudaStreamSynchronize")
        elif self._mode == "ctypes":
            err = self._lib.cudaStreamSynchronize(ctypes.c_void_p(stream.ptr))
            self._check_err(err, "cudaStreamSynchronize")
        else:
            stream.raw.synchronize()

    def destroy_stream(self, stream: CudaStream) -> None:
        if self._mode == "cuda_python":
            err = self._cudart.cudaStreamDestroy(stream.raw)[0]
            self._check_err(err, "cudaStreamDestroy")
        elif self._mode == "ctypes":
            err = self._lib.cudaStreamDestroy(ctypes.c_void_p(stream.ptr))
            self._check_err(err, "cudaStreamDestroy")
        else:
            # PyTorch stream objects are garbage-collected
            pass

    def device_synchronize(self) -> None:
        if self._mode == "cuda_python":
            err = self._cudart.cudaDeviceSynchronize()[0]
            self._check_err(err, "cudaDeviceSynchronize")
        elif self._mode == "ctypes":
            err = self._lib.cudaDeviceSynchronize()
            self._check_err(err, "cudaDeviceSynchronize")
        else:
            self._torch.cuda.synchronize()

    def memcpy_htod(
        self,
        dst_dev_ptr: int,
        src_host: np.ndarray,
        stream: Optional[CudaStream] = None,
    ) -> None:
        """Copy contiguous host NumPy array to device memory."""
        arr = np.ascontiguousarray(src_host)
        nbytes = int(arr.nbytes)
        src_ptr = int(arr.ctypes.data)
        if self._mode == "cuda_python":
            kind = self._cudart.cudaMemcpyKind.cudaMemcpyHostToDevice
            if stream is None:
                err = self._cudart.cudaMemcpy(int(dst_dev_ptr), src_ptr, nbytes, kind)[0]
            else:
                err = self._cudart.cudaMemcpyAsync(
                    int(dst_dev_ptr), src_ptr, nbytes, kind, stream.raw
                )[0]
            self._check_err(err, "cudaMemcpy H2D")
        elif self._mode == "ctypes":
            kind_h2d = 1
            if stream is None:
                err = self._lib.cudaMemcpy(
                    ctypes.c_void_p(int(dst_dev_ptr)),
                    ctypes.c_void_p(src_ptr),
                    ctypes.c_size_t(nbytes),
                    kind_h2d,
                )
            else:
                err = self._lib.cudaMemcpyAsync(
                    ctypes.c_void_p(int(dst_dev_ptr)),
                    ctypes.c_void_p(src_ptr),
                    ctypes.c_size_t(nbytes),
                    kind_h2d,
                    ctypes.c_void_p(stream.ptr),
                )
            self._check_err(err, "cudaMemcpy H2D")
        else:
            buf = self._torch_buffers[int(dst_dev_ptr)]
            host_u8 = self._torch.from_numpy(arr.view(np.uint8).ravel())
            if stream is not None:
                with self._torch.cuda.stream(stream.raw):
                    buf[:nbytes].copy_(host_u8, non_blocking=True)
            else:
                buf[:nbytes].copy_(host_u8, non_blocking=False)

    def memcpy_dtoh(
        self,
        dst_host: np.ndarray,
        src_dev_ptr: int,
        stream: Optional[CudaStream] = None,
    ) -> None:
        """Copy device memory into a pre-allocated contiguous host NumPy array."""
        if not dst_host.flags["C_CONTIGUOUS"]:
            raise ValueError("dst_host must be a C-contiguous NumPy array")
        nbytes = int(dst_host.nbytes)
        dst_ptr = int(dst_host.ctypes.data)
        if self._mode == "cuda_python":
            kind = self._cudart.cudaMemcpyKind.cudaMemcpyDeviceToHost
            if stream is None:
                err = self._cudart.cudaMemcpy(dst_ptr, int(src_dev_ptr), nbytes, kind)[0]
            else:
                err = self._cudart.cudaMemcpyAsync(
                    dst_ptr, int(src_dev_ptr), nbytes, kind, stream.raw
                )[0]
            self._check_err(err, "cudaMemcpy D2H")
        elif self._mode == "ctypes":
            kind_d2h = 2
            if stream is None:
                err = self._lib.cudaMemcpy(
                    ctypes.c_void_p(dst_ptr),
                    ctypes.c_void_p(int(src_dev_ptr)),
                    ctypes.c_size_t(nbytes),
                    kind_d2h,
                )
            else:
                err = self._lib.cudaMemcpyAsync(
                    ctypes.c_void_p(dst_ptr),
                    ctypes.c_void_p(int(src_dev_ptr)),
                    ctypes.c_size_t(nbytes),
                    kind_d2h,
                    ctypes.c_void_p(stream.ptr),
                )
            self._check_err(err, "cudaMemcpy D2H")
        else:
            buf = self._torch_buffers[int(src_dev_ptr)]
            host_u8 = self._torch.from_numpy(dst_host.view(np.uint8).ravel())
            if stream is not None:
                with self._torch.cuda.stream(stream.raw):
                    host_u8.copy_(buf[:nbytes], non_blocking=True)
            else:
                host_u8.copy_(buf[:nbytes], non_blocking=False)

    def mem_get_info(self) -> Tuple[int, int]:
        """Return ``(free_bytes, total_bytes)`` on the active CUDA device."""
        if self._mode == "cuda_python":
            err, free_b, total_b = self._cudart.cudaMemGetInfo()
            self._check_err(err, "cudaMemGetInfo")
            return (int(free_b), int(total_b))
        if self._mode == "ctypes":
            free_b = ctypes.c_size_t()
            total_b = ctypes.c_size_t()
            err = self._lib.cudaMemGetInfo(ctypes.byref(free_b), ctypes.byref(total_b))
            self._check_err(err, "cudaMemGetInfo")
            return (int(free_b.value), int(total_b.value))
        free_b, total_b = self._torch.cuda.mem_get_info()
        return (int(free_b), int(total_b))


class CudaDeviceBuffer:
    """RAII wrapper for a single CUDA device allocation backed by :class:`CudaRuntime`."""

    def __init__(self, nbytes: int, runtime: Optional[CudaRuntime] = None) -> None:
        self.runtime = runtime if runtime is not None else CudaRuntime()
        self.nbytes = max(1, int(nbytes))
        self.ptr: int = self.runtime.alloc(self.nbytes)

    def copy_from_host(self, arr: np.ndarray, stream: Optional[CudaStream] = None) -> None:
        if arr.nbytes > self.nbytes:
            raise ValueError(
                f"Host array ({arr.nbytes} B) exceeds device buffer capacity ({self.nbytes} B)"
            )
        self.runtime.memcpy_htod(self.ptr, arr, stream=stream)

    def copy_to_host(self, arr: np.ndarray, stream: Optional[CudaStream] = None) -> None:
        if arr.nbytes > self.nbytes:
            raise ValueError(
                f"Host array ({arr.nbytes} B) exceeds device buffer capacity ({self.nbytes} B)"
            )
        self.runtime.memcpy_dtoh(arr, self.ptr, stream=stream)

    def free(self) -> None:
        if self.ptr:
            ptr = self.ptr
            self.ptr = 0
            try:
                self.runtime.free(ptr)
            except Exception:
                pass

    def __int__(self) -> int:
        return self.ptr

    def __del__(self) -> None:
        self.free()


# =============================================================================
# Unified Segmenter Interface & Concrete Backends
# =============================================================================


def preload_ort_cuda_dlls() -> None:
    """Call ``onnxruntime.preload_dlls()`` once per process so CUDA/cuDNN wheels resolve."""
    global _ORT_DLLS_PRELOADED
    if _ORT_DLLS_PRELOADED:
        return
    import onnxruntime as ort

    if hasattr(ort, "preload_dlls"):
        ort.preload_dlls()
    _ORT_DLLS_PRELOADED = True


class BaseSegmenter(abc.ABC):
    """Unified inference interface across PyTorch, ONNX Runtime, and TensorRT backends."""

    def __init__(
        self,
        *,
        backend_name: str,
        input_size: Tuple[int, int],
        num_classes: int = NUM_CLASSES,
        artifact_path: Optional[Union[str, Path]] = None,
        class_costs: Optional[np.ndarray] = None,
    ) -> None:
        self.backend_name = backend_name
        self.input_size = normalize_image_size(input_size)
        self.num_classes = int(num_classes)
        self.artifact_path = Path(artifact_path) if artifact_path is not None else None
        self.class_costs = (
            CLASS_COSTS if class_costs is None else np.asarray(class_costs, dtype=np.float32)
        )

    @abc.abstractmethod
    def predict_logits(self, input_nchw: np.ndarray) -> np.ndarray:
        """Run forward pass on normalized NCHW float32 tensor -> ``(B, C, H, W)`` float32 logits."""

    def synchronize(self) -> None:
        """Block until any asynchronous GPU execution has completed."""

    def close(self) -> None:
        """Release any allocated GPU buffers or runtime handles."""

    def __enter__(self) -> "BaseSegmenter":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def predict(
        self,
        image: np.ndarray,
        *,
        input_format: str = "rgb",
        output_size: Optional[Tuple[int, int]] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Run end-to-end segmentation on a single RGB or BGR NumPy image.

        Returns
        -------
        tuple of ``(class_ids uint8 [H,W], confidence float32 [H,W], traversability_cost float32 [H,W])``
        """
        res = self.predict_full(
            image,
            input_format=input_format,
            output_size=output_size,
            return_logits=False,
        )
        return res.as_tuple()

    def predict_full(
        self,
        image: np.ndarray,
        *,
        input_format: str = "rgb",
        output_size: Optional[Tuple[int, int]] = None,
        return_logits: bool = False,
    ) -> SegmentationResult:
        """Run end-to-end segmentation returning a structured :class:`SegmentationResult`."""
        x = preprocess_image(image, self.input_size, input_format=input_format)
        t0 = time.perf_counter()
        logits = self.predict_logits(x)
        self.synchronize()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        class_ids, confidence, trav_cost = postprocess_logits(
            logits,
            class_costs=self.class_costs,
            output_size=output_size,
        )
        return SegmentationResult(
            class_ids=class_ids,
            confidence=confidence,
            traversability_cost=trav_cost,
            logits=logits[0] if (return_logits and logits.ndim == 4) else (logits if return_logits else None),
            inference_ms=elapsed_ms,
        )


class ONNXSegmenter(BaseSegmenter):
    """Zero-PyTorch ONNX Runtime segmenter supporting ``onnx_gpu`` and ``onnx_cpu``."""

    def __init__(
        self,
        model_path: Union[str, Path],
        *,
        device: str = "cuda",
        input_size: Optional[Tuple[int, int]] = None,
        num_classes: int = NUM_CLASSES,
        device_id: int = 0,
        intra_op_num_threads: Optional[int] = None,
        require_gpu: bool = False,
        class_costs: Optional[np.ndarray] = None,
    ) -> None:
        import onnxruntime as ort

        path = Path(model_path)
        if not path.is_file():
            raise FileNotFoundError(f"ONNX model not found: {path}")

        dev = device.lower()
        if dev not in ("cuda", "gpu", "cpu"):
            raise ValueError(f"Invalid ONNXSegmenter device {device!r}; expected 'cuda' or 'cpu'.")

        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if intra_op_num_threads is not None:
            sess_opts.intra_op_num_threads = int(intra_op_num_threads)

        if dev in ("cuda", "gpu"):
            preload_ort_cuda_dlls()
            providers: list[Any] = [
                ("CUDAExecutionProvider", {"device_id": int(device_id)}),
                "CPUExecutionProvider",
            ]
            backend_name = "onnx_gpu"
        else:
            providers = ["CPUExecutionProvider"]
            backend_name = "onnx_cpu"

        self.session = ort.InferenceSession(str(path), sess_options=sess_opts, providers=providers)
        self.active_providers = list(self.session.get_providers())
        if dev in ("cuda", "gpu") and require_gpu and "CUDAExecutionProvider" not in self.active_providers:
            raise RuntimeError(
                f"CUDAExecutionProvider requested for {path}, but active providers are "
                f"{self.active_providers}"
            )

        in_meta = self.session.get_inputs()[0]
        out_meta = self.session.get_outputs()[0]
        self.input_name: str = in_meta.name
        self.output_name: str = out_meta.name

        inferred_size = self._infer_hw(in_meta.shape)
        resolved_size = input_size if input_size is not None else inferred_size
        if resolved_size is None:
            raise ValueError(
                f"ONNX input '{self.input_name}' has dynamic spatial shape {in_meta.shape}; "
                "please pass input_size=(H, W) explicitly."
            )

        inferred_classes = (
            int(out_meta.shape[1])
            if len(out_meta.shape) >= 2 and isinstance(out_meta.shape[1], int) and out_meta.shape[1] > 0
            else int(num_classes)
        )

        self._cuda_runtime: Optional[CudaRuntime] = None
        if "CUDAExecutionProvider" in self.active_providers:
            try:
                self._cuda_runtime = CudaRuntime()
            except Exception:
                self._cuda_runtime = None

        super().__init__(
            backend_name=backend_name,
            input_size=resolved_size,
            num_classes=inferred_classes,
            artifact_path=path,
            class_costs=class_costs,
        )

    @staticmethod
    def _infer_hw(shape: Sequence[Any]) -> Optional[Tuple[int, int]]:
        if len(shape) == 4 and isinstance(shape[2], int) and isinstance(shape[3], int):
            if shape[2] > 0 and shape[3] > 0:
                return (int(shape[2]), int(shape[3]))
        return None

    def predict_logits(self, input_nchw: np.ndarray) -> np.ndarray:
        x = np.ascontiguousarray(input_nchw, dtype=np.float32)
        outputs = self.session.run([self.output_name], {self.input_name: x})
        return np.asarray(outputs[0], dtype=np.float32)

    def synchronize(self) -> None:
        if self._cuda_runtime is not None:
            self._cuda_runtime.device_synchronize()

    def close(self) -> None:
        self.session = None


class TensorRTSegmenter(BaseSegmenter):
    """Zero-PyTorch, zero-``pycuda`` TensorRT 10.x ``execute_async_v3`` segmenter.

    Pre-allocates persistent device input/output buffers and a dedicated CUDA stream
    so per-frame inference performs zero dynamic GPU allocations — suitable for
    6-30 Hz ROS 2 deployment on 4 GB Jetson Orin Nano and desktop RTX GPUs.
    """

    def __init__(
        self,
        engine_path: Union[str, Path],
        *,
        input_size: Optional[Tuple[int, int]] = None,
        num_classes: int = NUM_CLASSES,
        backend_label: str = "tensorrt_fp16",
        cuda_runtime: Optional[CudaRuntime] = None,
        log_severity: str = "WARNING",
        class_costs: Optional[np.ndarray] = None,
    ) -> None:
        import tensorrt as trt

        path = Path(engine_path)
        if not path.is_file():
            raise FileNotFoundError(f"TensorRT engine not found: {path}")

        self._trt = trt
        severity_map = {
            "VERBOSE": trt.Logger.VERBOSE,
            "INFO": trt.Logger.INFO,
            "WARNING": trt.Logger.WARNING,
            "ERROR": trt.Logger.ERROR,
        }
        self._logger = trt.Logger(severity_map.get(log_severity.upper(), trt.Logger.WARNING))
        self._runtime = trt.Runtime(self._logger)

        engine_bytes = path.read_bytes()
        self.engine = self._runtime.deserialize_cuda_engine(engine_bytes)
        if self.engine is None:
            raise RuntimeError(f"Failed to deserialize TensorRT engine from {path}")

        self.context = self.engine.create_execution_context()
        if self.context is None:
            raise RuntimeError(f"Failed to create TensorRT execution context for {path}")

        self.cuda_runtime = cuda_runtime if cuda_runtime is not None else CudaRuntime()
        self._stream: Optional[CudaStream] = self.cuda_runtime.create_stream()

        # Inspect IO tensors via TensorRT 10.x tensor-name API
        self.input_name: str = ""
        self.output_name: str = ""
        for idx in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(idx)
            mode = self.engine.get_tensor_mode(name)
            if mode == trt.TensorIOMode.INPUT and not self.input_name:
                self.input_name = name
            elif mode == trt.TensorIOMode.OUTPUT and not self.output_name:
                self.output_name = name

        if not self.input_name or not self.output_name:
            raise RuntimeError(
                f"Engine {path} must expose at least 1 INPUT and 1 OUTPUT tensor "
                f"(found input={self.input_name!r}, output={self.output_name!r})."
            )

        raw_in_shape = tuple(int(d) for d in self.engine.get_tensor_shape(self.input_name))
        if any(d <= 0 for d in raw_in_shape):
            if input_size is None:
                raise ValueError(
                    f"TensorRT engine input '{self.input_name}' has dynamic shape {raw_in_shape}; "
                    "pass input_size=(H, W) explicitly."
                )
            h, w = normalize_image_size(input_size)
            resolved_in_shape = (1, 3, h, w)
            if not self.context.set_input_shape(self.input_name, resolved_in_shape):
                raise RuntimeError(
                    f"Failed to set TensorRT dynamic input shape {resolved_in_shape}"
                )
        else:
            resolved_in_shape = raw_in_shape

        resolved_out_shape = tuple(int(d) for d in self.context.get_tensor_shape(self.output_name))
        if any(d <= 0 for d in resolved_out_shape):
            resolved_out_shape = tuple(int(d) for d in self.engine.get_tensor_shape(self.output_name))

        self.input_shape: Tuple[int, ...] = resolved_in_shape
        self.output_shape: Tuple[int, ...] = resolved_out_shape
        self.input_dtype: np.dtype = np.dtype(trt.nptype(self.engine.get_tensor_dtype(self.input_name)))
        self.output_dtype: np.dtype = np.dtype(trt.nptype(self.engine.get_tensor_dtype(self.output_name)))

        in_nbytes = int(np.prod(self.input_shape)) * self.input_dtype.itemsize
        out_nbytes = int(np.prod(self.output_shape)) * self.output_dtype.itemsize

        self._input_buf: Optional[CudaDeviceBuffer] = CudaDeviceBuffer(in_nbytes, self.cuda_runtime)
        self._output_buf: Optional[CudaDeviceBuffer] = CudaDeviceBuffer(out_nbytes, self.cuda_runtime)
        self._host_output: np.ndarray = np.empty(self.output_shape, dtype=self.output_dtype)

        # Bind tensor device addresses once (persistent zero-alloc execution)
        self.context.set_tensor_address(self.input_name, int(self._input_buf))
        self.context.set_tensor_address(self.output_name, int(self._output_buf))

        resolved_hw = (int(self.input_shape[2]), int(self.input_shape[3]))
        resolved_classes = (
            int(self.output_shape[1]) if len(self.output_shape) >= 2 else int(num_classes)
        )
        super().__init__(
            backend_name=backend_label,
            input_size=resolved_hw,
            num_classes=resolved_classes,
            artifact_path=path,
            class_costs=class_costs,
        )

    @property
    def engine_device_memory_mb(self) -> float:
        """Return TensorRT engine activation/scratch device memory footprint in MiB."""
        if self.engine is None:
            return 0.0
        nbytes = getattr(self.engine, "device_memory_size_v2", None)
        if nbytes is None:
            nbytes = getattr(self.engine, "device_memory_size", 0)
        return float(nbytes) / (1024.0 * 1024.0)

    def predict_logits(self, input_nchw: np.ndarray) -> np.ndarray:
        if self._input_buf is None or self._output_buf is None or self._stream is None:
            raise RuntimeError("TensorRTSegmenter has been closed.")
        x = np.ascontiguousarray(input_nchw, dtype=self.input_dtype)
        if tuple(x.shape) != self.input_shape:
            raise ValueError(
                f"Input shape {tuple(x.shape)} does not match TensorRT engine input shape "
                f"{self.input_shape}"
            )
        self._input_buf.copy_from_host(x, stream=self._stream)
        self.context.set_tensor_address(self.input_name, int(self._input_buf))
        self.context.set_tensor_address(self.output_name, int(self._output_buf))
        ok = self.context.execute_async_v3(int(self._stream))
        if not ok:
            raise RuntimeError("TensorRT execute_async_v3 returned False.")
        self._output_buf.copy_to_host(self._host_output, stream=self._stream)
        self.cuda_runtime.synchronize_stream(self._stream)
        return self._host_output.astype(np.float32, copy=True)

    def synchronize(self) -> None:
        if self._stream is not None:
            self.cuda_runtime.synchronize_stream(self._stream)

    def close(self) -> None:
        if self._input_buf is not None:
            self._input_buf.free()
            self._input_buf = None
        if self._output_buf is not None:
            self._output_buf.free()
            self._output_buf = None
        if self._stream is not None:
            try:
                self.cuda_runtime.destroy_stream(self._stream)
            except Exception:
                pass
            self._stream = None
        self.context = None
        self.engine = None
        self._runtime = None

    def __del__(self) -> None:
        self.close()


def load_pytorch_checkpoint(
    checkpoint_path: Union[str, Path],
    *,
    device: str = "cpu",
    arch: Optional[str] = None,
    num_classes: Optional[int] = None,
    img_size: Optional[Union[int, Sequence[int]]] = None,
) -> Tuple[Any, Dict[str, Any]]:
    """Load a training ``.pth`` checkpoint via ``offroad_ml.models.build_model``.

    Follows the shared model factory contract:
    ``{'arch': str, 'num_classes': 7, 'img_size': [384, 512], 'state_dict': ..., ...}``
    """
    import torch

    from offroad_ml.models import build_model

    path = Path(checkpoint_path)
    if not path.is_file():
        raise FileNotFoundError(f"PyTorch checkpoint not found: {path}")

    ckpt = torch.load(str(path), map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict):
        raise ValueError(f"Expected checkpoint dict in {path}, got {type(ckpt).__name__}")

    resolved_arch = arch or ckpt.get("arch")
    if not resolved_arch:
        raise ValueError(
            f"Checkpoint {path} is missing 'arch' key; pass arch explicitly."
        )
    resolved_classes = int(num_classes if num_classes is not None else ckpt.get("num_classes", NUM_CLASSES))
    raw_size = img_size if img_size is not None else ckpt.get("img_size", [384, 512])
    resolved_hw = normalize_image_size(raw_size)

    model = build_model(arch=str(resolved_arch), num_classes=resolved_classes, pretrained=False)

    state_dict = ckpt.get("state_dict") or ckpt.get("model_state_dict") or ckpt
    if any(k.startswith("module.") for k in state_dict.keys()):
        state_dict = {
            (k[len("module.") :] if k.startswith("module.") else k): v
            for k, v in state_dict.items()
        }
    model.load_state_dict(state_dict, strict=True)
    model.to(device)
    model.eval()

    meta: Dict[str, Any] = {
        "checkpoint_path": str(path),
        "arch": str(resolved_arch),
        "num_classes": resolved_classes,
        "img_size": list(resolved_hw),
        "val_metrics": ckpt.get("val_metrics"),
        "class_names": ckpt.get("class_names"),
    }
    return model, meta


class PyTorchSegmenter(BaseSegmenter):
    """PyTorch FP32 reference segmenter (lazily imports ``torch`` only when instantiated)."""

    def __init__(
        self,
        checkpoint_or_model: Union[str, Path, Any],
        *,
        device: str = "cuda",
        input_size: Optional[Tuple[int, int]] = None,
        num_classes: Optional[int] = None,
        arch: Optional[str] = None,
        class_costs: Optional[np.ndarray] = None,
    ) -> None:
        import torch

        self._torch = torch
        self.device = torch.device(device)
        artifact_path: Optional[Path] = None

        if isinstance(checkpoint_or_model, (str, Path)):
            artifact_path = Path(checkpoint_or_model)
            self.model, self.metadata = load_pytorch_checkpoint(
                artifact_path,
                device=str(self.device),
                arch=arch,
                num_classes=num_classes,
                img_size=input_size,
            )
            resolved_hw = normalize_image_size(self.metadata["img_size"])
            resolved_classes = int(self.metadata["num_classes"])
        else:
            if input_size is None:
                raise ValueError(
                    "input_size=(H, W) is required when initializing PyTorchSegmenter with an nn.Module."
                )
            self.model = checkpoint_or_model.to(self.device).eval()
            resolved_hw = normalize_image_size(input_size)
            resolved_classes = int(num_classes if num_classes is not None else NUM_CLASSES)
            self.metadata = {
                "arch": arch or type(self.model).__name__,
                "num_classes": resolved_classes,
                "img_size": list(resolved_hw),
            }

        super().__init__(
            backend_name="pytorch_fp32",
            input_size=resolved_hw,
            num_classes=resolved_classes,
            artifact_path=artifact_path,
            class_costs=class_costs,
        )

    def predict_logits(self, input_nchw: np.ndarray) -> np.ndarray:
        torch = self._torch
        x_np = np.ascontiguousarray(input_nchw, dtype=np.float32)
        with torch.inference_mode():
            x_t = torch.from_numpy(x_np).to(self.device, non_blocking=False)
            out = self.model(x_t)
            if hasattr(out, "logits"):
                out = out.logits
            return out.detach().float().cpu().numpy()

    def synchronize(self) -> None:
        if self.device.type == "cuda":
            self._torch.cuda.synchronize(self.device)

    def close(self) -> None:
        self.model = None


def create_segmenter(
    backend: str,
    model_path: Union[str, Path],
    **kwargs: Any,
) -> BaseSegmenter:
    """Factory creating a segmenter for any supported deployment backend.

    Parameters
    ----------
    backend:
        One of ``'pytorch_fp32'``, ``'onnx_gpu'``, ``'onnx_cpu'``,
        ``'tensorrt_fp32'``, ``'tensorrt_fp16'``, ``'tensorrt_int8'``.
    model_path:
        Path to ``.pth``, ``.onnx``, or ``.engine`` artifact.
    """
    b = backend.lower()
    if b == "pytorch_fp32":
        return PyTorchSegmenter(model_path, **kwargs)
    if b == "onnx_gpu":
        return ONNXSegmenter(model_path, device="cuda", **kwargs)
    if b == "onnx_cpu":
        return ONNXSegmenter(model_path, device="cpu", **kwargs)
    if b in ("tensorrt_fp32", "tensorrt_fp16", "tensorrt_int8"):
        return TensorRTSegmenter(model_path, backend_label=b, **kwargs)
    raise ValueError(
        f"Unsupported backend {backend!r}. Expected one of {SUPPORTED_BACKENDS}."
    )
