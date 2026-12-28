"""TensorRT 10.x engine builder (FP32 / FP16 / INT8) with zero-pycuda INT8 calibration.

Uses the TensorRT 10.16 Python API:
  - ``builder.build_serialized_network(network, config)``
  - ``config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, ...)``
  - ``trt.OnnxParser.parse_from_file(...)``
  - ``OffroadInt8EntropyCalibrator`` subclassing ``trt.IInt8EntropyCalibrator2``
    backed by :class:`offroad_ml.deploy.runtime.CudaDeviceBuffer` (``cuda-python``
    or ``ctypes`` ``libcudart`` — no ``pycuda`` required).
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from PIL import Image

from offroad_ml.deploy.runtime import (
    CudaDeviceBuffer,
    CudaRuntime,
    normalize_image_size,
    preprocess_image,
)

try:
    import tensorrt as _trt

    _CALIBRATOR_BASE: Any = _trt.IInt8EntropyCalibrator2
except Exception:  # pragma: no cover - fallback when TensorRT is not installed
    _trt = None
    _CALIBRATOR_BASE = object


IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".webp")


@dataclass
class TensorRTBuildReport:
    """Structured metadata describing a compiled TensorRT engine."""

    engine_path: str
    onnx_path: str
    precision: str
    input_size: Tuple[int, int]
    file_size_mb: float
    build_time_s: float
    workspace_mb: int
    trt_version: str
    calibration_samples: int = 0
    calibration_cache: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["input_size"] = list(self.input_size)
        return data


def _even_stride_sample(items: Sequence[Any], count: int) -> List[Any]:
    """Deterministically select ``count`` evenly-spaced items across ``items``."""
    n = len(items)
    if count <= 0 or n == 0:
        return []
    if count >= n:
        return list(items)
    indices = np.linspace(0, n - 1, num=count, dtype=np.int64)
    return [items[int(i)] for i in indices]


def collect_stratified_calibration_paths(
    *,
    data_root: Optional[Union[str, Path]] = None,
    calib_dir: Optional[Union[str, Path]] = None,
    sources: Sequence[str] = ("rugd", "rellis3d", "gazebo_sim"),
    split: str = "train",
    max_samples: int = 200,
    rellis_split_mode: str = "official",
) -> List[Path]:
    """Select representative off-road calibration frames stratified by source & sequence.

    Always draws from ``split="train"`` (never val/test) when ``data_root`` is
    provided so INT8 quantization calibration has zero evaluation leakage.
    """
    if calib_dir is not None:
        cdir = Path(calib_dir)
        if not cdir.is_dir():
            raise FileNotFoundError(f"Calibration image directory not found: {cdir}")
        all_imgs = sorted(
            p for p in cdir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
        if not all_imgs:
            raise ValueError(f"No calibration images found under {cdir}")
        # Stratify by parent subdirectory if present
        by_group: Dict[str, List[Path]] = defaultdict(list)
        for p in all_imgs:
            by_group[str(p.parent.relative_to(cdir))].append(p)
        return _stratify_grouped_paths(by_group, max_samples=max_samples)

    if data_root is None:
        raise ValueError("Provide either data_root or calib_dir for INT8 calibration frames.")

    from offroad_ml.datasets.offroad_dataset import (
        discover_gazebo_sim_samples,
        discover_rellis3d_samples,
        discover_rugd_samples,
    )

    root = Path(data_root)
    by_source_seq: Dict[str, Dict[str, List[Path]]] = {}
    for src in sources:
        src_l = src.lower()
        try:
            if src_l == "rugd":
                found = discover_rugd_samples(root / "rugd", split)
            elif src_l == "rellis3d":
                found = discover_rellis3d_samples(
                    root / "rellis3d", split, split_mode=rellis_split_mode
                )
            elif src_l == "gazebo_sim":
                found = discover_gazebo_sim_samples(root / "gazebo_sim", split)
            else:
                raise ValueError(f"Unknown dataset source: {src!r}")
        except FileNotFoundError:
            continue
        if not found:
            continue
        seq_map: Dict[str, List[Path]] = defaultdict(list)
        for sample in found:
            seq_map[sample.sequence].append(sample.image_path)
        by_source_seq[src_l] = seq_map

    if not by_source_seq:
        raise FileNotFoundError(
            f"No '{split}' samples discovered under {root} for sources={list(sources)}."
        )

    # Allocate quota equally across available domains, then evenly across sequences within each domain
    active_sources = sorted(by_source_seq.keys())
    base_quota = max_samples // len(active_sources)
    remainder = max_samples % len(active_sources)

    selected: List[Path] = []
    leftovers: List[Path] = []
    for idx, src_name in enumerate(active_sources):
        quota = base_quota + (1 if idx < remainder else 0)
        picked = _stratify_grouped_paths(by_source_seq[src_name], max_samples=quota)
        selected.extend(picked)
        picked_set = set(picked)
        for seq_paths in by_source_seq[src_name].values():
            for p in seq_paths:
                if p not in picked_set:
                    leftovers.append(p)

    # Top up from leftovers if a small domain had fewer samples than its equal share
    if len(selected) < max_samples and leftovers:
        needed = max_samples - len(selected)
        selected.extend(_even_stride_sample(leftovers, needed))

    return selected[:max_samples]


def _stratify_grouped_paths(
    grouped: Dict[str, List[Path]],
    *,
    max_samples: int,
) -> List[Path]:
    """Select up to ``max_samples`` paths evenly distributed across ``grouped`` buckets."""
    keys = sorted(k for k, v in grouped.items() if v)
    if not keys or max_samples <= 0:
        return []

    total_available = sum(len(grouped[k]) for k in keys)
    if total_available <= max_samples:
        out: List[Path] = []
        for k in keys:
            out.extend(grouped[k])
        return out

    # Round-robin / proportional base allocation across sequences
    quotas: Dict[str, int] = {k: 0 for k in keys}
    remaining = max_samples
    active = list(keys)
    while remaining > 0 and active:
        share = max(1, remaining // len(active))
        next_active: List[str] = []
        for k in active:
            if remaining <= 0:
                break
            cap = len(grouped[k]) - quotas[k]
            take = min(share, cap, remaining)
            quotas[k] += take
            remaining -= take
            if quotas[k] < len(grouped[k]):
                next_active.append(k)
        active = next_active

    selected: List[Path] = []
    for k in keys:
        selected.extend(_even_stride_sample(grouped[k], quotas[k]))
    return selected[:max_samples]


class OffroadInt8EntropyCalibrator(_CALIBRATOR_BASE):
    """TensorRT ``IInt8EntropyCalibrator2`` using zero-``pycuda`` CUDA device buffers.

    Accepts either on-disk RGB image paths (streamed lazily to keep host RAM tiny)
    or in-memory NumPy arrays (RGB uint8 ``(H, W, 3)`` or already-normalized
    ``(3, H, W)`` / ``(1, 3, H, W)`` float32 tensors).
    """

    def __init__(
        self,
        *,
        image_paths: Optional[Sequence[Union[str, Path]]] = None,
        arrays: Optional[Sequence[np.ndarray]] = None,
        input_size: Tuple[int, int] = (384, 512),
        batch_size: int = 1,
        cache_file: Optional[Union[str, Path]] = None,
        force_recalibrate: bool = False,
        cuda_runtime: Optional[CudaRuntime] = None,
    ) -> None:
        if _CALIBRATOR_BASE is not object:
            super().__init__()

        if image_paths is None and arrays is None:
            raise ValueError("Provide either image_paths or arrays to OffroadInt8EntropyCalibrator.")
        if image_paths is not None and arrays is not None:
            raise ValueError("Provide only one of image_paths or arrays, not both.")

        self.input_size = normalize_image_size(input_size)
        self.batch_size = max(1, int(batch_size))
        self.cache_file = Path(cache_file) if cache_file is not None else None
        self.force_recalibrate = bool(force_recalibrate)
        self._cuda_runtime = cuda_runtime

        self._image_paths: Optional[List[Path]] = (
            [Path(p) for p in image_paths] if image_paths is not None else None
        )
        self._arrays: Optional[List[np.ndarray]] = (
            list(arrays) if arrays is not None else None
        )
        self._num_samples: int = (
            len(self._image_paths) if self._image_paths is not None else len(self._arrays or [])
        )
        self._cursor: int = 0
        self._device_buf: Optional[CudaDeviceBuffer] = None

    @property
    def num_samples(self) -> int:
        return self._num_samples

    def reset(self) -> None:
        """Reset sample cursor back to the first calibration batch."""
        self._cursor = 0

    def get_batch_size(self) -> int:
        return self.batch_size

    def _prepare_single_sample(self, idx: int) -> np.ndarray:
        """Return normalized float32 ``(3, H, W)`` tensor for sample ``idx``."""
        h, w = self.input_size
        if self._image_paths is not None:
            img = np.asarray(Image.open(self._image_paths[idx]).convert("RGB"), dtype=np.uint8)
            return preprocess_image(img, (h, w), input_format="rgb")[0]

        assert self._arrays is not None
        arr = np.asarray(self._arrays[idx])
        if arr.ndim == 4 and arr.shape == (1, 3, h, w) and np.issubdtype(arr.dtype, np.floating):
            return np.ascontiguousarray(arr[0], dtype=np.float32)
        if arr.ndim == 3 and arr.shape == (3, h, w) and np.issubdtype(arr.dtype, np.floating):
            return np.ascontiguousarray(arr, dtype=np.float32)
        if arr.ndim == 3 and arr.shape[2] in (3, 4):
            return preprocess_image(arr, (h, w), input_format="rgb")[0]
        raise ValueError(
            f"Unsupported calibration array shape {arr.shape} / dtype {arr.dtype} "
            f"for expected input_size={(h, w)}"
        )

    def _next_host_batch(self) -> Optional[np.ndarray]:
        """Build the next contiguous ``(batch_size, 3, H, W)`` float32 calibration batch."""
        if self._cursor >= self._num_samples:
            return None
        # Drop incomplete trailing batch only if we already yielded at least one full batch,
        # or pad with final frame if total samples < batch_size.
        end = self._cursor + self.batch_size
        if end > self._num_samples:
            if self._cursor > 0:
                self._cursor = self._num_samples
                return None
            indices = [min(i, self._num_samples - 1) for i in range(self._cursor, end)]
            self._cursor = self._num_samples
        else:
            indices = list(range(self._cursor, end))
            self._cursor = end

        batch = np.stack([self._prepare_single_sample(i) for i in indices], axis=0)
        return np.ascontiguousarray(batch, dtype=np.float32)

    def _ensure_device_buffer(self, nbytes: int) -> CudaDeviceBuffer:
        if self._device_buf is None or self._device_buf.nbytes < nbytes:
            if self._device_buf is not None:
                self._device_buf.free()
            self._device_buf = CudaDeviceBuffer(nbytes, runtime=self._cuda_runtime)
        return self._device_buf

    def get_batch(self, names: Sequence[str]) -> Optional[List[int]]:
        """TensorRT callback: copy next batch to device memory and return ``[dev_ptr]``."""
        batch = self._next_host_batch()
        if batch is None:
            return None
        dev_buf = self._ensure_device_buffer(int(batch.nbytes))
        dev_buf.copy_from_host(batch, stream=None)
        return [int(dev_buf)]

    def read_calibration_cache(self) -> Optional[bytes]:
        if self.force_recalibrate or self.cache_file is None:
            return None
        if self.cache_file.is_file():
            return self.cache_file.read_bytes()
        return None

    def write_calibration_cache(self, cache: Any) -> None:
        if self.cache_file is None:
            return
        self.cache_file.parent.mkdir(parents=True, exist_ok=True)
        raw = bytes(cache)
        tmp = self.cache_file.with_suffix(self.cache_file.suffix + ".tmp")
        tmp.write_bytes(raw)
        tmp.replace(self.cache_file)

    def close(self) -> None:
        if self._device_buf is not None:
            self._device_buf.free()
            self._device_buf = None

    def __del__(self) -> None:
        self.close()


def build_tensorrt_engine(
    onnx_path: Union[str, Path],
    engine_path: Union[str, Path],
    *,
    precision: str = "fp16",
    workspace_mb: int = 1024,
    input_size: Optional[Tuple[int, int]] = None,
    calibrator: Optional[OffroadInt8EntropyCalibrator] = None,
    calib_data_root: Optional[Union[str, Path]] = None,
    calib_dir: Optional[Union[str, Path]] = None,
    calib_sources: Sequence[str] = ("rugd", "rellis3d", "gazebo_sim"),
    calib_samples: int = 200,
    calib_cache: Optional[Union[str, Path]] = None,
    force_recalibrate: bool = False,
    timing_cache_path: Optional[Union[str, Path]] = None,
    log_severity: str = "WARNING",
) -> TensorRTBuildReport:
    """Compile an ONNX graph into a TensorRT 10.x ``.engine`` plan (FP32, FP16, or INT8)."""
    import tensorrt as trt

    onnx_p = Path(onnx_path)
    if not onnx_p.is_file():
        raise FileNotFoundError(f"ONNX file not found: {onnx_p}")

    prec = precision.lower()
    if prec not in ("fp32", "fp16", "int8"):
        raise ValueError(f"Unsupported precision {precision!r}. Expected 'fp32', 'fp16', or 'int8'.")

    eng_p = Path(engine_path)
    eng_p.parent.mkdir(parents=True, exist_ok=True)

    severity_map = {
        "VERBOSE": trt.Logger.VERBOSE,
        "INFO": trt.Logger.INFO,
        "WARNING": trt.Logger.WARNING,
        "ERROR": trt.Logger.ERROR,
    }
    logger = trt.Logger(severity_map.get(log_severity.upper(), trt.Logger.WARNING))
    builder = trt.Builder(logger)

    network_flags = 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    network = builder.create_network(network_flags)
    parser = trt.OnnxParser(network, logger)

    if not parser.parse_from_file(str(onnx_p)):
        errors = [str(parser.get_error(i)) for i in range(parser.num_errors)]
        raise RuntimeError(
            f"TensorRT OnnxParser failed on {onnx_p}:\n" + "\n".join(errors)
        )

    if network.num_inputs < 1:
        raise RuntimeError(f"Parsed ONNX network {onnx_p} has zero inputs.")

    net_in = network.get_input(0)
    in_shape = tuple(int(d) for d in net_in.shape)
    if input_size is not None:
        resolved_hw = normalize_image_size(input_size)
    elif len(in_shape) == 4 and in_shape[2] > 0 and in_shape[3] > 0:
        resolved_hw = (in_shape[2], in_shape[3])
    else:
        raise ValueError(
            f"ONNX input '{net_in.name}' has dynamic spatial dims {in_shape}; "
            "pass input_size=(H, W) explicitly."
        )

    config = builder.create_builder_config()
    config.set_memory_pool_limit(
        trt.MemoryPoolType.WORKSPACE, int(workspace_mb) * (1 << 20)
    )

    # Attach an explicit optimization profile if any input dim is dynamic (-1)
    if any(d <= 0 for d in in_shape):
        profile = builder.create_optimization_profile()
        target_shape = (1, 3, resolved_hw[0], resolved_hw[1])
        profile.set_shape(net_in.name, target_shape, target_shape, target_shape)
        config.add_optimization_profile(profile)

    # Optional timing cache for faster repeat builds
    tcache_path = Path(timing_cache_path) if timing_cache_path is not None else None
    timing_cache = None
    if tcache_path is not None:
        raw_tc = tcache_path.read_bytes() if tcache_path.is_file() else b""
        timing_cache = config.create_timing_cache(raw_tc)
        config.set_timing_cache(timing_cache, ignore_mismatch=False)

    owned_calibrator: Optional[OffroadInt8EntropyCalibrator] = None
    used_calib_samples = 0
    resolved_cache_path = Path(calib_cache) if calib_cache is not None else None

    if prec == "fp16":
        if not builder.platform_has_fast_fp16:
            logger.log(trt.Logger.WARNING, "Platform reports no native fast FP16; enabling flag anyway.")
        config.set_flag(trt.BuilderFlag.FP16)
    elif prec == "int8":
        config.set_flag(trt.BuilderFlag.INT8)
        # Allow FP16 fallback on layers without INT8 kernels or sensitive ops
        config.set_flag(trt.BuilderFlag.FP16)
        if calibrator is None:
            if resolved_cache_path is None:
                resolved_cache_path = eng_p.with_suffix(".int8_calib.cache")
            if (
                not force_recalibrate
                and resolved_cache_path.is_file()
                and calib_data_root is None
                and calib_dir is None
            ):
                # Cache-only rebuild when no raw dataset is provided
                owned_calibrator = OffroadInt8EntropyCalibrator(
                    image_paths=[],
                    input_size=resolved_hw,
                    batch_size=1,
                    cache_file=resolved_cache_path,
                    force_recalibrate=False,
                )
            else:
                calib_paths = collect_stratified_calibration_paths(
                    data_root=calib_data_root,
                    calib_dir=calib_dir,
                    sources=calib_sources,
                    split="train",
                    max_samples=calib_samples,
                )
                owned_calibrator = OffroadInt8EntropyCalibrator(
                    image_paths=calib_paths,
                    input_size=resolved_hw,
                    batch_size=1,
                    cache_file=resolved_cache_path,
                    force_recalibrate=force_recalibrate,
                )
            active_calibrator = owned_calibrator
        else:
            active_calibrator = calibrator
            if resolved_cache_path is None:
                resolved_cache_path = active_calibrator.cache_file

        used_calib_samples = active_calibrator.num_samples
        config.int8_calibrator = active_calibrator

    t0 = time.perf_counter()
    try:
        serialized = builder.build_serialized_network(network, config)
        if serialized is None:
            raise RuntimeError(
                f"TensorRT build_serialized_network returned None for {onnx_p} ({prec})."
            )
        eng_p.write_bytes(bytes(serialized))

        if tcache_path is not None and timing_cache is not None:
            tcache_path.parent.mkdir(parents=True, exist_ok=True)
            tcache_path.write_bytes(bytes(config.get_timing_cache().serialize()))
    finally:
        if owned_calibrator is not None:
            owned_calibrator.close()

    build_time_s = time.perf_counter() - t0
    file_size_mb = eng_p.stat().st_size / (1024.0 * 1024.0)

    return TensorRTBuildReport(
        engine_path=str(eng_p),
        onnx_path=str(onnx_p),
        precision=prec,
        input_size=resolved_hw,
        file_size_mb=file_size_mb,
        build_time_s=build_time_s,
        workspace_mb=int(workspace_mb),
        trt_version=str(trt.__version__),
        calibration_samples=used_calib_samples,
        calibration_cache=str(resolved_cache_path) if resolved_cache_path is not None else None,
    )


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build TensorRT 10.x FP32, FP16, or INT8 engines from an ONNX model."
    )
    parser.add_argument("--onnx", type=Path, required=True, help="Input .onnx model path.")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output .engine path (used when building a single precision).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory when building multiple precisions via --precisions.",
    )
    parser.add_argument(
        "--precision",
        choices=("fp32", "fp16", "int8"),
        default="fp16",
        help="Single precision to build when --precisions is omitted (default: fp16).",
    )
    parser.add_argument(
        "--precisions",
        nargs="+",
        choices=("fp32", "fp16", "int8"),
        default=None,
        help="Build multiple engines in one run (e.g. --precisions fp32 fp16 int8).",
    )
    parser.add_argument(
        "--workspace-mb",
        type=int,
        default=1024,
        help="TensorRT workspace memory pool limit in MiB (default: 1024).",
    )
    parser.add_argument(
        "--img-size",
        type=int,
        nargs=2,
        metavar=("H", "W"),
        default=None,
        help="Optional explicit input spatial size (H W) if ONNX has dynamic dims.",
    )
    parser.add_argument(
        "--calib-data-root",
        type=Path,
        default=None,
        help="Dataset root containing rugd/ rellis3d/ gazebo_sim/ for stratified INT8 calibration.",
    )
    parser.add_argument(
        "--calib-dir",
        type=Path,
        default=None,
        help="Alternative flat/nested directory of calibration images for INT8.",
    )
    parser.add_argument(
        "--calib-sources",
        nargs="+",
        default=["rugd", "rellis3d", "gazebo_sim"],
        help="Dataset sources for stratified INT8 calibration (train split only).",
    )
    parser.add_argument(
        "--calib-samples",
        type=int,
        default=200,
        help="Number of stratified training images for INT8 entropy calibration (default: 200).",
    )
    parser.add_argument(
        "--calib-cache",
        type=Path,
        default=None,
        help="Path to save/load INT8 calibration cache.",
    )
    parser.add_argument(
        "--force-recalibrate",
        action="store_true",
        help="Ignore existing INT8 calibration cache and recalibrate from scratch.",
    )
    parser.add_argument(
        "--timing-cache",
        type=Path,
        default=None,
        help="Optional TensorRT timing cache file.",
    )
    parser.add_argument(
        "--report-json",
        type=Path,
        default=None,
        help="Optional JSON file to record build metadata.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _parse_args(argv)
    precisions = args.precisions if args.precisions else [args.precision]
    reports: List[Dict[str, Any]] = []

    for prec in precisions:
        if args.output is not None and len(precisions) == 1:
            eng_path = args.output
        else:
            out_dir = args.output_dir if args.output_dir is not None else args.onnx.parent
            eng_path = out_dir / f"{args.onnx.stem}_{prec}.engine"

        rep = build_tensorrt_engine(
            onnx_path=args.onnx,
            engine_path=eng_path,
            precision=prec,
            workspace_mb=args.workspace_mb,
            input_size=args.img_size,
            calib_data_root=args.calib_data_root,
            calib_dir=args.calib_dir,
            calib_sources=args.calib_sources,
            calib_samples=args.calib_samples,
            calib_cache=args.calib_cache,
            force_recalibrate=args.force_recalibrate,
            timing_cache_path=args.timing_cache,
        )
        reports.append(rep.to_dict())

    payload: Any = reports[0] if len(reports) == 1 else reports
    if args.report_json is not None:
        args.report_json.parent.mkdir(parents=True, exist_ok=True)
        args.report_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
