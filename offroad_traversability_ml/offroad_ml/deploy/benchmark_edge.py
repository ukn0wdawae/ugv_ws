"""Edge deployment benchmark harness for off-road semantic traversability models.

Evaluates PyTorch FP32, ONNX Runtime (GPU/CPU), TensorRT FP32, TensorRT FP16,
and TensorRT INT8 across:
  - **Accuracy:** full held-out dataset mIoU, terrain mIoU, ``high_resistance``
    (mud/puddle/gravel) IoU, ``water_hazard`` IoU, continuous traversability Cost MAE,
    and pixel-wise argmax agreement vs PyTorch FP32.
  - **Speed:** warmup + 200 synchronized timed iterations reporting mean, std,
    p50, p95, p99 latency (ms), and FPS (plus end-to-end pre/post FPS).
  - **Memory & Footprint:** serialized artifact size (MB), peak GPU VRAM delta (MB),
    process RSS (MB), and an explicit **4 GB Jetson Orin Nano unified-memory budget**
    analysis table.
  - **Outputs:** structured JSON + publication-ready Markdown benchmark report +
    Latency vs mIoU Pareto frontier PNG chart.
"""

from __future__ import annotations

import argparse
import gc
import json
import platform
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from offroad_ml.deploy.runtime import (
    CLASS_COSTS,
    BaseSegmenter,
    CudaRuntime,
    create_segmenter,
    expected_valid_traversability_cost,
    normalize_image_size,
    _normalize_logits_to_chw,
    preprocess_image,
)
from offroad_ml.taxonomy import (
    CLASS_NAMES,
    IGNORE_INDEX,
    NUM_CLASSES,
    TRAVERSABILITY_COSTS,
    TraversabilityClass,
)

# Aligned identically with offroad_ml/metrics.py so Checkpoint 2 & 3 tables match verbatim:
# - overall_miou / miou: present classes in 0..6
# - terrain_miou:        present non-sky classes in 1..6
# - hazard_miou:         present hazard classes {4: high_resistance, 5: water_hazard}
ALL_CLASS_IDS: Tuple[int, ...] = tuple(range(NUM_CLASSES))
TERRAIN_CLASS_IDS: Tuple[int, ...] = tuple(
    c for c in range(NUM_CLASSES) if c != IGNORE_INDEX
)
HAZARD_CLASS_IDS: Tuple[int, ...] = (
    int(TraversabilityClass.HIGH_RESISTANCE),
    int(TraversabilityClass.WATER_HAZARD),
)

# Realistic baseline runtime framework RAM footprints on Jetson Orin Nano (aarch64 Linux)
JETSON_FRAMEWORK_OVERHEAD_MB: Dict[str, float] = {
    "pytorch_fp32": 1450.0,   # PyTorch + CUDA libs + cuDNN + Python bindings
    "onnx_gpu": 480.0,        # ONNX Runtime GPU + cuDNN provider
    "onnx_cpu": 160.0,        # ONNX Runtime CPU only
    "tensorrt_fp32": 210.0,   # Lean TensorRT runtime (zero-PyTorch)
    "tensorrt_fp16": 210.0,   # Lean TensorRT runtime (zero-PyTorch)
    "tensorrt_int8": 210.0,   # Lean TensorRT runtime (zero-PyTorch)
}


# =============================================================================
# Process & GPU Memory Probes (zero psutil dependency)
# =============================================================================


def get_process_rss_mb() -> Tuple[float, float]:
    """Read current Linux process ``(VmRSS_mb, VmHWM_mb)`` from ``/proc/self/status``."""
    rss_kb = 0.0
    hwm_kb = 0.0
    status_path = Path("/proc/self/status")
    if status_path.is_file():
        for line in status_path.read_text(encoding="utf-8").splitlines():
            if line.startswith("VmRSS:"):
                rss_kb = float(line.split()[1])
            elif line.startswith("VmHWM:"):
                hwm_kb = float(line.split()[1])
    return (rss_kb / 1024.0, hwm_kb / 1024.0)


def get_gpu_free_total_mb() -> Optional[Tuple[float, float]]:
    """Query ``(free_mb, total_mb)`` on GPU 0 via ``CudaRuntime`` (or ``None`` on CPU-only)."""
    try:
        rt = CudaRuntime()
        free_b, total_b = rt.mem_get_info()
        return (free_b / (1024.0 * 1024.0), total_b / (1024.0 * 1024.0))
    except Exception:
        return None


# =============================================================================
# Accuracy & Cost MAE Evaluator
# =============================================================================


class ConfusionMatrixEvaluator:
    """Streaming confusion matrix, per-class IoU, Cost MAE, and FP32 agreement accumulator."""

    def __init__(
        self,
        num_classes: int = NUM_CLASSES,
        ignore_index: int = IGNORE_INDEX,
        class_costs: Optional[np.ndarray] = None,
    ) -> None:
        self.num_classes = int(num_classes)
        self.ignore_index = int(ignore_index)
        self.class_costs = (
            CLASS_COSTS if class_costs is None else np.asarray(class_costs, dtype=np.float32)
        )
        self.confusion = np.zeros((self.num_classes, self.num_classes), dtype=np.int64)
        self.cost_abs_err_sum: float = 0.0
        self.cost_valid_pixels: int = 0
        self.fp32_match_pixels: int = 0
        self.fp32_total_pixels: int = 0
        self.num_frames: int = 0

    def update(
        self,
        gt_mask: np.ndarray,
        pred_class_ids: np.ndarray,
        *,
        expected_valid_cost: Optional[np.ndarray] = None,
        fp32_ref_class_ids: Optional[np.ndarray] = None,
    ) -> None:
        """Accumulate one frame ``(H, W)`` of ground-truth and predicted labels."""
        gt = np.asarray(gt_mask, dtype=np.int64)
        pred = np.asarray(pred_class_ids, dtype=np.int64)
        if gt.shape != pred.shape:
            raise ValueError(f"gt shape {gt.shape} != pred shape {pred.shape}")

        # Exact 7x7 confusion matrix over all valid labels 0..num_classes-1 (matches offroad_ml/metrics.py)
        valid_all = (gt >= 0) & (gt < self.num_classes)
        if np.any(valid_all):
            gt_a = gt[valid_all]
            pred_a = np.clip(pred[valid_all], 0, self.num_classes - 1)
            hist = np.bincount(
                gt_a * self.num_classes + pred_a,
                minlength=self.num_classes * self.num_classes,
            ).reshape(self.num_classes, self.num_classes)
            self.confusion += hist

        # Continuous traversability cost MAE over non-sky GT pixels (classes 1..6)
        valid_terrain = (gt >= 0) & (gt < self.num_classes) & (gt != self.ignore_index)
        if np.any(valid_terrain):
            gt_v = gt[valid_terrain]
            pred_v = np.clip(pred[valid_terrain], 0, self.num_classes - 1)
            gt_costs = self.class_costs[gt_v]
            if expected_valid_cost is not None:
                pred_costs = np.asarray(expected_valid_cost, dtype=np.float32)[valid_terrain]
            else:
                pred_costs = np.where(
                    self.class_costs[pred_v] >= 0.0,
                    self.class_costs[pred_v],
                    0.0,
                )
            self.cost_abs_err_sum += float(np.sum(np.abs(pred_costs - gt_costs)))
            self.cost_valid_pixels += int(gt_v.size)

        if fp32_ref_class_ids is not None:
            ref = np.asarray(fp32_ref_class_ids, dtype=np.int64)
            if ref.shape != pred.shape:
                raise ValueError(f"fp32 ref shape {ref.shape} != pred shape {pred.shape}")
            self.fp32_match_pixels += int(np.sum(pred == ref))
            self.fp32_total_pixels += int(pred.size)

        self.num_frames += 1

    def compute(self) -> Dict[str, Any]:
        """Compute summary accuracy dictionary aligned with ``offroad_ml.metrics``."""
        cm = self.confusion.astype(np.float64)
        tp = np.diag(cm)
        gt_total = cm.sum(axis=1)
        pred_total = cm.sum(axis=0)
        union = gt_total + pred_total - tp

        per_class_iou: Dict[str, Optional[float]] = {}
        for cid in range(self.num_classes):
            name = CLASS_NAMES[cid] if cid < len(CLASS_NAMES) else f"class_{cid}"
            if gt_total[cid] > 0:
                per_class_iou[name] = float(tp[cid] / union[cid]) if union[cid] > 0 else 0.0
            else:
                per_class_iou[name] = None

        overall_ious = [
            float(tp[c] / union[c]) if union[c] > 0 else 0.0
            for c in range(self.num_classes)
            if gt_total[c] > 0
        ]
        terrain_ious = [
            float(tp[c] / union[c]) if union[c] > 0 else 0.0
            for c in TERRAIN_CLASS_IDS
            if c < self.num_classes and gt_total[c] > 0
        ]
        hazard_ious = [
            float(tp[c] / union[c]) if union[c] > 0 else 0.0
            for c in HAZARD_CLASS_IDS
            if c < self.num_classes and gt_total[c] > 0
        ]

        miou = float(np.mean(overall_ious)) if overall_ious else 0.0
        terrain_miou = float(np.mean(terrain_ious)) if terrain_ious else 0.0
        hazard_miou = float(np.mean(hazard_ious)) if hazard_ious else 0.0
        pixel_acc = float(tp.sum() / max(cm.sum(), 1.0))
        cost_mae = float(self.cost_abs_err_sum / max(self.cost_valid_pixels, 1))
        argmax_agree = (
            100.0 * self.fp32_match_pixels / self.fp32_total_pixels
            if self.fp32_total_pixels > 0
            else None
        )

        return {
            "num_frames": self.num_frames,
            "miou": miou,
            "overall_miou": miou,
            "terrain_miou": terrain_miou,
            "hazard_miou": hazard_miou,
            "high_resistance_iou": per_class_iou.get("high_resistance"),
            "water_hazard_iou": per_class_iou.get("water_hazard"),
            "rigid_obstacle_iou": per_class_iou.get("rigid_obstacle"),
            "pixel_accuracy": pixel_acc,
            "cost_mae": cost_mae,
            "argmax_agreement_vs_fp32_pct": argmax_agree,
            "per_class_iou": per_class_iou,
        }


# =============================================================================
# Benchmark Data Structures & Jetson Orin Nano 4 GB Memory Budget
# =============================================================================


@dataclass
class LatencyStats:
    """Synchronized inference latency summary across repeated iterations."""

    warmup_iters: int
    timed_iters: int
    mean_ms: float
    std_ms: float
    min_ms: float
    p50_ms: float
    p95_ms: float
    p99_ms: float
    max_ms: float
    fps: float
    p95_fps: float
    e2e_mean_ms: Optional[float] = None
    e2e_fps: Optional[float] = None


@dataclass
class MemoryStats:
    """Model file size, peak VRAM delta, and host RSS measurements."""

    artifact_size_mb: float
    peak_vram_delta_mb: float
    engine_device_memory_mb: float
    process_rss_mb: float
    process_hwm_mb: float


@dataclass
class JetsonMemoryBudget:
    """Explicit 4 GB Jetson Orin Nano unified-memory budget model."""

    total_unified_mb: float = 4096.0
    os_jetpack_mb: float = 1100.0
    ros2_nav2_stack_mb: float = 900.0
    safety_margin_mb: float = 512.0

    def evaluate_backend(
        self,
        backend: str,
        *,
        artifact_size_mb: float,
        peak_vram_delta_mb: float,
        engine_device_memory_mb: float = 0.0,
    ) -> Dict[str, Any]:
        """Compute projected unified-memory consumption and headroom for ``backend``."""
        fw_mb = JETSON_FRAMEWORK_OVERHEAD_MB.get(backend.lower(), 350.0)
        # On Jetson unified memory, model weights + activations/workspace share LPDDR5
        # Use measured VRAM delta when available, floored by serialized artifact + engine workspace.
        model_and_workspace_mb = max(
            float(peak_vram_delta_mb),
            float(artifact_size_mb) + float(engine_device_memory_mb),
        )
        system_base_mb = self.os_jetpack_mb + self.ros2_nav2_stack_mb
        perception_total_mb = fw_mb + model_and_workspace_mb
        total_unified_used_mb = system_base_mb + perception_total_mb
        remaining_mb = self.total_unified_mb - total_unified_used_mb

        if remaining_mb >= self.safety_margin_mb:
            status = "PASS"
        elif remaining_mb >= 0.0:
            status = "TIGHT"
        else:
            status = "OVER BUDGET"

        return {
            "backend": backend,
            "framework_overhead_mb": round(fw_mb, 1),
            "model_and_workspace_mb": round(model_and_workspace_mb, 1),
            "perception_total_mb": round(perception_total_mb, 1),
            "os_and_ros2_mb": round(system_base_mb, 1),
            "total_unified_mb": round(total_unified_used_mb, 1),
            "remaining_mb": round(remaining_mb, 1),
            "budget_total_mb": round(self.total_unified_mb, 1),
            "safety_margin_mb": round(self.safety_margin_mb, 1),
            "status": status,
        }


@dataclass
class BackendBenchmarkResult:
    """Complete accuracy, speed, footprint, and Jetson budget result for one backend."""

    backend: str
    precision: str
    artifact_path: str
    input_size: Tuple[int, int]
    accuracy: Dict[str, Any]
    latency: LatencyStats
    memory: MemoryStats
    jetson_budget: Dict[str, Any] = field(default_factory=dict)
    model_name: str = ""

    def to_dict(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {
            "backend": self.backend,
            "precision": self.precision,
            "artifact_path": self.artifact_path,
            "input_size": list(self.input_size),
            "accuracy": self.accuracy,
            "latency": asdict(self.latency),
            "memory": asdict(self.memory),
            "jetson_budget": self.jetson_budget,
        }
        if self.model_name:
            d["model_name"] = self.model_name
        return d


# =============================================================================
# Synchronized Speed & End-to-End Evaluation Runners
# =============================================================================


def measure_segmenter_latency(
    segmenter: BaseSegmenter,
    *,
    warmup_iters: int = 30,
    timed_iters: int = 200,
    measure_e2e: bool = True,
    seed: int = 0,
) -> LatencyStats:
    """Measure synchronized pure-inference and end-to-end latency statistics."""
    h, w = segmenter.input_size
    rng = np.random.default_rng(seed)
    sample_nchw = rng.standard_normal((1, 3, h, w)).astype(np.float32)

    for _ in range(max(1, int(warmup_iters))):
        segmenter.predict_logits(sample_nchw)
    segmenter.synchronize()

    latencies_ms = np.empty(max(1, int(timed_iters)), dtype=np.float64)
    for i in range(latencies_ms.size):
        segmenter.synchronize()
        t0 = time.perf_counter()
        segmenter.predict_logits(sample_nchw)
        segmenter.synchronize()
        latencies_ms[i] = (time.perf_counter() - t0) * 1000.0

    mean_ms = float(np.mean(latencies_ms))
    p50_ms = float(np.percentile(latencies_ms, 50))
    p95_ms = float(np.percentile(latencies_ms, 95))
    p99_ms = float(np.percentile(latencies_ms, 99))

    e2e_mean_ms: Optional[float] = None
    e2e_fps: Optional[float] = None
    if measure_e2e:
        raw_frame = rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)
        e2e_iters = min(30, max(5, int(timed_iters) // 5))
        e2e_times = np.empty(e2e_iters, dtype=np.float64)
        for i in range(e2e_iters):
            segmenter.synchronize()
            t0 = time.perf_counter()
            segmenter.predict(raw_frame, input_format="bgr")
            segmenter.synchronize()
            e2e_times[i] = (time.perf_counter() - t0) * 1000.0
        e2e_mean_ms = float(np.mean(e2e_times))
        e2e_fps = 1000.0 / max(e2e_mean_ms, 1e-6)

    return LatencyStats(
        warmup_iters=int(warmup_iters),
        timed_iters=int(timed_iters),
        mean_ms=mean_ms,
        std_ms=float(np.std(latencies_ms)),
        min_ms=float(np.min(latencies_ms)),
        p50_ms=p50_ms,
        p95_ms=p95_ms,
        p99_ms=p99_ms,
        max_ms=float(np.max(latencies_ms)),
        fps=1000.0 / max(mean_ms, 1e-6),
        p95_fps=1000.0 / max(p95_ms, 1e-6),
        e2e_mean_ms=e2e_mean_ms,
        e2e_fps=e2e_fps,
    )


def evaluate_segmenter_on_samples(
    segmenter: BaseSegmenter,
    samples: Iterable[Tuple[np.ndarray, np.ndarray]],
    *,
    fp32_ref_masks: Optional[np.ndarray] = None,
    record_masks_into: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Evaluate a segmenter over ``(rgb_uint8_or_nchw, gt_mask_hw)`` pairs."""
    evaluator = ConfusionMatrixEvaluator(num_classes=segmenter.num_classes)
    h, w = segmenter.input_size

    for idx, (image, gt_mask) in enumerate(samples):
        arr = np.asarray(image)
        if arr.ndim == 4 and arr.shape[1] == 3:
            x_nchw = np.ascontiguousarray(arr, dtype=np.float32)
        elif arr.ndim == 3 and arr.shape[0] == 3 and np.issubdtype(arr.dtype, np.floating):
            x_nchw = np.ascontiguousarray(arr[None, ...], dtype=np.float32)
        else:
            x_nchw = preprocess_image(arr, (h, w), input_format="rgb")

        gt = np.asarray(gt_mask, dtype=np.uint8)
        logits = segmenter.predict_logits(x_nchw)
        # Argmax is invariant under softmax. Compute the conditional cost
        # once, including pixels where the winning class is sky.
        chw = _normalize_logits_to_chw(logits, output_size=gt.shape)
        class_ids = np.argmax(chw, axis=0).astype(np.uint8)
        exp_valid_cost = expected_valid_traversability_cost(chw)

        if record_masks_into is not None:
            record_masks_into[idx] = class_ids

        ref_mask = fp32_ref_masks[idx] if fp32_ref_masks is not None else None
        evaluator.update(
            gt,
            class_ids,
            expected_valid_cost=exp_valid_cost,
            fp32_ref_class_ids=ref_mask,
        )

    return evaluator.compute()


def _infer_precision_label(backend: str) -> str:
    b = backend.lower()
    if "int8" in b:
        return "INT8"
    if "fp16" in b:
        return "FP16"
    return "FP32"


def _iter_eval_dataset(
    dataset: Any,
    *,
    input_size: Tuple[int, int],
    max_samples: Optional[int] = None,
    num_workers: int = 0,
) -> Iterable[Tuple[np.ndarray, np.ndarray]]:
    """Yield ``(nchw_float32, gt_mask_hw_uint8)`` pairs from an OffroadSegmentationDataset."""
    n = len(dataset) if max_samples is None else min(len(dataset), int(max_samples))
    if num_workers > 0 and n >= 16:
        from torch.utils.data import DataLoader, Subset

        sub = Subset(dataset, list(range(n)))
        loader = DataLoader(
            sub,
            batch_size=1,
            shuffle=False,
            num_workers=int(num_workers),
            prefetch_factor=2,
        )
        for batch in loader:
            if isinstance(batch, dict):
                img_t, mask_t = batch["image"][0], batch["mask"][0]
            else:
                img_t, mask_t = batch[0][0], batch[1][0]
            img_np = img_t.detach().cpu().numpy()
            mask_np = mask_t.detach().cpu().numpy()
            yield (img_np, mask_np.astype(np.uint8, copy=False))
        return

    for idx in range(n):
        item = dataset[idx]
        if isinstance(item, dict):
            img_t, mask_t = item["image"], item["mask"]
        else:
            img_t, mask_t = item
        img_np = img_t.detach().cpu().numpy() if hasattr(img_t, "detach") else np.asarray(img_t)
        mask_np = mask_t.detach().cpu().numpy() if hasattr(mask_t, "detach") else np.asarray(mask_t)
        yield (img_np, mask_np.astype(np.uint8, copy=False))


def run_benchmark_suite(
    backend_artifacts: Mapping[str, Union[str, Path]],
    *,
    eval_samples: Optional[Sequence[Tuple[np.ndarray, np.ndarray]]] = None,
    eval_dataset: Optional[Any] = None,
    input_size: Tuple[int, int] = (384, 512),
    max_eval_samples: Optional[int] = None,
    warmup_iters: int = 30,
    timed_iters: int = 200,
    pytorch_device: str = "cuda",
    jetson_budget: Optional[JetsonMemoryBudget] = None,
    output_dir: Optional[Union[str, Path]] = None,
    title: str = "Off-Road Semantic Traversability Edge Deployment Benchmark",
    model_name: str = "",
    num_workers: int = 0,
) -> Tuple[List[BackendBenchmarkResult], Optional[Dict[str, str]]]:
    """Benchmark multiple deployment backends in isolation and emit reports.

    Backends are loaded one at a time (with explicit cleanup between runs) so GPU
    VRAM delta and process RSS measurements remain accurate. When ``pytorch_fp32``
    is present, its pixel-wise argmax predictions are cached to a temporary memmap
    so subsequent backends compute exact ``argmax_agreement_vs_fp32_pct`` with
    near-zero host RAM overhead.
    """
    hw = normalize_image_size(input_size)
    budget = jetson_budget or JetsonMemoryBudget()

    # Order pytorch_fp32 first so it serves as the argmax parity reference
    ordered_backends = list(backend_artifacts.keys())
    if "pytorch_fp32" in ordered_backends:
        ordered_backends.remove("pytorch_fp32")
        ordered_backends.insert(0, "pytorch_fp32")

    if eval_samples is not None:
        num_eval = len(eval_samples) if max_eval_samples is None else min(len(eval_samples), int(max_eval_samples))
        mask_shape = tuple(np.asarray(eval_samples[0][1]).shape) if num_eval > 0 else hw
    elif eval_dataset is not None:
        num_eval = len(eval_dataset) if max_eval_samples is None else min(len(eval_dataset), int(max_eval_samples))
        if num_eval > 0:
            first_item = eval_dataset[0]
            first_mask = first_item["mask"] if isinstance(first_item, dict) else first_item[1]
            mask_shape = tuple(first_mask.shape)
        else:
            mask_shape = hw
    else:
        num_eval = 0
        mask_shape = hw

    results: List[BackendBenchmarkResult] = []

    with tempfile.TemporaryDirectory(prefix="offroad_bench_") as tmpdir:
        ref_masks_mm: Optional[np.ndarray] = None
        ref_path = Path(tmpdir) / "fp32_ref_masks.dat"

        for backend in ordered_backends:
            print(f"Benchmarking {backend} on {num_eval} frames", flush=True)
            art_path = Path(backend_artifacts[backend])
            art_size_mb = art_path.stat().st_size / (1024.0 * 1024.0) if art_path.is_file() else 0.0
            uses_gpu = backend != "onnx_cpu" and not (
                backend == "pytorch_fp32" and not pytorch_device.startswith("cuda")
            )

            gc.collect()
            gpu_before = get_gpu_free_total_mb() if uses_gpu else None
            torch_peak_vram_mb = 0.0

            seg_kwargs: Dict[str, Any] = {"input_size": hw}
            if backend == "pytorch_fp32":
                seg_kwargs["device"] = pytorch_device
                if pytorch_device.startswith("cuda"):
                    import torch

                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                        torch.cuda.reset_peak_memory_stats()

            segmenter = create_segmenter(backend, art_path, **seg_kwargs)
            try:
                lat_stats = measure_segmenter_latency(
                    segmenter,
                    warmup_iters=warmup_iters,
                    timed_iters=timed_iters,
                    measure_e2e=True,
                )

                def _sample_stream() -> Iterable[Tuple[np.ndarray, np.ndarray]]:
                    if eval_samples is not None:
                        return eval_samples[:num_eval]
                    if eval_dataset is not None:
                        return _iter_eval_dataset(
                            eval_dataset,
                            input_size=hw,
                            max_samples=num_eval,
                            num_workers=num_workers,
                        )
                    return ()

                record_mm: Optional[np.ndarray] = None
                if backend == "pytorch_fp32" and num_eval > 0:
                    record_mm = np.memmap(
                        ref_path, dtype=np.uint8, mode="w+", shape=(num_eval, mask_shape[0], mask_shape[1])
                    )

                accuracy = evaluate_segmenter_on_samples(
                    segmenter,
                    _sample_stream(),
                    fp32_ref_masks=ref_masks_mm,
                    record_masks_into=record_mm,
                )
                if backend == "pytorch_fp32" and num_eval > 0:
                    accuracy["argmax_agreement_vs_fp32_pct"] = 100.0
                    if record_mm is not None:
                        record_mm.flush()
                        ref_masks_mm = record_mm

                gpu_after = get_gpu_free_total_mb() if uses_gpu else None
                vram_delta_mb = 0.0
                if gpu_before is not None and gpu_after is not None:
                    vram_delta_mb = max(0.0, gpu_before[0] - gpu_after[0])

                if backend == "pytorch_fp32" and pytorch_device.startswith("cuda"):
                    import torch

                    if torch.cuda.is_available():
                        torch_peak_vram_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
                        vram_delta_mb = max(vram_delta_mb, torch_peak_vram_mb)

                eng_dev_mem_mb = float(getattr(segmenter, "engine_device_memory_mb", 0.0))
                rss_mb, hwm_mb = get_process_rss_mb()

                mem_stats = MemoryStats(
                    artifact_size_mb=art_size_mb,
                    peak_vram_delta_mb=vram_delta_mb,
                    engine_device_memory_mb=eng_dev_mem_mb,
                    process_rss_mb=rss_mb,
                    process_hwm_mb=hwm_mb,
                )
                j_budget = budget.evaluate_backend(
                    backend,
                    artifact_size_mb=art_size_mb,
                    peak_vram_delta_mb=vram_delta_mb,
                    engine_device_memory_mb=eng_dev_mem_mb,
                )

                results.append(
                    BackendBenchmarkResult(
                        backend=backend,
                        precision=_infer_precision_label(backend),
                        artifact_path=str(art_path),
                        input_size=segmenter.input_size,
                        accuracy=accuracy,
                        latency=lat_stats,
                        memory=mem_stats,
                        jetson_budget=j_budget,
                        model_name=model_name,
                    )
                )
            finally:
                segmenter.close()
                del segmenter
                gc.collect()
                if backend == "pytorch_fp32" and pytorch_device.startswith("cuda"):
                    import torch

                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

        ref_masks_mm = None

    report_paths: Optional[Dict[str, str]] = None
    if output_dir is not None:
        report_paths = generate_benchmark_reports(
            results,
            output_dir=output_dir,
            title=title,
            jetson_budget=budget,
        )
    return results, report_paths


# =============================================================================
# Publication-Ready Reporting: JSON + Markdown Tables + Pareto Frontier PNG
# =============================================================================


def _fmt_pct(val: Optional[float], *, scale_100: bool = True, decimals: int = 2) -> str:
    if val is None or not np.isfinite(val):
        return "N/A"
    v = val * 100.0 if scale_100 else val
    return f"{v:.{decimals}f}%"


def _fmt_num(val: Optional[float], decimals: int = 2) -> str:
    if val is None or not np.isfinite(val):
        return "N/A"
    return f"{val:.{decimals}f}"


def compute_pareto_frontier(
    results: Sequence[BackendBenchmarkResult],
) -> List[BackendBenchmarkResult]:
    """Return non-dominated ``(latency.mean_ms ↓, accuracy['miou'] ↑)`` points sorted by latency."""
    sorted_res = sorted(results, key=lambda r: (r.latency.mean_ms, -float(r.accuracy.get("miou", 0.0))))
    frontier: List[BackendBenchmarkResult] = []
    best_miou = -1.0
    for r in sorted_res:
        miou = float(r.accuracy.get("miou", 0.0))
        if miou > best_miou + 1e-12:
            frontier.append(r)
            best_miou = miou
    return frontier


def format_benchmark_markdown(
    results: Sequence[BackendBenchmarkResult],
    *,
    title: str = "Off-Road Semantic Traversability Edge Deployment Benchmark",
    jetson_budget: Optional[JetsonMemoryBudget] = None,
    hardware_info: Optional[Mapping[str, Any]] = None,
) -> str:
    """Format accuracy, speed, memory, and 4 GB Jetson Orin Nano budget tables in Markdown."""
    budget = jetson_budget or JetsonMemoryBudget()
    lines: List[str] = [f"# {title}", ""]

    if hardware_info:
        hw_bits = [f"**{k}:** {v}" for k, v in hardware_info.items()]
        lines.append(" | ".join(hw_bits))
        lines.append("")

    has_models = any(bool(r.model_name) for r in results)

    # Table 1: Primary Accuracy, Latency & Footprint Table
    if has_models:
        lines.extend(
            [
                "## 1. Accuracy, Speed & Footprint Summary",
                "",
                "| Model | Backend | Precision | Size (MB) | mIoU | Terrain mIoU | High-Res IoU | Water IoU | Cost MAE | Argmax vs FP32 | Mean (ms) | p50 (ms) | p95 (ms) | FPS | VRAM Δ (MB) | RSS (MB) |",
                "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
    else:
        lines.extend(
            [
                "## 1. Accuracy, Speed & Footprint Summary",
                "",
                "| Backend | Precision | Size (MB) | mIoU | Terrain mIoU | High-Res IoU | Water IoU | Cost MAE | Argmax vs FP32 | Mean (ms) | p50 (ms) | p95 (ms) | FPS | VRAM Δ (MB) | RSS (MB) |",
                "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )

    for r in results:
        acc = r.accuracy
        lat = r.latency
        mem = r.memory
        model_prefix = f"| **{r.model_name}** " if has_models else ""
        lines.append(
            f"{model_prefix}| `{r.backend}` | {r.precision} | {_fmt_num(mem.artifact_size_mb, 1)} "
            f"| {_fmt_pct(acc.get('miou'))} | {_fmt_pct(acc.get('terrain_miou'))} "
            f"| {_fmt_pct(acc.get('high_resistance_iou'))} | {_fmt_pct(acc.get('water_hazard_iou'))} "
            f"| {_fmt_num(acc.get('cost_mae'), 2)} | {_fmt_pct(acc.get('argmax_agreement_vs_fp32_pct'), scale_100=False)} "
            f"| {_fmt_num(lat.mean_ms, 2)} | {_fmt_num(lat.p50_ms, 2)} | {_fmt_num(lat.p95_ms, 2)} "
            f"| {_fmt_num(lat.fps, 1)} | {_fmt_num(mem.peak_vram_delta_mb, 1)} | {_fmt_num(mem.process_rss_mb, 1)} |"
        )

    lines.append("")

    # Speedup & Accuracy Delta Highlights (grouped per model when multiple models present)
    model_groups: Dict[str, List[BackendBenchmarkResult]] = {}
    for r in results:
        model_groups.setdefault(r.model_name, []).append(r)

    delta_lines: List[str] = []
    for m_name, grp in model_groups.items():
        fp32_ref = next((r for r in grp if r.backend == "pytorch_fp32"), None)
        if fp32_ref is None or len(grp) <= 1:
            continue
        fp32_miou = float(fp32_ref.accuracy.get("miou", 0.0)) * 100.0
        for r in grp:
            if r.backend == "pytorch_fp32":
                continue
            speedup = fp32_ref.latency.mean_ms / max(r.latency.mean_ms, 1e-6)
            miou_delta = float(r.accuracy.get("miou", 0.0)) * 100.0 - fp32_miou
            size_ratio = (
                r.memory.artifact_size_mb / max(fp32_ref.memory.artifact_size_mb, 1e-6)
                if fp32_ref.memory.artifact_size_mb > 0
                else 1.0
            )
            prefix = f"**{m_name}** " if m_name else ""
            delta_lines.append(
                f"- {prefix}**`{r.backend}` ({r.precision})**: **{speedup:.2f}×** speedup "
                f"({r.latency.fps:.1f} FPS, p95 {r.latency.p95_ms:.2f} ms), "
                f"mIoU Δ = **{miou_delta:+.2f} pp**, artifact size = **{size_ratio:.2f}×** FP32."
            )
    if delta_lines:
        lines.append("### Key Deltas vs PyTorch FP32 Reference")
        lines.append("")
        lines.extend(delta_lines)
        lines.append("")

    # Table 2: Explicit 4 GB Jetson Orin Nano Unified-Memory Budget Analysis
    if has_models:
        lines.extend(
            [
                "## 2. 4 GB Jetson Orin Nano Unified-Memory Budget Analysis",
                "",
                f"Budget model: **{budget.total_unified_mb:.0f} MB** total LPDDR5 unified RAM = "
                f"OS/JetPack (**{budget.os_jetpack_mb:.0f} MB**) + ROS 2 Humble / Nav2 / Drivers "
                f"(**{budget.ros2_nav2_stack_mb:.0f} MB**) + Perception Stack + Safety Margin "
                f"(target **≥ {budget.safety_margin_mb:.0f} MB** free headroom).",
                "",
                "| Model | Backend | Framework Overhead (MB) | Model + Workspace (MB) | Perception Total (MB) | OS + ROS 2 / Nav2 (MB) | Projected Total (MB) | Remaining / 4096 MB | Status |",
                "|---|---|---:|---:|---:|---:|---:|---:|---|",
            ]
        )
    else:
        lines.extend(
            [
                "## 2. 4 GB Jetson Orin Nano Unified-Memory Budget Analysis",
                "",
                f"Budget model: **{budget.total_unified_mb:.0f} MB** total LPDDR5 unified RAM = "
                f"OS/JetPack (**{budget.os_jetpack_mb:.0f} MB**) + ROS 2 Humble / Nav2 / Drivers "
                f"(**{budget.ros2_nav2_stack_mb:.0f} MB**) + Perception Stack + Safety Margin "
                f"(target **≥ {budget.safety_margin_mb:.0f} MB** free headroom).",
                "",
                "| Backend | Framework Overhead (MB) | Model + Workspace (MB) | Perception Total (MB) | OS + ROS 2 / Nav2 (MB) | Projected Total (MB) | Remaining / 4096 MB | Status |",
                "|---|---:|---:|---:|---:|---:|---:|---|",
            ]
        )

    for r in results:
        jb = r.jetson_budget or budget.evaluate_backend(
            r.backend,
            artifact_size_mb=r.memory.artifact_size_mb,
            peak_vram_delta_mb=r.memory.peak_vram_delta_mb,
            engine_device_memory_mb=r.memory.engine_device_memory_mb,
        )
        model_prefix = f"| **{r.model_name}** " if has_models else ""
        lines.append(
            f"{model_prefix}| `{r.backend}` | {jb['framework_overhead_mb']:.1f} | {jb['model_and_workspace_mb']:.1f} "
            f"| {jb['perception_total_mb']:.1f} | {jb['os_and_ros2_mb']:.1f} "
            f"| **{jb['total_unified_mb']:.1f}** | **{jb['remaining_mb']:+.1f}** | **{jb['status']}** |"
        )

    lines.append("")
    lines.extend([
        "Memory values use MiB. VRAM is the change in free device memory between "
        "load and evaluation, including PyTorch’s allocator peak where available. "
        "Short-lived peaks and allocations from other processes can affect these estimates. "
        "Jetson memory figures are projections. All timings come from the benchmark host.",
        "",
    ])
    return "\n".join(lines)


def plot_latency_miou_pareto(
    results: Sequence[BackendBenchmarkResult],
    output_path: Union[str, Path],
    *,
    title: str = "Edge Deployment Pareto Frontier: Latency vs mIoU",
) -> Path:
    """Render a publication-ready Latency vs mIoU Pareto chart PNG (non-interactive Agg)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8.8, 5.4), dpi=180)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("#FAFAFA")

    palette = {
        "pytorch_fp32": "#455A64",
        "onnx_cpu": "#8D6E63",
        "onnx_gpu": "#1E88E5",
        "tensorrt_fp32": "#7CB342",
        "tensorrt_fp16": "#00897B",
        "tensorrt_int8": "#FB8C00",
    }

    if results:
        xs = np.array([r.latency.mean_ms for r in results], dtype=np.float64)
        ys = np.array([float(r.accuracy.get("miou", 0.0)) * 100.0 for r in results], dtype=np.float64)
        sizes = np.array([max(1.0, r.memory.artifact_size_mb) for r in results], dtype=np.float64)
        marker_sizes = 90.0 + 180.0 * (sizes / max(float(sizes.max()), 1.0))

        # Plot real-time frame-rate reference lines (30 Hz = 33.3 ms, 10 Hz = 100 ms)
        max_x = max(max(r.latency.p95_ms for r in results) * 1.25, 1.0) if len({r.model_name for r in results}) > 1 else max(float(xs.max()) * 1.25, 45.0)
        ax.axvspan(0.0, min(33.33, max_x), color="#E8F5E9", alpha=0.55, zorder=0, label="≥ 30 Hz zone (≤ 33.3 ms)")
        ax.axvline(33.33, color="#2E7D32", linestyle=":", linewidth=1.2, alpha=0.8, zorder=1)
        if max_x > 100.0:
            ax.axvline(100.0, color="#F9A825", linestyle=":", linewidth=1.2, alpha=0.8, zorder=1, label="10 Hz threshold (100 ms)")

        # Pareto frontier curve
        frontier = compute_pareto_frontier(results)
        if len(frontier) >= 2:
            fx = [r.latency.mean_ms for r in frontier]
            fy = [float(r.accuracy.get("miou", 0.0)) * 100.0 for r in frontier]
            ax.plot(
                fx,
                fy,
                color="#D81B60",
                linestyle="--",
                linewidth=1.8,
                alpha=0.85,
                zorder=2,
                label="Pareto frontier",
            )

        # Scatter points with p50->p95 horizontal tail whiskers
        unique_models = list(dict.fromkeys(r.model_name for r in results if r.model_name))
        markers_cycle = ["o", "D", "s", "^", "P"]
        model_markers = {m: markers_cycle[i % len(markers_cycle)] for i, m in enumerate(unique_models)}
        has_multi_models = len(unique_models) > 1

        # Add legend handles for model families when comparing multiple architectures
        if has_multi_models:
            for m_name, mk in model_markers.items():
                ax.scatter(
                    [],
                    [],
                    s=95,
                    marker=mk,
                    color="#546E7A",
                    edgecolors="white",
                    linewidths=1.1,
                    label=f"Arch: {m_name}",
                )

        # For multiple architectures, use the marker shape and a color key.
        # Text at each point would obscure nearly identical FP16 and FP32 scores.
        if has_multi_models:
            for backend in dict.fromkeys(r.backend for r in results):
                ax.scatter([], [], color=palette.get(backend, "#5E35B1"), label=backend)
        for idx_pt, (r, x, y, ms) in enumerate(zip(results, xs, ys, marker_sizes)):
            color = palette.get(r.backend, "#5E35B1")
            marker = model_markers.get(r.model_name, "o")
            err_low = max(0.0, x - r.latency.p50_ms)
            err_high = max(0.0, r.latency.p95_ms - x)
            ax.errorbar(
                [x],
                [y],
                xerr=[[err_low], [err_high]],
                fmt="none",
                ecolor=color,
                elinewidth=1.4,
                capsize=3,
                alpha=0.65,
                zorder=3,
            )
            ax.scatter(
                [x],
                [y],
                s=ms,
                marker=marker,
                color=color,
                edgecolors="white",
                linewidths=1.3,
                zorder=4,
            )
            if has_multi_models:
                continue
            label_txt = f"{r.backend}\n({r.latency.fps:.1f} FPS, {r.memory.artifact_size_mb:.1f} MB)"
            dx_off, dy_off = (8, 6)
            ax.annotate(
                label_txt,
                xy=(x, y),
                xytext=(dx_off, dy_off),
                textcoords="offset points",
                fontsize=8.0 if has_multi_models else 8.5,
                fontweight="medium",
                color="#212121",
                bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#CFD8DC", alpha=0.90),
                arrowprops=dict(arrowstyle="-", color="#90A4AE", lw=0.7, alpha=0.8) if has_multi_models else None,
                zorder=5,
            )

        ax.set_xlim(left=0.0, right=max_x)
        y_min = max(0.0, float(ys.min()) - 5.0)
        y_max = min(100.0, float(ys.max()) + 4.5)
        if y_max - y_min < 8.0:
            mid = 0.5 * (y_min + y_max)
            y_min = max(0.0, mid - 4.0)
            y_max = min(100.0, mid + 4.0)
        ax.set_ylim(y_min, y_max)

    ax.set_xlabel("Inference Latency — Mean with p50–p95 range (ms, lower is better)", fontsize=10.5)
    ax.set_ylabel("Held-Out Semantic mIoU (%, higher is better)", fontsize=10.5)
    ax.set_title(title, fontsize=12, fontweight="bold", pad=12)
    ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.55)
    ax.legend(loc="lower right", fontsize=8.8, framealpha=0.92)

    fig.tight_layout()
    fig.savefig(str(out_p), dpi=180)
    plt.close(fig)
    return out_p


def generate_benchmark_reports(
    results: Sequence[BackendBenchmarkResult],
    *,
    output_dir: Union[str, Path],
    title: str = "Off-Road Semantic Traversability Edge Deployment Benchmark",
    jetson_budget: Optional[JetsonMemoryBudget] = None,
    hardware_info: Optional[Mapping[str, Any]] = None,
) -> Dict[str, str]:
    """Write ``benchmark_results.json``, ``benchmark_report.md``, and ``pareto_latency_miou.png``."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    budget = jetson_budget or JetsonMemoryBudget()

    hw_info: Dict[str, Any] = dict(hardware_info or {})
    if "Host" not in hw_info:
        hw_info["Host"] = f"{platform.machine()} / Python {platform.python_version()}"
    if results and "Input Size" not in hw_info:
        h, w = results[0].input_size
        hw_info["Input Size"] = f"{h}×{w}"

    # Ensure jetson_budget is populated for every result
    for r in results:
        if not r.jetson_budget:
            r.jetson_budget = budget.evaluate_backend(
                r.backend,
                artifact_size_mb=r.memory.artifact_size_mb,
                peak_vram_delta_mb=r.memory.peak_vram_delta_mb,
                engine_device_memory_mb=r.memory.engine_device_memory_mb,
            )

    json_path = out_dir / "benchmark_results.json"
    md_path = out_dir / "benchmark_report.md"
    png_path = out_dir / "pareto_latency_miou.png"

    payload = {
        "title": title,
        "hardware_info": hw_info,
        "jetson_budget_model": asdict(budget),
        "results": [r.to_dict() for r in results],
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    md_text = format_benchmark_markdown(
        results,
        title=title,
        jetson_budget=budget,
        hardware_info=hw_info,
    )
    md_path.write_text(md_text, encoding="utf-8")

    plot_latency_miou_pareto(
        results,
        png_path,
        title=f"{title} — Latency vs mIoU Pareto",
    )

    return {
        "json": str(json_path),
        "markdown": str(md_path),
        "pareto_png": str(png_path),
    }


# =============================================================================
# CLI Entrypoint
# =============================================================================


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark PyTorch FP32, ONNX Runtime, and TensorRT FP16/INT8 edge deployments."
    )
    parser.add_argument("--checkpoint", type=Path, default=None, help="PyTorch FP32 .pth checkpoint.")
    parser.add_argument("--onnx", type=Path, default=None, help="Exported .onnx model path.")
    parser.add_argument("--include-onnx-cpu", action="store_true", help="Also benchmark onnx_cpu.")
    parser.add_argument("--trt-fp32", type=Path, default=None, help="TensorRT FP32 .engine path.")
    parser.add_argument("--trt-fp16", type=Path, default=None, help="TensorRT FP16 .engine path.")
    parser.add_argument("--trt-int8", type=Path, default=None, help="TensorRT INT8 .engine path.")
    parser.add_argument(
        "--img-size",
        type=int,
        nargs=2,
        metavar=("H", "W"),
        default=[384, 512],
        help="Input spatial resolution (H W), default: 384 512.",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=None,
        help="Dataset root (containing rugd/ rellis3d/ gazebo_sim/) for held-out accuracy eval.",
    )
    parser.add_argument(
        "--dataset",
        choices=("rugd", "rellis3d", "gazebo_sim", "combined"),
        default="combined",
        help="Held-out evaluation dataset (default: combined).",
    )
    parser.add_argument(
        "--split",
        choices=("val", "test"),
        default="test",
        help="Held-out evaluation split (default: test).",
    )
    parser.add_argument(
        "--max-eval-samples",
        type=int,
        default=None,
        help="Optional cap on number of held-out evaluation frames (default: full split).",
    )
    parser.add_argument("--warmup-iters", type=int, default=30, help="Warmup iterations (default: 30).")
    parser.add_argument("--timed-iters", type=int, default=200, help="Timed iterations (default: 200).")
    parser.add_argument(
        "--pytorch-device",
        type=str,
        default="cuda",
        help="Device for PyTorch FP32 reference ('cuda' or 'cpu', default: cuda).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory to write benchmark_results.json, benchmark_report.md, and pareto_latency_miou.png.",
    )
    parser.add_argument(
        "--sources",
        nargs="+",
        default=["rugd", "rellis3d"],
        help="Dataset sources when --dataset combined (default: rugd rellis3d).",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=4,
        help="DataLoader worker threads for held-out evaluation (default: 4).",
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default="",
        help="Optional model label for multi-model benchmark reports.",
    )
    parser.add_argument(
        "--title",
        type=str,
        default="Off-Road Semantic Traversability Edge Deployment Benchmark",
        help="Benchmark report title.",
    )
    parser.add_argument("--merge", type=Path, nargs="+", metavar="JSON",
                        help="Combine existing benchmark_results.json files without rerunning inference.")
    parser.add_argument("--hardware", help="Device used for the merged benchmark.")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _parse_args(argv)
    if args.merge:
        rows = []
        for path in args.merge:
            for row in json.loads(path.read_text())["results"]:
                row["latency"] = LatencyStats(**row["latency"])
                row["memory"] = MemoryStats(**row["memory"])
                row["input_size"] = tuple(row["input_size"])
                rows.append(BackendBenchmarkResult(**row))
        if not rows or len({(row.input_size, row.accuracy.get("num_frames")) for row in rows}) != 1:
            raise ValueError("Expected comparable results at one image size and frame count")
        hardware = {"GPU": args.hardware} if args.hardware else {}
        generate_benchmark_reports(rows, output_dir=args.output_dir, title=args.title, hardware_info=hardware)
        return 0

    artifacts: Dict[str, Path] = {}
    if args.checkpoint is not None:
        artifacts["pytorch_fp32"] = args.checkpoint
    if args.onnx is not None:
        artifacts["onnx_gpu"] = args.onnx
        if args.include_onnx_cpu:
            artifacts["onnx_cpu"] = args.onnx
    if args.trt_fp32 is not None:
        artifacts["tensorrt_fp32"] = args.trt_fp32
    if args.trt_fp16 is not None:
        artifacts["tensorrt_fp16"] = args.trt_fp16
    if args.trt_int8 is not None:
        artifacts["tensorrt_int8"] = args.trt_int8

    if not artifacts:
        raise SystemExit(
            "Error: provide at least one artifact (--checkpoint, --onnx, --trt-fp32, --trt-fp16, or --trt-int8)."
        )

    hw = normalize_image_size(args.img_size)
    eval_ds = None
    if args.data_root is not None:
        from offroad_ml.datasets.offroad_dataset import OffroadSegmentationDataset

        eval_ds = OffroadSegmentationDataset(
            data_root=args.data_root,
            dataset_name=args.dataset,
            split=args.split,
            image_size=hw,
            sources=tuple(args.sources),
            cache_rugd_unified_masks=True,
        )

    _results, paths = run_benchmark_suite(
        artifacts,
        eval_dataset=eval_ds,
        input_size=hw,
        max_eval_samples=args.max_eval_samples,
        warmup_iters=args.warmup_iters,
        timed_iters=args.timed_iters,
        pytorch_device=args.pytorch_device,
        output_dir=args.output_dir,
        title=args.title,
        model_name=args.model_name,
        num_workers=args.num_workers,
    )
    print(json.dumps(paths, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
