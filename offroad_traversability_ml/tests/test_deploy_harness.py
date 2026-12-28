"""CPU-only unit tests for the Checkpoint 3 edge deployment harness.

Covers:
  1. Lean zero-PyTorch import guarantee for ROS 2 runtime modules.
  2. ONNX export + IR version <= 10 clamp + ONNX Runtime CPU numerical parity
     (argmax agreement == 100%, max_abs_diff < 1e-4) on a tiny dummy nn.Module.
  3. Checkpoint export following the shared build_model factory contract.
  4. Vectorized preprocessing (RGB/BGR/BGRA, resizing, ImageNet norm) and
     postprocessing (class_ids, confidence bounds [0, 1], continuous expected
     traversability cost mapping with sky_void == -1.0).
  5. OffroadInt8EntropyCalibrator batch iteration, device-copy logic, and
     calibration cache serialization (CPU mock CUDA runtime — zero GPU usage).
  6. Stratified calibration frame sampling and benchmark report generation
     (JSON, Markdown tables, 4 GB Jetson Orin Nano unified-memory budget, and
     Pareto frontier PNG chart).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import types
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import onnx
import pytest
import torch
import torch.nn as nn
from PIL import Image

from offroad_ml.deploy.benchmark_edge import (
    BackendBenchmarkResult,
    ConfusionMatrixEvaluator,
    JetsonMemoryBudget,
    LatencyStats,
    MemoryStats,
    compute_pareto_frontier,
    generate_benchmark_reports,
    run_benchmark_suite,
)
from offroad_ml.deploy.build_tensorrt import (
    OffroadInt8EntropyCalibrator,
    collect_stratified_calibration_paths,
)
from offroad_ml.deploy.export_onnx import (
    clamp_onnx_ir_version,
    export_checkpoint_to_onnx,
    export_model_to_onnx,
)
from offroad_ml.deploy.runtime import (
    CLASS_COSTS,
    IMAGENET_MEAN,
    IMAGENET_STD,
    CudaStream,
    ONNXSegmenter,
    PyTorchSegmenter,
    TensorRTSegmenter,
    create_segmenter,
    expected_valid_traversability_cost,
    postprocess_logits,
    preprocess_image,
)
from offroad_ml.taxonomy import CLASS_NAMES, NUM_CLASSES, TRAVERSABILITY_COSTS


# =============================================================================
# Helpers & CPU-only Mocks
# =============================================================================


class TinySegNet(nn.Module):
    """Lightweight deterministic segmentation CNN for CPU-only export/parity tests."""

    def __init__(self, num_classes: int = NUM_CLASSES) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 12, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(12),
            nn.ReLU(inplace=True),
            nn.Conv2d(12, 16, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
        )
        self.head = nn.Conv2d(16, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.encoder(x)
        logits_half = self.head(feat)
        return nn.functional.interpolate(
            logits_half,
            size=(x.shape[2], x.shape[3]),
            mode="bilinear",
            align_corners=False,
        )


class MockCudaRuntime:
    """Pure-CPU memory-backed mock implementing the CudaRuntime protocol."""

    def __init__(self) -> None:
        self.mode = "mock_cpu"
        self._next_ptr = 0x1000_0000
        self.allocations: Dict[int, bytearray] = {}
        self.freed_ptrs: List[int] = []
        self.htod_calls: int = 0
        self.dtoh_calls: int = 0

    def alloc(self, nbytes: int) -> int:
        ptr = self._next_ptr
        self._next_ptr += 0x0100_0000
        self.allocations[ptr] = bytearray(max(1, int(nbytes)))
        return ptr

    def free(self, ptr: int) -> None:
        if ptr in self.allocations:
            del self.allocations[ptr]
            self.freed_ptrs.append(ptr)

    def create_stream(self) -> CudaStream:
        return CudaStream(raw=1, ptr=1)

    def synchronize_stream(self, stream: CudaStream) -> None:
        pass

    def destroy_stream(self, stream: CudaStream) -> None:
        pass

    def device_synchronize(self) -> None:
        pass

    def memcpy_htod(
        self,
        dst_dev_ptr: int,
        src_host: np.ndarray,
        stream: Optional[CudaStream] = None,
    ) -> None:
        raw = np.ascontiguousarray(src_host).tobytes()
        buf = self.allocations[dst_dev_ptr]
        buf[: len(raw)] = raw
        self.htod_calls += 1

    def memcpy_dtoh(
        self,
        dst_host: np.ndarray,
        src_dev_ptr: int,
        stream: Optional[CudaStream] = None,
    ) -> None:
        buf = self.allocations[src_dev_ptr]
        n = dst_host.nbytes
        dst_host.view(np.uint8).ravel()[:n] = np.frombuffer(buf[:n], dtype=np.uint8)
        self.dtoh_calls += 1

    def mem_get_info(self) -> Tuple[int, int]:
        return (4096 * 1024 * 1024, 6144 * 1024 * 1024)


def _make_seeded_tiny_model(seed: int = 123, num_classes: int = NUM_CLASSES) -> TinySegNet:
    torch.manual_seed(seed)
    model = TinySegNet(num_classes=num_classes).eval()
    return model


# =============================================================================
# 1. Lean Zero-PyTorch Import Test (ROS 2 Checkpoint 4 Requirement)
# =============================================================================


def test_runtime_import_does_not_eagerly_import_torch() -> None:
    """Importing offroad_ml.deploy.runtime must NOT pull PyTorch into RAM."""
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    code = (
        "import sys; "
        "from offroad_ml.deploy import ONNXSegmenter, TensorRTSegmenter, "
        "preprocess_image, postprocess_logits; "
        "assert 'torch' not in sys.modules, f'torch was eagerly imported!'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Subprocess failed:\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}"


# =============================================================================
# 2. ONNX Export, IR Version <= 10 Clamp, & ORT CPU Numerical Parity
# =============================================================================


def test_export_model_to_onnx_and_ort_cpu_parity(tmp_path: Path) -> None:
    model = _make_seeded_tiny_model()
    onnx_path = tmp_path / "tiny_seg.onnx"

    report = export_model_to_onnx(
        model,
        onnx_path,
        input_size=(64, 96),
        arch="tiny_seg",
        opset_version=17,
        max_ir_version=10,
        use_dynamo=False,
        verify_parity=True,
        parity_provider="cpu",
        parity_samples=3,
        max_abs_tol=1e-4,
        min_argmax_agreement_pct=100.0,
    )

    assert onnx_path.is_file()
    assert report.ir_version <= 10
    assert report.opset_version == 17
    assert report.input_size == (64, 96)
    assert report.num_classes == NUM_CLASSES
    assert report.num_nodes > 0
    assert report.parity is not None
    assert report.parity.passed is True
    assert report.parity.argmax_agreement_pct == 100.0
    assert report.parity.max_abs_diff < 1e-4

    # Verify static IO tensor names and dimensions in the ONNX protobuf
    proto = onnx.load(str(onnx_path))
    assert proto.ir_version <= 10
    onnx.checker.check_model(str(onnx_path))
    assert proto.graph.input[0].name == "input"
    assert proto.graph.output[0].name == "logits"
    in_dims = [d.dim_value for d in proto.graph.input[0].type.tensor_type.shape.dim]
    out_dims = [d.dim_value for d in proto.graph.output[0].type.tensor_type.shape.dim]
    assert in_dims == [1, 3, 64, 96]
    assert out_dims == [1, NUM_CLASSES, 64, 96]


def test_clamp_onnx_ir_version_caps_ir14_to_10(tmp_path: Path) -> None:
    model = _make_seeded_tiny_model()
    onnx_path = tmp_path / "ir14_model.onnx"
    export_model_to_onnx(
        model,
        onnx_path,
        input_size=(32, 48),
        verify_parity=False,
    )

    # Simulate onnx 1.23+ emitting IR version 14 (which breaks onnxruntime-gpu 1.23.2)
    proto = onnx.load(str(onnx_path))
    proto.ir_version = 14
    onnx.save(proto, str(onnx_path))
    assert onnx.load(str(onnx_path)).ir_version == 14

    clamped_ir, num_nodes = clamp_onnx_ir_version(onnx_path, max_ir_version=10, run_checker=True)
    assert clamped_ir == 10
    assert num_nodes > 0
    assert onnx.load(str(onnx_path)).ir_version == 10

    # Confirm ONNX Runtime CPU loads and executes cleanly after IR clamping
    with ONNXSegmenter(onnx_path, device="cpu") as seg:
        x = np.zeros((1, 3, 32, 48), dtype=np.float32)
        logits = seg.predict_logits(x)
        assert logits.shape == (1, NUM_CLASSES, 32, 48)


def test_export_checkpoint_to_onnx_shared_contract(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify export_checkpoint_to_onnx honors the shared build_model & .pth checkpoint contract."""
    model = _make_seeded_tiny_model(seed=7)
    ckpt_path = tmp_path / "segformer_b0_best.pth"
    onnx_path = tmp_path / "segformer_b0.onnx"
    report_json = tmp_path / "export_report.json"

    torch.save(
        {
            "arch": "segformer_b0",
            "num_classes": NUM_CLASSES,
            "img_size": [64, 96],
            "state_dict": model.state_dict(),
            "val_metrics": {"miou": 0.74},
            "class_names": list(CLASS_NAMES),
        },
        str(ckpt_path),
    )

    def _fake_build_model(arch: str, num_classes: int = 7, pretrained: bool = False) -> nn.Module:
        assert arch == "segformer_b0"
        assert num_classes == NUM_CLASSES
        assert pretrained is False
        return TinySegNet(num_classes=num_classes)

    if "offroad_ml.models" in sys.modules:
        monkeypatch.setattr(sys.modules["offroad_ml.models"], "build_model", _fake_build_model)
    else:
        fake_mod = types.ModuleType("offroad_ml.models")
        fake_mod.build_model = _fake_build_model  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "offroad_ml.models", fake_mod)

    report = export_checkpoint_to_onnx(
        checkpoint_path=ckpt_path,
        output_path=onnx_path,
        parity_provider="cpu",
        parity_samples=2,
        min_argmax_agreement_pct=100.0,
        save_report_json=report_json,
    )

    assert report.arch == "segformer_b0"
    assert report.input_size == (64, 96)
    assert report.ir_version <= 10
    assert report.parity is not None
    assert report.parity.argmax_agreement_pct == 100.0
    assert report.parity.max_abs_diff < 1e-4

    loaded_json = json.loads(report_json.read_text(encoding="utf-8"))
    assert loaded_json["arch"] == "segformer_b0"
    assert loaded_json["parity"]["passed"] is True


# =============================================================================
# 3. Runtime Preprocessing, Postprocessing, & End-to-End CPU Segmenters
# =============================================================================


def test_preprocess_image_rgb_bgr_resize_and_normalization() -> None:
    rng = np.random.default_rng(11)
    rgb = rng.integers(0, 256, size=(120, 160, 3), dtype=np.uint8)
    bgr = rgb[..., ::-1].copy()
    bgra = np.concatenate([bgr, np.full((120, 160, 1), 255, dtype=np.uint8)], axis=2)

    t_rgb = preprocess_image(rgb, (64, 96), input_format="rgb")
    t_bgr = preprocess_image(bgr, (64, 96), input_format="bgr")
    t_bgra = preprocess_image(bgra, (64, 96), input_format="bgra")

    assert t_rgb.shape == (1, 3, 64, 96)
    assert t_rgb.dtype == np.float32
    assert t_rgb.flags["C_CONTIGUOUS"]
    assert np.allclose(t_rgb, t_bgr, atol=1e-6)
    assert np.allclose(t_rgb, t_bgra, atol=1e-6)

    # Exact normalization match on unresized frame
    small_rgb = rng.integers(0, 256, size=(16, 20, 3), dtype=np.uint8)
    out = preprocess_image(small_rgb, (16, 20), input_format="rgb")
    expected = (
        (small_rgb.astype(np.float32) / 255.0 - np.asarray(IMAGENET_MEAN, dtype=np.float32))
        / np.asarray(IMAGENET_STD, dtype=np.float32)
    ).transpose(2, 0, 1)[None, ...]
    assert np.allclose(out, expected, atol=1e-5)

    # Batched images (B, H, W, 3)
    batch = np.stack([rgb, rgb], axis=0)
    t_batch = preprocess_image(batch, (64, 96), input_format="rgb")
    assert t_batch.shape == (2, 3, 64, 96)


def test_postprocess_logits_shapes_confidence_and_continuous_costs() -> None:
    # Build (1, 7, 2, 8) deterministic logits:
    # Row 0, cols 0..6 -> sharp one-hot for classes 0..6
    # Row 0, col 7     -> equal 50/50 split between traversable_ground (12) and high_resistance (74)
    # Row 1            -> extreme magnitudes to verify numerical stability (no NaN/Inf)
    logits = np.full((1, NUM_CLASSES, 2, 8), -20.0, dtype=np.float32)
    for c in range(NUM_CLASSES):
        logits[0, c, 0, c] = 20.0

    # Equal probability on class 2 (cost=12) and class 4 (cost=74), negligible elsewhere
    logits[0, :, 0, 7] = -30.0
    logits[0, 2, 0, 7] = 10.0
    logits[0, 4, 0, 7] = 10.0

    # Extreme values on row 1 (class 5 = water_hazard, cost=100)
    logits[0, :, 1, :] = -1000.0
    logits[0, 5, 1, :] = 1000.0

    class_ids, confidence, trav_cost = postprocess_logits(logits)

    assert class_ids.shape == (2, 8)
    assert class_ids.dtype == np.uint8
    assert confidence.shape == (2, 8)
    assert confidence.dtype == np.float32
    assert trav_cost.shape == (2, 8)
    assert trav_cost.dtype == np.float32

    assert np.all(np.isfinite(confidence))
    assert np.all((confidence >= 0.0) & (confidence <= 1.0))
    assert np.all(np.isfinite(trav_cost))

    # One-hot columns match taxonomy.TRAVERSABILITY_COSTS exactly
    for c in range(NUM_CLASSES):
        assert int(class_ids[0, c]) == c
        assert confidence[0, c] > 0.9999
        assert trav_cost[0, c] == pytest.approx(float(TRAVERSABILITY_COSTS[c]), abs=1e-3)

    # sky_void pixel must be exactly -1.0
    assert trav_cost[0, 0] == -1.0

    # 50/50 mix between cost=12 and cost=74 -> continuous expected cost == 43.0
    assert confidence[0, 7] == pytest.approx(0.5, abs=1e-4)
    assert trav_cost[0, 7] == pytest.approx(43.0, abs=1e-3)

    # Extreme logits row -> class 5, confidence == 1.0, cost == 100.0
    assert np.all(class_ids[1, :] == 5)
    assert np.allclose(confidence[1, :], 1.0, atol=1e-6)
    assert np.allclose(trav_cost[1, :], 100.0, atol=1e-3)

    # expected_valid_traversability_cost is always in [0, 100] even on sky_void pixels
    valid_cost = expected_valid_traversability_cost(logits)
    assert valid_cost.shape == (2, 8)
    assert np.all((valid_cost >= 0.0) & (valid_cost <= 100.0))

    # Optional upsampling to native ROS camera resolution
    c_up, conf_up, cost_up = postprocess_logits(logits, output_size=(16, 32))
    assert c_up.shape == (16, 32) and c_up.dtype == np.uint8
    assert conf_up.shape == (16, 32) and conf_up.dtype == np.float32
    assert cost_up.shape == (16, 32) and cost_up.dtype == np.float32
    assert np.all((conf_up >= 0.0) & (conf_up <= 1.0))


def test_onnx_and_pytorch_segmenters_on_ros_bgr_frame(tmp_path: Path) -> None:
    model = _make_seeded_tiny_model(seed=42)
    onnx_path = tmp_path / "tiny_ros.onnx"
    export_model_to_onnx(model, onnx_path, input_size=(64, 96), verify_parity=False)

    rng = np.random.default_rng(99)
    bgr_frame = rng.integers(0, 256, size=(120, 160, 3), dtype=np.uint8)

    with PyTorchSegmenter(model, device="cpu", input_size=(64, 96)) as pt_seg, create_segmenter(
        "onnx_cpu", onnx_path
    ) as ort_seg:
        pt_cls, pt_conf, pt_cost = pt_seg.predict(
            bgr_frame, input_format="bgr", output_size=(120, 160)
        )
        ort_cls, ort_conf, ort_cost = ort_seg.predict(
            bgr_frame, input_format="bgr", output_size=(120, 160)
        )

    assert ort_cls.shape == (120, 160) and ort_cls.dtype == np.uint8
    assert ort_conf.shape == (120, 160) and ort_conf.dtype == np.float32
    assert ort_cost.shape == (120, 160) and ort_cost.dtype == np.float32
    assert np.array_equal(pt_cls, ort_cls)
    assert np.allclose(pt_conf, ort_conf, atol=1e-4)
    assert np.allclose(pt_cost, ort_cost, atol=1e-2)


# =============================================================================
# 4. INT8 Entropy Calibrator & Stratified Calibration Sampling (CPU Mock)
# =============================================================================


def test_int8_calibrator_batch_iteration_and_cache_serialization(tmp_path: Path) -> None:
    rng = np.random.default_rng(77)
    frames = [rng.integers(0, 256, size=(48, 64, 3), dtype=np.uint8) for _ in range(5)]
    cache_file = tmp_path / "nested" / "int8_calib.cache"
    mock_cuda = MockCudaRuntime()

    calibrator = OffroadInt8EntropyCalibrator(
        arrays=frames,
        input_size=(32, 48),
        batch_size=2,
        cache_file=cache_file,
        cuda_runtime=mock_cuda,  # type: ignore[arg-type]
    )

    assert calibrator.get_batch_size() == 2
    assert calibrator.num_samples == 5
    # Lazy allocation: no device memory allocated before first get_batch()
    assert len(mock_cuda.allocations) == 0

    # Batch 1 -> frames [0, 1]
    ptrs_1 = calibrator.get_batch(["input"])
    assert ptrs_1 is not None and len(ptrs_1) == 1
    dev_ptr = ptrs_1[0]
    assert dev_ptr in mock_cuda.allocations
    copied_1 = np.frombuffer(mock_cuda.allocations[dev_ptr], dtype=np.float32).reshape(2, 3, 32, 48)
    expected_0 = preprocess_image(frames[0], (32, 48), input_format="rgb")[0]
    expected_1 = preprocess_image(frames[1], (32, 48), input_format="rgb")[0]
    assert np.allclose(copied_1[0], expected_0, atol=1e-6)
    assert np.allclose(copied_1[1], expected_1, atol=1e-6)

    # Batch 2 -> frames [2, 3] (reuses exact same device pointer -> zero realloc!)
    ptrs_2 = calibrator.get_batch(["input"])
    assert ptrs_2 == [dev_ptr]
    copied_2 = np.frombuffer(mock_cuda.allocations[dev_ptr], dtype=np.float32).reshape(2, 3, 32, 48)
    expected_2 = preprocess_image(frames[2], (32, 48), input_format="rgb")[0]
    assert np.allclose(copied_2[0], expected_2, atol=1e-6)

    # Batch 3 -> remaining 1 sample < batch_size=2 after 2 full batches -> returns None
    assert calibrator.get_batch(["input"]) is None
    assert mock_cuda.htod_calls == 2

    # Reset allows clean re-iteration
    calibrator.reset()
    assert calibrator.get_batch(["input"]) == [dev_ptr]

    # Cache round-trip serialization
    assert calibrator.read_calibration_cache() is None
    payload = b"TRT-1016-EntropyCalibration2\ninput: 3c800000\n"
    calibrator.write_calibration_cache(payload)
    assert cache_file.is_file()
    assert calibrator.read_calibration_cache() == payload

    # force_recalibrate=True ignores existing cache
    calibrator_force = OffroadInt8EntropyCalibrator(
        arrays=frames[:2],
        input_size=(32, 48),
        batch_size=1,
        cache_file=cache_file,
        force_recalibrate=True,
        cuda_runtime=mock_cuda,  # type: ignore[arg-type]
    )
    assert calibrator_force.read_calibration_cache() is None

    # Clean device buffer deallocation
    calibrator.close()
    assert dev_ptr not in mock_cuda.allocations
    assert dev_ptr in mock_cuda.freed_ptrs


def test_collect_stratified_calibration_paths_from_dir(tmp_path: Path) -> None:
    for seq in ("seq_a", "seq_b", "seq_c"):
        sdir = tmp_path / seq
        sdir.mkdir(parents=True)
        for i in range(10):
            img = Image.fromarray(np.full((8, 8, 3), i * 20, dtype=np.uint8))
            img.save(sdir / f"frame_{i:03d}.png")

    picked = collect_stratified_calibration_paths(calib_dir=tmp_path, max_samples=9)
    assert len(picked) == 9
    assert len(set(picked)) == 9
    per_seq = {seq: sum(1 for p in picked if p.parent.name == seq) for seq in ("seq_a", "seq_b", "seq_c")}
    assert per_seq == {"seq_a": 3, "seq_b": 3, "seq_c": 3}


def test_int8_calibrator_from_image_paths(tmp_path: Path) -> None:
    img_paths = []
    for i in range(3):
        p = tmp_path / f"img_{i}.png"
        Image.fromarray(np.full((24, 32, 3), 50 * (i + 1), dtype=np.uint8)).save(p)
        img_paths.append(p)

    mock_cuda = MockCudaRuntime()
    cal = OffroadInt8EntropyCalibrator(
        image_paths=img_paths,
        input_size=(16, 24),
        batch_size=1,
        cuda_runtime=mock_cuda,  # type: ignore[arg-type]
    )
    batches = []
    while True:
        b = cal.get_batch(["input"])
        if b is None:
            break
        batches.append(b)
    assert len(batches) == 3
    assert mock_cuda.htod_calls == 3
    cal.close()
    assert len(mock_cuda.allocations) == 0


def test_tensorrt_segmenter_v3_api_cpu_mock(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercise TensorRTSegmenter TensorRT 10.16 v3 tensor-address API on CPU with zero GPU."""
    import tensorrt as trt

    mock_cuda = MockCudaRuntime()
    engine_file = tmp_path / "mock_fp16.engine"
    engine_file.write_bytes(b"MOCK_TRT_PLAN")

    in_shape = (1, 3, 16, 24)
    out_shape = (1, NUM_CLASSES, 16, 24)
    recorded: Dict[str, object] = {"addresses": {}, "streams": []}

    class FakeContext:
        def get_tensor_shape(self, name: str) -> Tuple[int, ...]:
            return in_shape if name == "input" else out_shape

        def set_tensor_address(self, name: str, ptr: int) -> bool:
            recorded["addresses"][name] = int(ptr)  # type: ignore[index]
            return True

        def execute_async_v3(self, stream_handle: int) -> bool:
            recorded["streams"].append(int(stream_handle))  # type: ignore[attr-defined]
            # Write deterministic logits favouring class 4 (high_resistance, cost=74)
            out_logits = np.full(out_shape, -10.0, dtype=np.float32)
            out_logits[:, 4, :, :] = 10.0
            out_ptr = recorded["addresses"]["logits"]  # type: ignore[index]
            mock_cuda.allocations[out_ptr][: out_logits.nbytes] = out_logits.tobytes()
            return True

    class FakeEngine:
        num_io_tensors = 2
        device_memory_size_v2 = 12 * 1024 * 1024

        def create_execution_context(self) -> FakeContext:
            return FakeContext()

        def get_tensor_name(self, idx: int) -> str:
            return "input" if idx == 0 else "logits"

        def get_tensor_mode(self, name: str) -> object:
            return trt.TensorIOMode.INPUT if name == "input" else trt.TensorIOMode.OUTPUT

        def get_tensor_shape(self, name: str) -> Tuple[int, ...]:
            return in_shape if name == "input" else out_shape

        def get_tensor_dtype(self, name: str) -> object:
            return trt.DataType.FLOAT

    class FakeRuntime:
        def __init__(self, logger: object) -> None:
            self.logger = logger

        def deserialize_cuda_engine(self, data: bytes) -> FakeEngine:
            assert data == b"MOCK_TRT_PLAN"
            return FakeEngine()

    monkeypatch.setattr(trt, "Runtime", FakeRuntime)

    bgr_frame = np.zeros((32, 48, 3), dtype=np.uint8)
    with TensorRTSegmenter(
        engine_file,
        backend_label="tensorrt_fp16",
        cuda_runtime=mock_cuda,  # type: ignore[arg-type]
    ) as seg:
        assert seg.input_size == (16, 24)
        assert seg.num_classes == NUM_CLASSES
        assert seg.engine_device_memory_mb == pytest.approx(12.0, abs=1e-4)

        cls_ids, conf, cost = seg.predict(bgr_frame, input_format="bgr", output_size=(32, 48))
        assert cls_ids.shape == (32, 48) and cls_ids.dtype == np.uint8
        assert conf.shape == (32, 48) and conf.dtype == np.float32
        assert cost.shape == (32, 48) and cost.dtype == np.float32
        assert np.all(cls_ids == 4)
        assert np.all(conf > 0.999)
        assert np.allclose(cost, 74.0, atol=1e-2)
        assert recorded["streams"] == [1]

    # Context exit cleanly frees both device allocations
    assert len(mock_cuda.allocations) == 0
    assert len(mock_cuda.freed_ptrs) == 2


# =============================================================================
# 5. Benchmark Evaluator, Jetson 4 GB Budget, & Report Generator Tests
# =============================================================================


def test_confusion_matrix_evaluator_exact_metrics() -> None:
    ev = ConfusionMatrixEvaluator()
    # 2x7 mask: row 0 = classes [0,1,2,3,4,5,6], row 1 = classes [0,1,2,3,4,5,6]
    gt = np.tile(np.arange(NUM_CLASSES, dtype=np.uint8), (2, 1))
    pred = gt.copy()
    # Introduce 1 misclassification: row 1, col 4 (high_resistance) predicted as col 2 (traversable_ground)
    pred[1, 4] = 2

    # Continuous expected cost equals discrete predicted cost on non-sky
    exp_cost = np.where(CLASS_COSTS[pred] >= 0.0, CLASS_COSTS[pred], 0.0).astype(np.float32)

    ev.update(gt, pred, expected_valid_cost=exp_cost, fp32_ref_class_ids=gt)
    m = ev.compute()

    # Exact IoU checks (aligned identically with offroad_ml/metrics.py):
    # class 0 (sky_void): tp=2, fp=0, fn=0 -> 1.0
    # class 1: tp=2, fp=0, fn=0 -> 1.0
    # class 2: tp=2, fp=1, fn=0 -> 2/3
    # class 3: tp=2, fp=0, fn=0 -> 1.0
    # class 4 (high_resistance): tp=1, fp=0, fn=1 -> 0.5
    # class 5 (water_hazard): tp=2, fp=0, fn=0 -> 1.0
    # class 6 (rigid_obstacle): tp=2, fp=0, fn=0 -> 1.0
    assert m["high_resistance_iou"] == pytest.approx(0.5, abs=1e-6)
    assert m["water_hazard_iou"] == pytest.approx(1.0, abs=1e-6)
    assert m["hazard_miou"] == pytest.approx((0.5 + 1.0) / 2.0, abs=1e-6)
    assert m["terrain_miou"] == pytest.approx((1.0 + 2.0 / 3.0 + 1.0 + 0.5 + 1.0 + 1.0) / 6.0, abs=1e-6)
    assert m["miou"] == pytest.approx((1.0 + 1.0 + 2.0 / 3.0 + 1.0 + 0.5 + 1.0 + 1.0) / 7.0, abs=1e-6)
    assert m["overall_miou"] == pytest.approx(m["miou"], abs=1e-6)
    # Valid non-sky pixels = 12; single error |12 - 74| = 62 -> MAE = 62 / 12
    assert m["cost_mae"] == pytest.approx(62.0 / 12.0, abs=1e-5)
    # 13 of 14 total pixels match FP32 ref
    assert m["argmax_agreement_vs_fp32_pct"] == pytest.approx(100.0 * 13.0 / 14.0, abs=1e-5)


def test_benchmark_report_generator_markdown_json_pareto_and_jetson_budget(tmp_path: Path) -> None:
    def _make_result(
        backend: str,
        precision: str,
        miou: float,
        mean_ms: float,
        p50_ms: float,
        p95_ms: float,
        size_mb: float,
        vram_mb: float,
        agree: float,
    ) -> BackendBenchmarkResult:
        return BackendBenchmarkResult(
            backend=backend,
            precision=precision,
            artifact_path=f"/models/{backend}.bin",
            input_size=(384, 512),
            accuracy={
                "num_frames": 500,
                "miou": miou,
                "terrain_miou": miou - 0.02,
                "high_resistance_iou": miou - 0.08,
                "water_hazard_iou": miou + 0.04,
                "rigid_obstacle_iou": miou + 0.05,
                "pixel_accuracy": miou + 0.12,
                "cost_mae": 5.4,
                "argmax_agreement_vs_fp32_pct": agree,
                "per_class_iou": {},
            },
            latency=LatencyStats(
                warmup_iters=30,
                timed_iters=200,
                mean_ms=mean_ms,
                std_ms=mean_ms * 0.05,
                min_ms=mean_ms * 0.9,
                p50_ms=p50_ms,
                p95_ms=p95_ms,
                p99_ms=p95_ms * 1.05,
                max_ms=p95_ms * 1.1,
                fps=1000.0 / mean_ms,
                p95_fps=1000.0 / p95_ms,
            ),
            memory=MemoryStats(
                artifact_size_mb=size_mb,
                peak_vram_delta_mb=vram_mb,
                engine_device_memory_mb=vram_mb * 0.5,
                process_rss_mb=320.0,
                process_hwm_mb=400.0,
            ),
        )

    synthetic_results = [
        _make_result("pytorch_fp32", "FP32", 0.742, 34.0, 33.2, 37.5, 55.0, 620.0, 100.0),
        _make_result("onnx_gpu", "FP32", 0.742, 22.0, 21.5, 24.1, 54.0, 390.0, 99.98),
        _make_result("tensorrt_fp16", "FP16", 0.740, 8.5, 8.2, 9.4, 28.0, 145.0, 99.65),
        _make_result("tensorrt_int8", "INT8", 0.731, 5.2, 5.0, 5.9, 16.0, 95.0, 97.90),
    ]

    frontier = compute_pareto_frontier(synthetic_results)
    assert [r.backend for r in frontier] == ["tensorrt_int8", "tensorrt_fp16", "onnx_gpu"]

    paths = generate_benchmark_reports(
        synthetic_results,
        output_dir=tmp_path,
        title="Synthetic Off-Road Deployment Benchmark",
        jetson_budget=JetsonMemoryBudget(),
        hardware_info={"GPU": "RTX 3060 (Synthetic Test)"},
    )

    json_path = Path(paths["json"])
    md_path = Path(paths["markdown"])
    png_path = Path(paths["pareto_png"])

    assert json_path.is_file()
    assert md_path.is_file()
    assert png_path.is_file()

    # Validate JSON structure
    parsed = json.loads(json_path.read_text(encoding="utf-8"))
    assert len(parsed["results"]) == 4
    assert parsed["jetson_budget_model"]["total_unified_mb"] == 4096.0
    status_by_backend = {r["backend"]: r["jetson_budget"]["status"] for r in parsed["results"]}
    assert status_by_backend["tensorrt_fp16"] == "PASS"
    assert status_by_backend["tensorrt_int8"] == "PASS"
    assert status_by_backend["pytorch_fp32"] in ("TIGHT", "OVER BUDGET")

    # Validate Markdown report contents
    md_text = md_path.read_text(encoding="utf-8")
    assert "## 1. Accuracy, Speed & Footprint Summary" in md_text
    assert "## 2. 4 GB Jetson Orin Nano Unified-Memory Budget Analysis" in md_text
    assert "4096 MB" in md_text
    assert "`tensorrt_fp16`" in md_text
    assert "`tensorrt_int8`" in md_text
    assert "Key Deltas vs PyTorch FP32 Reference" in md_text
    assert "High-Res IoU" in md_text
    assert "Water IoU" in md_text
    assert "Cost MAE" in md_text

    # Validate PNG file header and non-trivial image payload
    png_bytes = png_path.read_bytes()
    assert png_bytes[:8] == b"\x89PNG\r\n\x1a\n"
    assert len(png_bytes) > 5_000


def test_run_benchmark_suite_cpu_end_to_end(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """End-to-end CPU benchmark suite comparing PyTorch FP32 vs ONNX CPU with 100% parity."""
    model = _make_seeded_tiny_model(seed=19)
    ckpt_path = tmp_path / "dummy.pth"
    onnx_path = tmp_path / "dummy.onnx"

    torch.save(
        {
            "arch": "ddrnet23_slim",
            "num_classes": NUM_CLASSES,
            "img_size": [32, 48],
            "state_dict": model.state_dict(),
            "val_metrics": {"miou": 0.5},
            "class_names": list(CLASS_NAMES),
        },
        str(ckpt_path),
    )

    def _fake_build_model(arch: str, num_classes: int = 7, pretrained: bool = False) -> nn.Module:
        return TinySegNet(num_classes=num_classes)

    if "offroad_ml.models" in sys.modules:
        monkeypatch.setattr(sys.modules["offroad_ml.models"], "build_model", _fake_build_model)
    else:
        fake_mod = types.ModuleType("offroad_ml.models")
        fake_mod.build_model = _fake_build_model  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "offroad_ml.models", fake_mod)

    export_checkpoint_to_onnx(ckpt_path, onnx_path, parity_provider="cpu", parity_samples=1)

    rng = np.random.default_rng(5)
    eval_samples = [
        (
            rng.integers(0, 256, size=(32, 48, 3), dtype=np.uint8),
            rng.integers(0, NUM_CLASSES, size=(32, 48), dtype=np.uint8),
        )
        for _ in range(4)
    ]

    out_dir = tmp_path / "bench_out"
    results, report_paths = run_benchmark_suite(
        {"pytorch_fp32": ckpt_path, "onnx_cpu": onnx_path},
        eval_samples=eval_samples,
        input_size=(32, 48),
        warmup_iters=2,
        timed_iters=5,
        pytorch_device="cpu",
        output_dir=out_dir,
    )

    assert len(results) == 2
    by_name = {r.backend: r for r in results}
    assert by_name["pytorch_fp32"].accuracy["argmax_agreement_vs_fp32_pct"] == 100.0
    assert by_name["onnx_cpu"].accuracy["argmax_agreement_vs_fp32_pct"] == 100.0
    assert by_name["onnx_cpu"].accuracy["miou"] == pytest.approx(
        by_name["pytorch_fp32"].accuracy["miou"], abs=1e-6
    )
    assert by_name["onnx_cpu"].latency.mean_ms > 0.0
    assert by_name["onnx_cpu"].latency.fps > 0.0
    assert report_paths is not None
    assert Path(report_paths["json"]).is_file()
    assert Path(report_paths["markdown"]).is_file()
    assert Path(report_paths["pareto_png"]).is_file()
