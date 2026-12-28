"""Edge deployment, ONNX/TensorRT export, and runtime inference for off-road UGV perception.

Deliberately avoids eager PyTorch imports at package import time so lean ROS 2
deployment nodes (Checkpoint 4) can import :class:`TensorRTSegmenter` or
:class:`ONNXSegmenter` without pulling PyTorch into unified Jetson memory.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from offroad_ml.deploy.runtime import (
    CLASS_COSTS,
    IMAGENET_MEAN,
    IMAGENET_STD,
    SUPPORTED_BACKENDS,
    BaseSegmenter,
    CudaDeviceBuffer,
    CudaRuntime,
    ONNXSegmenter,
    PyTorchSegmenter,
    SegmentationResult,
    TensorRTSegmenter,
    create_segmenter,
    expected_valid_traversability_cost,
    postprocess_logits,
    preprocess_image,
)

if TYPE_CHECKING:
    from offroad_ml.deploy.benchmark_edge import (
        BackendBenchmarkResult,
        ConfusionMatrixEvaluator,
        JetsonMemoryBudget,
        generate_benchmark_reports,
        run_benchmark_suite,
    )
    from offroad_ml.deploy.build_tensorrt import (
        OffroadInt8EntropyCalibrator,
        TensorRTBuildReport,
        build_tensorrt_engine,
        collect_stratified_calibration_paths,
    )
    from offroad_ml.deploy.export_onnx import (
        OnnxExportReport,
        OnnxParityResult,
        clamp_onnx_ir_version,
        export_checkpoint_to_onnx,
        export_model_to_onnx,
        verify_onnx_parity,
    )

_LAZY_EXPORTS = {
    # export_onnx
    "OnnxExportReport": ("offroad_ml.deploy.export_onnx", "OnnxExportReport"),
    "OnnxParityResult": ("offroad_ml.deploy.export_onnx", "OnnxParityResult"),
    "clamp_onnx_ir_version": ("offroad_ml.deploy.export_onnx", "clamp_onnx_ir_version"),
    "export_checkpoint_to_onnx": ("offroad_ml.deploy.export_onnx", "export_checkpoint_to_onnx"),
    "export_model_to_onnx": ("offroad_ml.deploy.export_onnx", "export_model_to_onnx"),
    "verify_onnx_parity": ("offroad_ml.deploy.export_onnx", "verify_onnx_parity"),
    # build_tensorrt
    "OffroadInt8EntropyCalibrator": (
        "offroad_ml.deploy.build_tensorrt",
        "OffroadInt8EntropyCalibrator",
    ),
    "TensorRTBuildReport": ("offroad_ml.deploy.build_tensorrt", "TensorRTBuildReport"),
    "build_tensorrt_engine": ("offroad_ml.deploy.build_tensorrt", "build_tensorrt_engine"),
    "collect_stratified_calibration_paths": (
        "offroad_ml.deploy.build_tensorrt",
        "collect_stratified_calibration_paths",
    ),
    # benchmark_edge
    "BackendBenchmarkResult": ("offroad_ml.deploy.benchmark_edge", "BackendBenchmarkResult"),
    "ConfusionMatrixEvaluator": ("offroad_ml.deploy.benchmark_edge", "ConfusionMatrixEvaluator"),
    "JetsonMemoryBudget": ("offroad_ml.deploy.benchmark_edge", "JetsonMemoryBudget"),
    "generate_benchmark_reports": (
        "offroad_ml.deploy.benchmark_edge",
        "generate_benchmark_reports",
    ),
    "run_benchmark_suite": ("offroad_ml.deploy.benchmark_edge", "run_benchmark_suite"),
}

__all__ = [
    "CLASS_COSTS",
    "IMAGENET_MEAN",
    "IMAGENET_STD",
    "SUPPORTED_BACKENDS",
    "BaseSegmenter",
    "CudaDeviceBuffer",
    "CudaRuntime",
    "ONNXSegmenter",
    "PyTorchSegmenter",
    "SegmentationResult",
    "TensorRTSegmenter",
    "create_segmenter",
    "expected_valid_traversability_cost",
    "postprocess_logits",
    "preprocess_image",
    *_LAZY_EXPORTS.keys(),
]


def __getattr__(name: str) -> Any:
    if name in _LAZY_EXPORTS:
        module_name, attr_name = _LAZY_EXPORTS[name]
        module = __import__(module_name, fromlist=[attr_name])
        return getattr(module, attr_name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
