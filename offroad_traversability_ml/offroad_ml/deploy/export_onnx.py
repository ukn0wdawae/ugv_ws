"""Export trained off-road segmentation checkpoints to verified static ONNX graphs.

Key compatibility safeguards for the ``ugv-gazebo`` / Jetson edge stack:
  - Exports with ``opset_version=17``, constant folding enabled, and static
    ``(1, 3, H, W)`` input named ``"input"`` and output named ``"logits"``.
  - Explicitly clamps ``model_proto.ir_version = min(model_proto.ir_version, 10)``
    because ``onnx 1.23+`` defaults to IR 14 while ``onnxruntime-gpu 1.23.2``
    supports up to IR 11.
  - Validates the exported protobuf via ``onnx.checker.check_model``.
  - Verifies numerical parity (``max_abs_diff``, ``mean_abs_diff``, and
    ``argmax_agreement_pct``) between PyTorch FP32 and ONNX Runtime.
"""

from __future__ import annotations

import argparse
import json
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple, Union

import numpy as np
import onnx
import torch
import torch.nn as nn

from offroad_ml.deploy.runtime import (
    ONNXSegmenter,
    load_pytorch_checkpoint,
    normalize_image_size,
)


@dataclass
class OnnxParityResult:
    """Numerical parity metrics comparing PyTorch FP32 vs ONNX Runtime outputs."""

    provider: str
    num_samples: int
    max_abs_diff: float
    mean_abs_diff: float
    argmax_agreement_pct: float
    max_abs_tol: float
    min_argmax_agreement_pct: float
    passed: bool

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class OnnxExportReport:
    """Structured report emitted after ONNX export and verification."""

    onnx_path: str
    checkpoint_path: Optional[str]
    arch: str
    num_classes: int
    input_size: Tuple[int, int]
    opset_version: int
    ir_version: int
    file_size_mb: float
    num_nodes: int
    parity: Optional[OnnxParityResult] = None

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["input_size"] = list(self.input_size)
        return data


def clamp_onnx_ir_version(
    onnx_path: Union[str, Path],
    *,
    max_ir_version: int = 10,
    run_checker: bool = True,
) -> Tuple[int, int]:
    """Clamp an ONNX file's ``ir_version`` to ``<= max_ir_version`` and validate it.

    Returns
    -------
    tuple of ``(ir_version, num_nodes)``
    """
    path = Path(onnx_path)
    proto = onnx.load(str(path))
    if proto.ir_version > int(max_ir_version):
        proto.ir_version = int(max_ir_version)
        onnx.save(proto, str(path))
    if run_checker:
        onnx.checker.check_model(str(path))
    return int(proto.ir_version), len(proto.graph.node)


def verify_onnx_parity(
    model: nn.Module,
    onnx_path: Union[str, Path],
    input_size: Tuple[int, int],
    *,
    provider: str = "cpu",
    num_samples: int = 3,
    seed: int = 42,
    max_abs_tol: float = 1e-3,
    min_argmax_agreement_pct: float = 99.9,
) -> OnnxParityResult:
    """Compare PyTorch FP32 logits against ONNX Runtime on deterministic random inputs."""
    h, w = normalize_image_size(input_size)
    rng = np.random.default_rng(seed)

    # Evaluate PyTorch reference on CPU for deterministic FP32 reference parity
    # (or CUDA if provider == 'cuda' and model is already on CUDA)
    dev_str = "cuda" if provider.lower() in ("cuda", "gpu") else "cpu"
    orig_device = next(model.parameters(), torch.empty(0)).device
    was_training = model.training
    model.eval()
    if dev_str == "cpu" and orig_device.type != "cpu":
        ref_model = model.to("cpu")
    else:
        ref_model = model

    max_abs_diff = 0.0
    abs_diff_sum = 0.0
    total_elements = 0
    matching_pixels = 0
    total_pixels = 0

    with ONNXSegmenter(onnx_path, device=dev_str, input_size=(h, w)) as ort_seg:
        with torch.inference_mode():
            for _ in range(max(1, int(num_samples))):
                x_np = rng.standard_normal((1, 3, h, w)).astype(np.float32)
                x_t = torch.from_numpy(x_np).to(next(ref_model.parameters(), torch.empty(0)).device)
                pt_out = ref_model(x_t)
                if hasattr(pt_out, "logits"):
                    pt_out = pt_out.logits
                pt_np = pt_out.detach().float().cpu().numpy()

                ort_np = ort_seg.predict_logits(x_np)
                if pt_np.shape != ort_np.shape:
                    raise RuntimeError(
                        f"Shape mismatch between PyTorch {pt_np.shape} and ONNX {ort_np.shape}"
                    )

                diff = np.abs(pt_np - ort_np)
                max_abs_diff = max(max_abs_diff, float(diff.max()))
                abs_diff_sum += float(diff.sum())
                total_elements += int(diff.size)

                pt_cls = np.argmax(pt_np, axis=1)
                ort_cls = np.argmax(ort_np, axis=1)
                matching_pixels += int(np.sum(pt_cls == ort_cls))
                total_pixels += int(pt_cls.size)

    if orig_device.type != next(ref_model.parameters(), torch.empty(0)).device.type:
        ref_model.to(orig_device)
    if was_training:
        model.train()

    mean_abs_diff = abs_diff_sum / max(total_elements, 1)
    argmax_pct = 100.0 * matching_pixels / max(total_pixels, 1)
    passed = (max_abs_diff <= float(max_abs_tol)) and (
        argmax_pct >= float(min_argmax_agreement_pct)
    )

    return OnnxParityResult(
        provider="CUDAExecutionProvider" if dev_str == "cuda" else "CPUExecutionProvider",
        num_samples=int(num_samples),
        max_abs_diff=max_abs_diff,
        mean_abs_diff=mean_abs_diff,
        argmax_agreement_pct=argmax_pct,
        max_abs_tol=float(max_abs_tol),
        min_argmax_agreement_pct=float(min_argmax_agreement_pct),
        passed=passed,
    )


def export_model_to_onnx(
    model: nn.Module,
    output_path: Union[str, Path],
    input_size: Tuple[int, int] = (384, 512),
    *,
    arch: str = "custom",
    num_classes: Optional[int] = None,
    checkpoint_path: Optional[Union[str, Path]] = None,
    opset_version: int = 17,
    max_ir_version: int = 10,
    input_name: str = "input",
    output_name: str = "logits",
    use_dynamo: bool = False,
    verify_parity: bool = True,
    parity_provider: str = "cpu",
    parity_samples: int = 3,
    max_abs_tol: float = 1e-3,
    min_argmax_agreement_pct: float = 99.9,
    strict_parity: bool = True,
) -> OnnxExportReport:
    """Export an instantiated PyTorch ``nn.Module`` to a verified static ONNX graph."""
    h, w = normalize_image_size(input_size)
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    was_training = model.training
    orig_device = next(model.parameters(), torch.empty(0)).device
    model_cpu = model.to("cpu").eval()
    dummy_input = torch.randn(1, 3, h, w, dtype=torch.float32, device="cpu")

    with torch.inference_mode():
        sample_out = model_cpu(dummy_input)
        if hasattr(sample_out, "logits"):
            sample_out = sample_out.logits
        if sample_out.ndim != 4:
            raise ValueError(
                f"Expected 4D output logits (1, C, H, W), got shape {tuple(sample_out.shape)}"
            )
        inferred_classes = int(sample_out.shape[1])

    resolved_classes = int(num_classes) if num_classes is not None else inferred_classes

    export_kwargs: Dict[str, Any] = {
        "opset_version": int(opset_version),
        "input_names": [input_name],
        "output_names": [output_name],
        "do_constant_folding": True,
        "dynamo": bool(use_dynamo),
    }
    if use_dynamo:
        export_kwargs["external_data"] = False

    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=".*legacy TorchScript-based ONNX export.*",
            category=DeprecationWarning,
        )
        warnings.filterwarnings(
            "ignore",
            category=DeprecationWarning,
            module=r"torch\.onnx.*",
        )
        torch.onnx.export(model_cpu, (dummy_input,), str(out_path), **export_kwargs)

    ir_version, num_nodes = clamp_onnx_ir_version(
        out_path,
        max_ir_version=max_ir_version,
        run_checker=True,
    )

    parity: Optional[OnnxParityResult] = None
    if verify_parity:
        parity = verify_onnx_parity(
            model_cpu,
            out_path,
            (h, w),
            provider=parity_provider,
            num_samples=parity_samples,
            max_abs_tol=max_abs_tol,
            min_argmax_agreement_pct=min_argmax_agreement_pct,
        )
        if strict_parity and not parity.passed:
            raise RuntimeError(
                f"ONNX numerical parity check FAILED: max_abs_diff={parity.max_abs_diff:.6g} "
                f"(tol={parity.max_abs_tol}), argmax_agreement={parity.argmax_agreement_pct:.3f}% "
                f"(min={parity.min_argmax_agreement_pct}%)"
            )

    if orig_device.type != "cpu":
        model.to(orig_device)
    if was_training:
        model.train()

    file_size_mb = out_path.stat().st_size / (1024.0 * 1024.0)
    return OnnxExportReport(
        onnx_path=str(out_path),
        checkpoint_path=str(checkpoint_path) if checkpoint_path is not None else None,
        arch=arch,
        num_classes=resolved_classes,
        input_size=(h, w),
        opset_version=int(opset_version),
        ir_version=ir_version,
        file_size_mb=file_size_mb,
        num_nodes=num_nodes,
        parity=parity,
    )


def export_checkpoint_to_onnx(
    checkpoint_path: Union[str, Path],
    output_path: Union[str, Path],
    *,
    arch: Optional[str] = None,
    num_classes: Optional[int] = None,
    input_size: Optional[Union[int, Sequence[int]]] = None,
    opset_version: int = 17,
    max_ir_version: int = 10,
    use_dynamo: bool = False,
    verify_parity: bool = True,
    parity_provider: str = "cpu",
    parity_samples: int = 3,
    max_abs_tol: float = 1e-3,
    min_argmax_agreement_pct: float = 99.9,
    strict_parity: bool = True,
    save_report_json: Optional[Union[str, Path]] = None,
) -> OnnxExportReport:
    """Load a ``.pth`` checkpoint via ``build_model`` and export a verified ONNX graph."""
    model, meta = load_pytorch_checkpoint(
        checkpoint_path,
        device="cpu",
        arch=arch,
        num_classes=num_classes,
        img_size=input_size,
    )
    hw = normalize_image_size(meta["img_size"])
    report = export_model_to_onnx(
        model,
        output_path,
        input_size=hw,
        arch=meta["arch"],
        num_classes=int(meta["num_classes"]),
        checkpoint_path=checkpoint_path,
        opset_version=opset_version,
        max_ir_version=max_ir_version,
        use_dynamo=use_dynamo,
        verify_parity=verify_parity,
        parity_provider=parity_provider,
        parity_samples=parity_samples,
        max_abs_tol=max_abs_tol,
        min_argmax_agreement_pct=min_argmax_agreement_pct,
        strict_parity=strict_parity,
    )
    if save_report_json is not None:
        rpath = Path(save_report_json)
        rpath.parent.mkdir(parents=True, exist_ok=True)
        rpath.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
    return report


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export a trained off-road segmentation .pth checkpoint to verified ONNX."
    )
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to .pth checkpoint.")
    parser.add_argument("--output", type=Path, required=True, help="Destination .onnx path.")
    parser.add_argument("--arch", type=str, default=None, help="Override architecture name.")
    parser.add_argument("--num-classes", type=int, default=None, help="Override class count.")
    parser.add_argument(
        "--img-size",
        type=int,
        nargs=2,
        metavar=("H", "W"),
        default=None,
        help="Override static input spatial size (H W), e.g. 384 512.",
    )
    parser.add_argument("--opset", type=int, default=17, help="ONNX opset version (default: 17).")
    parser.add_argument(
        "--max-ir-version",
        type=int,
        default=10,
        help="Maximum ONNX IR version cap for ORT compatibility (default: 10).",
    )
    parser.add_argument(
        "--dynamo",
        action="store_true",
        help="Use torch.export dynamo ONNX exporter instead of legacy TorchScript exporter.",
    )
    parser.add_argument(
        "--skip-parity",
        action="store_true",
        help="Skip numerical parity verification against ONNX Runtime.",
    )
    parser.add_argument(
        "--parity-provider",
        choices=("cpu", "cuda"),
        default="cpu",
        help="ONNX Runtime provider for numerical parity check (default: cpu).",
    )
    parser.add_argument(
        "--parity-samples",
        type=int,
        default=3,
        help="Number of random tensors for numerical parity check (default: 3).",
    )
    parser.add_argument(
        "--max-abs-tol",
        type=float,
        default=1e-3,
        help="Maximum allowed absolute logit difference (default: 1e-3).",
    )
    parser.add_argument(
        "--report-json",
        type=Path,
        default=None,
        help="Optional path to save JSON export & parity report.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _parse_args(argv)
    report = export_checkpoint_to_onnx(
        checkpoint_path=args.checkpoint,
        output_path=args.output,
        arch=args.arch,
        num_classes=args.num_classes,
        input_size=args.img_size,
        opset_version=args.opset,
        max_ir_version=args.max_ir_version,
        use_dynamo=args.dynamo,
        verify_parity=not args.skip_parity,
        parity_provider=args.parity_provider,
        parity_samples=args.parity_samples,
        max_abs_tol=args.max_abs_tol,
        save_report_json=args.report_json,
    )
    print(json.dumps(report.to_dict(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
