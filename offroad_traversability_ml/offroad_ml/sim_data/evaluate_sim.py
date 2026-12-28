"""Sanity checks and evaluation for the four-world Gazebo adaptation run.

Run ``python -m offroad_ml.sim_data.evaluate_sim --sanity-only`` before training;
omit that flag to compare the PyTorch FP32 checkpoint with the TensorRT FP16 engine.
"""
from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from offroad_ml.datasets.offroad_dataset import OffroadSegmentationDataset, build_eval_transforms
from offroad_ml.metrics import SegmentationMetrics
from offroad_ml.models import load_model_from_checkpoint
from offroad_ml.taxonomy import CLASS_NAMES, NUM_CLASSES, colorize_mask
from offroad_ml.deploy.runtime import TensorRTSegmenter

WORLDS = ("forest", "hill", "park", "lake")
def _mask_counts(path: Path) -> List[int]:
    mask = np.asarray(Image.open(path), dtype=np.uint8)
    return np.bincount(mask.ravel(), minlength=NUM_CLASSES)[:NUM_CLASSES].astype(int).tolist()


def _sample_rows(root: Path) -> Dict[str, List[str]]:
    rows: Dict[str, List[str]] = {}
    for world in WORLDS:
        wd = root / world
        split_file = wd / "splits.json"
        if not split_file.is_file():
            raise FileNotFoundError(f"Missing split file: {split_file}")
        split_map = json.loads(split_file.read_text())
        names = [name for files in split_map.values() for name in files]
        if len(names) != len(set(names)):
            raise ValueError(f"Duplicate or overlapping poses in {split_file}")
        for split, files in split_map.items():
            rows.setdefault(split, []).extend(f"{world}/{name}" for name in files)
    return rows


def _representative(root: Path, world: str, files: Sequence[str]) -> str:
    candidates = []
    for name in files:
        p = root / world / "mask" / name
        if not p.is_file():
            continue
        counts = _mask_counts(p)
        # Favor lake frames with both mud and water, and other worlds with useful terrain diversity.
        score = counts[4] + counts[1] + counts[2]
        if world == "lake":
            # Joint coverage ensures the chosen shoreline frame shows mud and water.
            score = min(counts[4], counts[5]) * 2 + counts[4] + counts[5]
        elif world == "hill":
            # The hill sanity panel should show the road/trail class when available.
            score = counts[1] * 2 + counts[2] + counts[4]
        candidates.append((score, name))
    if not candidates:
        raise FileNotFoundError(f"No existing RGB/mask samples for {world}")
    return max(candidates)[1]


def make_pair_figure(root: Path, out_path: Path, split_map: Dict[str, List[str]]) -> None:
    fig, axes = plt.subplots(4, 2, figsize=(11, 14), dpi=130)
    for row, world in enumerate(WORLDS):
        files = [Path(x).name for x in split_map.get("val", []) if Path(x).parent.name == world]
        if not files:
            files = sorted((root / world / "mask").glob("*.png"))
            files = [p.name for p in files]
        name = _representative(root, world, files)
        rgb_path, mask_path = root / world / "rgb" / name, root / world / "mask" / name
        if not rgb_path.is_file() or not mask_path.is_file():
            raise FileNotFoundError(f"Missing pair for {world}/{name}")
        axes[row, 0].imshow(Image.open(rgb_path).convert("RGB"))
        axes[row, 1].imshow(colorize_mask(np.asarray(Image.open(mask_path), dtype=np.uint8)))
        axes[row, 0].set_title(f"{world}: RGB ({name})")
        axes[row, 1].set_title("Unified mask")
        for ax in axes[row]: ax.axis("off")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def sanity(root: Path, out_dir: Path) -> Dict[str, Any]:
    split_map = _sample_rows(root)
    summary: Dict[str, Any] = {"dataset_root": str(root), "splits": {}, "worlds": {}}
    for split, entries in split_map.items():
        counts = np.zeros(NUM_CLASSES, dtype=np.int64)
        worlds = Counter()
        for rel in entries:
            world, filename = rel.split("/", 1)
            mp = root / world / "mask" / filename
            ip = root / world / "rgb" / filename
            if not ip.is_file() or not mp.is_file():
                raise FileNotFoundError(f"Incomplete pair for {rel}")
            counts += np.asarray(_mask_counts(mp), dtype=np.int64)
            worlds[world] += 1
        summary["splits"][split] = {"images": len(entries), "world_counts": dict(worlds), "class_pixels": dict(zip(CLASS_NAMES, counts.tolist()))}
    for world in WORLDS:
        wd = root / world
        split_data = json.loads((wd / "splits.json").read_text())
        world_info: Dict[str, Any] = {"splits": {}, "class_pixels": dict.fromkeys(CLASS_NAMES, 0)}
        for split, files in split_data.items():
            acc = np.zeros(NUM_CLASSES, dtype=np.int64)
            for filename in files:
                mp = wd / "mask" / filename
                if mp.is_file(): acc += np.asarray(_mask_counts(mp), dtype=np.int64)
            world_info["splits"][split] = len(files)
            for i, cls in enumerate(CLASS_NAMES): world_info["class_pixels"][cls] += int(acc[i])
        summary["worlds"][world] = world_info
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "sim_pair_sanity.json").write_text(json.dumps(summary, indent=2))
    make_pair_figure(root, out_dir / "gazebo_pair_sanity.png", split_map)
    return summary


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _validate_logits(shape: Sequence[int], expected: tuple[int, ...], backend: str) -> None:
    if tuple(shape) != expected:
        raise ValueError(f"{backend} output shape {tuple(shape)} != expected {expected}")


@torch.inference_mode()
def full_eval(root: Path, out_dir: Path, checkpoint: Path, engine: Path, device_name: str) -> Dict[str, Any]:
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    if not engine.is_file():
        raise FileNotFoundError(engine)
    device = torch.device(device_name)
    model, ckpt = load_model_from_checkpoint(checkpoint, map_location=device)
    model.to(device).eval()
    h, w = (int(v) for v in ckpt.get("img_size", [384, 512]))
    ds = OffroadSegmentationDataset(
        root.parent,
        dataset_name="gazebo_sim",
        split="val",
        image_size=(h, w),
        gazebo_worlds=WORLDS,
        transforms=build_eval_transforms((h, w)),
    )
    missing = set(WORLDS) - {sample.sequence for sample in ds.samples}
    if missing:
        raise RuntimeError(f"Missing validation frames for {sorted(missing)}")
    trt = TensorRTSegmenter(engine, input_size=(h, w))
    trackers = {"pytorch_fp32": SegmentationMetrics(), "tensorrt_fp16": SegmentationMetrics()}
    world_trackers = {backend: {world: SegmentationMetrics() for world in WORLDS} for backend in trackers}
    per_backend_latency: Dict[str, List[float]] = {backend: [] for backend in trackers}
    disagreements = different = 0
    panels: List[tuple] = []
    try:
        model.eval()
        first_image, _ = ds[0]
        warmup = first_image.unsqueeze(0).to(device)
        expected_shape = (1, NUM_CLASSES, h, w)
        for _ in range(3):
            _sync(device)
            warm_logits = model(warmup)
            _sync(device)
            _validate_logits(tuple(warm_logits.shape), expected_shape, "PyTorch FP32")
            warm_numpy = trt.predict_logits(warmup.detach().cpu().numpy())
            _validate_logits(warm_numpy.shape, expected_shape, "TensorRT FP16")

        panel_candidates = _panel_candidates(ds)
        for index, sample in enumerate(ds.samples):
            inp, gt = ds[index]
            inp_cpu = inp.unsqueeze(0).contiguous()
            inp = inp_cpu.to(device)
            gt = gt.unsqueeze(0).to(device)
            _sync(device)
            t0 = time.perf_counter()
            logits_t = model(inp)
            _sync(device)
            per_backend_latency["pytorch_fp32"].append(time.perf_counter() - t0)
            _validate_logits(tuple(logits_t.shape), expected_shape, "PyTorch FP32")
            t0 = time.perf_counter()
            logits_n = trt.predict_logits(inp_cpu.numpy())
            per_backend_latency["tensorrt_fp16"].append(time.perf_counter() - t0)
            _validate_logits(logits_n.shape, expected_shape, "TensorRT FP16")
            logits_r = torch.from_numpy(logits_n).to(device)
            trackers["pytorch_fp32"].update(logits_t, gt)
            trackers["tensorrt_fp16"].update(logits_r, gt)
            world = sample.sequence
            if world in WORLDS:
                world_trackers["pytorch_fp32"][world].update(logits_t, gt)
                world_trackers["tensorrt_fp16"][world].update(logits_r, gt)
            pt = logits_t.argmax(1)
            pr = logits_r.argmax(1)
            disagreements += int((pt != pr).sum().item())
            different += int(pt.numel())
            if index in panel_candidates:
                rgb = np.asarray(Image.open(sample.image_path).convert("RGB"))
                panels.append((rgb, gt[0].cpu().numpy(), pr[0].cpu().numpy(), sample.sample_id))
    finally:
        trt.close()
    results: Dict[str, Any] = {
        "dataset_root": str(root),
        "checkpoint": str(checkpoint),
        "engine": str(engine),
        "num_val_images": len(ds),
        "image_size": [h, w],
        "models": {},
        "worlds": {},
        "parity": {"pixel_disagreement_rate": disagreements / max(1, different)},
    }
    sanity_file = out_dir / "sim_pair_sanity.json"
    if sanity_file.is_file():
        results["dataset_sanity"] = json.loads(sanity_file.read_text(encoding="utf-8"))
    for backend, tracker in trackers.items():
        durations = np.asarray(per_backend_latency[backend], dtype=np.float64) * 1000.0
        result = tracker.compute()
        result["latency_ms_per_image_mean"] = float(np.mean(durations))
        result["latency_ms_per_image_p95"] = float(np.percentile(durations, 95))
        results["models"][backend] = result
        results["worlds"][backend] = {world: world_trackers[backend][world].compute() for world in WORLDS}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "sim_eval_metrics.json").write_text(json.dumps(results, indent=2))
    _write_qualitative(panels, out_dir / "sim_4world_qualitative.png")
    _write_report(results, out_dir / "sim_adaptation_report.md")
    return results


def _panel_candidates(ds: OffroadSegmentationDataset) -> set[int]:
    candidates: set[int] = set()
    for world in WORLDS:
        rows = [(i, sample) for i, sample in enumerate(ds.samples) if sample.sequence == world]
        ranked = []
        for i, sample in rows:
            counts = np.bincount(ds.load_raw_mask(sample).ravel(), minlength=NUM_CLASSES)
            if world == "lake":
                score = min(int(counts[4]), int(counts[5])) * 2 + int(counts[4]) + int(counts[5])
            elif world == "hill":
                score = int(counts[1]) * 2 + int(counts[2]) + int(counts[4])
            else:
                score = int(counts[1]) + int(counts[2]) + int(counts[4]) + int(counts[5])
            ranked.append((score, i))
        candidates.update(i for _, i in sorted(ranked, reverse=True)[:2])
    return candidates


def _write_qualitative(panels: Sequence[tuple], path: Path) -> None:
    fig, axes = plt.subplots(len(panels), 3, figsize=(12, max(3, 3 * len(panels))), squeeze=False)
    for i, (rgb, gt, pred, label) in enumerate(panels):
        for ax, img, title in zip(axes[i], (rgb, colorize_mask(gt), colorize_mask(pred)), ("RGB", "Ground truth", "TensorRT FP16 prediction")):
            ax.imshow(img)
            ax.set_title(f"{label} — {title}")
            ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def _write_report(data: Dict[str, Any], path: Path) -> None:
    models = data["models"]
    delta = 100 * (models["tensorrt_fp16"]["overall_miou"] - models["pytorch_fp32"]["overall_miou"])
    lines = [
        "# Four-world Gazebo adaptation evaluation", "",
        f"Both backends used the same {data['num_val_images']} validation poses. The training "
        "run selected its checkpoint on this spatial split. The test poses remain separate.",
        "", "Each timing covers one forward pass after three warmups. TensorRT includes "
        "host/device transfers. PyTorch uses a GPU-resident input when running on CUDA.",
        "", "| Backend | mIoU | Terrain mIoU | Hazard mIoU | Mean (ms) | p95 (ms) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for backend, r in models.items():
        lines.append(f"| {backend} | {r['overall_miou']:.4f} | {r['terrain_miou']:.4f} | "
                     f"{r['hazard_miou']:.4f} | {r['latency_ms_per_image_mean']:.2f} | "
                     f"{r['latency_ms_per_image_p95']:.2f} |")
    lines += ["", f"FP16 changed mIoU by {delta:+.3f} percentage points. "
              f"The backends disagreed on {data['parity']['pixel_disagreement_rate']:.4%} of pixels.",
              "", "## Per-world IoU", "",
              "Means include classes present in the ground truth. A dash indicates no labeled pixels.",
              "", "| Backend | World | mIoU | " + " | ".join(CLASS_NAMES) + " |",
              "|---|---|" + "---:|" * (1 + len(CLASS_NAMES))]
    for backend, world_results in data["worlds"].items():
        for world, result in [("all", models[backend]), *world_results.items()]:
            scores = [result["per_class_iou"][name] for name in CLASS_NAMES]
            cells = " | ".join("—" if score is None else f"{score:.4f}" for score in scores)
            lines.append(f"| {backend} | {world} | {result['overall_miou']:.4f} | {cells} |")
    lines += ["", "![RGB, ground truth and FP16 predictions](sim_4world_qualitative.png)"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    here = Path(__file__).resolve().parents[2]
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset-root", type=Path, default=here.parent / "datasets/gazebo_sim")
    p.add_argument("--checkpoint", type=Path, default=here / "checkpoints/segformer_b0_gazebo_4world.pth")
    p.add_argument("--engine", type=Path, default=here / "engines/segformer_b0_gazebo_4world_fp16.engine")
    p.add_argument("--report-dir", type=Path, default=here / "reports/sim_adaptation")
    p.add_argument("--sanity-only", action="store_true", help="Summarize pairs/splits and write sanity montage; skip model loading.")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.sanity_only:
        print(json.dumps(sanity(args.dataset_root, args.report_dir), indent=2))
        return 0
    print(json.dumps(full_eval(args.dataset_root, args.report_dir, args.checkpoint, args.engine, args.device), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
