"""Fine-tune the SegFormer B0 baseline on spatially split Gazebo imagery."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader

from offroad_ml.datasets.offroad_dataset import (
    OffroadSegmentationDataset,
    build_eval_transforms,
    build_train_transforms,
)
from offroad_ml.losses import (
    MultiClassFocalLoss,
    MultiClassSoftDiceLoss,
    compute_enet_class_weights,
)
from offroad_ml.metrics import SegmentationMetrics
from offroad_ml.models import load_model_from_checkpoint
from offroad_ml.taxonomy import CLASS_NAMES, NUM_CLASSES
from offroad_ml.train import save_checkpoint


DEFAULT_WS = Path(__file__).resolve().parents[3]
DEFAULT_INIT = DEFAULT_WS / "offroad_traversability_ml/checkpoints/segformer_b0_ce_baseline.pth"
DEFAULT_OUTPUT = DEFAULT_WS / "offroad_traversability_ml/checkpoints/segformer_b0_gazebo_4world.pth"


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_WS / "datasets")
    parser.add_argument("--init-checkpoint", type=Path, default=DEFAULT_INIT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--worlds", nargs="+", default=["forest", "hill", "park", "lake"])
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--backbone-lr", type=float, default=2e-5)
    parser.add_argument("--head-lr", type=float, default=2e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--no-amp", action="store_true")
    args = parser.parse_args(argv)
    if min(args.epochs, args.batch_size, args.grad_accum) < 1:
        parser.error("epochs, batch size, and gradient accumulation must be positive")
    return args


def _class_weights(dataset: OffroadSegmentationDataset, device: torch.device) -> torch.Tensor:
    counts = np.zeros(NUM_CLASSES, dtype=np.int64)
    for sample in dataset.samples:
        mask = dataset.load_raw_mask(sample)
        counts += np.bincount(mask.reshape(-1), minlength=NUM_CLASSES)[:NUM_CLASSES]
    return compute_enet_class_weights(counts, num_classes=NUM_CLASSES, max_ratio=5.0).to(device)


@torch.no_grad()
def _evaluate(model: torch.nn.Module, loader: DataLoader, device: torch.device, amp: bool) -> dict:
    model.eval()
    metrics = SegmentationMetrics(num_classes=NUM_CLASSES, class_names=CLASS_NAMES)
    for images, masks in loader:
        images, masks = images.to(device, non_blocking=True), masks.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=amp, dtype=torch.float16):
            logits = model(images)
        metrics.update(logits, masks)
    return metrics.compute()


def train(args: argparse.Namespace) -> dict:
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda" and not args.no_amp
    size = (384, 512)
    train_ds = OffroadSegmentationDataset(
        args.data_root, dataset_name="gazebo_sim", split="train", image_size=size,
        transforms=build_train_transforms(size), gazebo_worlds=args.worlds,
    )
    val_ds = OffroadSegmentationDataset(
        args.data_root, dataset_name="gazebo_sim", split="val", image_size=size,
        transforms=build_eval_transforms(size), gazebo_worlds=args.worlds,
    )
    if not train_ds or not val_ds:
        raise RuntimeError(f"Gazebo train/val split must both be nonempty (train={len(train_ds)}, val={len(val_ds)}).")
    for ds in (train_ds, val_ds):
        missing = set(args.worlds) - {sample.sequence for sample in ds.samples}
        if missing:
            raise RuntimeError(f"Missing {ds.split} samples for {sorted(missing)}")
    if {sample.image_path for sample in train_ds.samples} & {sample.image_path for sample in val_ds.samples}:
        raise ValueError("Train and validation samples overlap")
    class_weights = _class_weights(train_ds, device)
    # Shoreline pixels make up less than 1% of the training set. Give
    # close views extra independently augmented crops without changing val.
    original_samples = len(train_ds)
    for sample in train_ds.samples.copy():
        if sample.sequence == "lake":
            mask = train_ds.load_raw_mask(sample)
            if np.mean(mask == 4) > 0.002:
                train_ds.samples.extend([sample] * 3)
            elif np.mean(mask == 5) > 0.01:
                train_ds.samples.append(sample)
    workers = max(0, args.num_workers)
    generator = torch.Generator().manual_seed(args.seed)

    def seed_worker(worker_id: int) -> None:
        worker_seed = torch.initial_seed() % (2 ** 32)
        np.random.seed(worker_seed)
        random.seed(worker_seed)
        if hasattr(train_ds.transforms, "set_random_seed"):
            train_ds.transforms.set_random_seed(worker_seed)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=workers,
                              pin_memory=amp, drop_last=False, persistent_workers=workers > 0,
                              generator=generator, worker_init_fn=seed_worker)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=workers,
                            pin_memory=amp, persistent_workers=workers > 0)

    model, init = load_model_from_checkpoint(args.init_checkpoint, map_location="cpu")
    if init["arch"] != "segformer_b0":
        raise ValueError(f"Expected segformer_b0 initialization, found {init['arch']!r}.")
    model.to(device)
    groups = model.get_param_groups(backbone_lr=args.backbone_lr, head_lr=args.head_lr, weight_decay=0.01)
    optimizer = torch.optim.AdamW(groups, betas=(0.9, 0.999), eps=1e-8)
    grad_accum = max(1, args.grad_accum)
    steps = max(1, (len(train_loader) + grad_accum - 1) // grad_accum)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, steps * args.epochs))
    ce = torch.nn.CrossEntropyLoss(weight=class_weights)
    focal = MultiClassFocalLoss(gamma=2.0, class_weights=class_weights)
    dice = MultiClassSoftDiceLoss(present_only=True)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    best = -1.0
    history = []
    train_config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    train_config.update(train_frames=original_samples, augmented_draws_per_epoch=len(train_ds),
                        validation_frames=len(val_ds))
    print(f"Training on {original_samples} frames ({len(train_ds)} draws), validating on {len(val_ds)}", flush=True)
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        optimizer.zero_grad(set_to_none=True)
        for batch_idx, (images, masks) in enumerate(train_loader, start=1):
            images, masks = images.to(device, non_blocking=True), masks.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=amp, dtype=torch.float16):
                logits = model(images)
                loss = ce(logits.float(), masks) + focal(logits, masks) + 0.5 * dice(logits, masks)
                group_start = (batch_idx - 1) // grad_accum * grad_accum
                scaled_loss = loss / min(grad_accum, len(train_loader) - group_start)
            scaler.scale(scaled_loss).backward()
            total_loss += float(loss.detach())
            if batch_idx % grad_accum == 0 or batch_idx == len(train_loader):
                old_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                if scaler.get_scale() >= old_scale:
                    scheduler.step()
        val = _evaluate(model, val_loader, device, amp)
        score = float(val["overall_miou"])
        history.append({"epoch": epoch, "train_loss": total_loss / len(train_loader),
                        "val_overall_miou": score, "val_metrics": val})
        print(f"epoch {epoch:02d}/{args.epochs} loss={history[-1]['train_loss']:.4f} val_mIoU={score:.4f}", flush=True)
        if score > best:
            best = score
            save_checkpoint(args.output, arch="segformer_b0", model=model, img_size=size, epoch=epoch,
                            val_metrics=val, train_config=train_config, history=history)
    summary = {"exp_name": "segformer_b0_gazebo_4world", "arch": "segformer_b0",
               "best_epoch": max(history, key=lambda row: row["val_overall_miou"])["epoch"],
               "best_val_miou": best, "train_config": train_config, "history": history}
    history_path = args.output.with_suffix(".history.json")
    history_path.parent.mkdir(parents=True, exist_ok=True)
    history_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return {**summary, "output": str(args.output)}


def main(argv: Optional[Sequence[str]] = None) -> None:
    train(parse_args(argv))


if __name__ == "__main__":
    main()
