"""CLI training script for Checkpoint 2 off-road semantic segmentation models.

Supports:
- Architectures: ``segformer_b0``, ``segformer_b2``, ``ddrnet23_slim``
- Losses: ``ce`` (StandardCELoss), ``imbalance`` (ImbalanceTraversabilityLoss),
  ``kd`` (DistillationLoss with frozen teacher checkpoint)
- AMP FP16, gradient accumulation, cosine warmup LR, optional step-warmed EMA,
  DDRNet deep-supervision auxiliary head, and best-checkpoint saving by
  validation terrain+hazard mIoU.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from offroad_ml.datasets.offroad_dataset import (
    OffroadSegmentationDataset,
    build_eval_transforms,
    build_train_transforms,
    compute_class_pixel_frequencies,
)
from offroad_ml.losses import (
    DistillationLoss,
    ImbalanceTraversabilityLoss,
    StandardCELoss,
    compute_enet_class_weights,
)
from offroad_ml.metrics import SegmentationMetrics
from offroad_ml.models import SUPPORTED_ARCHITECTURES, build_model, load_model_from_checkpoint
from offroad_ml.taxonomy import CLASS_NAMES, NUM_CLASSES


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class ModelEMA:
    """Exponential Moving Average of model weights with early-step warmup."""

    def __init__(self, model: nn.Module, decay: float = 0.995) -> None:
        self.decay = float(decay)
        self.num_updates = 0
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.num_updates += 1
        d = min(self.decay, (1.0 + self.num_updates) / (10.0 + self.num_updates))
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            src = msd[k].detach()
            if v.dtype.is_floating_point:
                v.mul_(d).add_(src, alpha=1.0 - d)
            else:
                v.copy_(src)


def load_or_compute_class_counts(
    train_dataset: OffroadSegmentationDataset,
    freq_cache_path: Optional[Path] = None,
) -> np.ndarray:
    """Load precomputed combined_train pixel counts or compute them from ``train_dataset``."""
    if freq_cache_path is not None and freq_cache_path.is_file():
        data = json.loads(freq_cache_path.read_text(encoding="utf-8"))
        if "combined_train" in data and "pixel_counts" in data["combined_train"]:
            pc = data["combined_train"]["pixel_counts"]
            if all(name in pc for name in CLASS_NAMES):
                return np.array([int(pc[name]) for name in CLASS_NAMES], dtype=np.int64)
    stats = compute_class_pixel_frequencies(train_dataset, ignore_index=None)
    return stats["pixel_counts"]


@torch.no_grad()
def evaluate_loader(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    *,
    amp: bool = True,
) -> Dict[str, Any]:
    model.eval()
    tracker = SegmentationMetrics(num_classes=NUM_CLASSES, class_names=CLASS_NAMES)
    use_amp = amp and device.type == "cuda"
    for batch in loader:
        images, masks = batch[0], batch[1]
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.float16):
            logits = model(images)
        tracker.update(logits, masks)
    return tracker.compute()


def build_optimizer(
    model: nn.Module,
    backbone_lr: float,
    head_lr: float,
    weight_decay: float,
) -> torch.optim.Optimizer:
    if hasattr(model, "get_param_groups"):
        groups = model.get_param_groups(
            backbone_lr=backbone_lr,
            head_lr=head_lr,
            weight_decay=weight_decay,
        )
    else:
        groups = [{"params": model.parameters(), "lr": head_lr, "weight_decay": weight_decay}]
    return torch.optim.AdamW(groups, betas=(0.9, 0.999), eps=1e-8)


def build_cosine_warmup_scheduler(
    optimizer: torch.optim.Optimizer,
    total_steps: int,
    warmup_steps: int,
    min_lr_ratio: float = 0.01,
) -> torch.optim.lr_scheduler.LambdaLR:
    total_steps = max(1, int(total_steps))
    warmup_steps = max(0, min(int(warmup_steps), total_steps - 1))

    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        progress = min(max(progress, 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)


def save_checkpoint(
    path: Path,
    *,
    arch: str,
    model: nn.Module,
    img_size: Sequence[int],
    epoch: int,
    val_metrics: Dict[str, Any],
    train_config: Optional[Dict[str, Any]] = None,
    history: Optional[List[Dict[str, Any]]] = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cpu_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    payload: Dict[str, Any] = {
        "arch": str(arch),
        "num_classes": int(NUM_CLASSES),
        "img_size": [int(img_size[0]), int(img_size[1])],
        "state_dict": cpu_state,
        "epoch": int(epoch),
        "val_metrics": val_metrics,
        "class_names": list(CLASS_NAMES),
    }
    if train_config is not None:
        payload["train_config"] = train_config
    if history is not None:
        payload["history"] = history
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp_path)
    os.replace(tmp_path, path)
    try:
        os.chmod(path, 0o666)
    except OSError:
        pass


def train_experiment(args: argparse.Namespace) -> Dict[str, Any]:
    seed_everything(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    img_size = (int(args.img_height), int(args.img_width))
    sources = tuple(args.sources)
    data_root = Path(args.data_root)

    train_ds = OffroadSegmentationDataset(
        data_root,
        dataset_name="combined",
        split="train",
        image_size=img_size,
        transforms=build_train_transforms(img_size),
        sources=sources,
        cache_rugd_unified_masks=True,
    )
    val_ds = OffroadSegmentationDataset(
        data_root,
        dataset_name="combined",
        split="val",
        image_size=img_size,
        transforms=build_eval_transforms(img_size),
        sources=sources,
        cache_rugd_unified_masks=True,
    )

    if len(train_ds) == 0 or len(val_ds) == 0:
        raise RuntimeError(
            f"Empty dataset under {data_root} (train={len(train_ds)}, val={len(val_ds)})."
        )

    num_workers = int(args.num_workers)
    train_loader = DataLoader(
        train_ds,
        batch_size=int(args.batch_size),
        shuffle=True,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=True,
        persistent_workers=(num_workers > 0),
        prefetch_factor=(2 if num_workers > 0 else None),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=max(int(args.batch_size), 12),
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=False,
        persistent_workers=(num_workers > 0),
        prefetch_factor=(2 if num_workers > 0 else None),
    )

    # Model
    model = build_model(args.arch, num_classes=NUM_CLASSES, pretrained=not args.no_pretrained)
    model.to(device)
    n_params = sum(p.numel() for p in model.parameters())

    # Class weights for imbalance / kd losses
    class_weights = None
    if args.loss in ("imbalance", "kd"):
        freq_path = Path(args.freq_cache) if args.freq_cache else None
        counts = load_or_compute_class_counts(train_ds, freq_cache_path=freq_path)
        class_weights = compute_enet_class_weights(
            counts,
            num_classes=NUM_CLASSES,
            ignore_index=(args.ignore_index if args.ignore_index >= 0 else None),
            enet_c=args.enet_c,
            max_ratio=args.max_weight_ratio,
        ).to(device)

    # Loss & optional frozen teacher
    teacher: Optional[nn.Module] = None
    if args.loss == "ce":
        criterion: nn.Module = StandardCELoss(ignore_index=args.ignore_index)
        aux_criterion: nn.Module = criterion
    elif args.loss == "imbalance":
        criterion = ImbalanceTraversabilityLoss(
            class_weights=class_weights,
            gamma=args.focal_gamma,
            focal_weight=args.focal_weight,
            dice_weight=args.dice_weight,
            ignore_index=args.ignore_index,
        )
        aux_criterion = criterion
    elif args.loss == "kd":
        if not args.teacher_ckpt:
            raise ValueError("--teacher-ckpt is required when --loss kd")
        teacher, teacher_ckpt = load_model_from_checkpoint(args.teacher_ckpt, map_location=device)
        teacher.to(device).eval()
        for p in teacher.parameters():
            p.requires_grad_(False)
        hard_loss = ImbalanceTraversabilityLoss(
            class_weights=class_weights,
            gamma=args.focal_gamma,
            focal_weight=args.focal_weight,
            dice_weight=args.dice_weight,
            ignore_index=args.ignore_index,
        )
        criterion = DistillationLoss(
            hard_loss=hard_loss,
            temperature=args.kd_temp,
            alpha=args.kd_alpha,
            ignore_index=args.ignore_index,
        )
        aux_criterion = hard_loss
        print(
            f"[KD] Loaded frozen teacher {teacher_ckpt['arch']} from {args.teacher_ckpt} "
            f"(epoch {teacher_ckpt.get('epoch')}, val terrain_mIoU={teacher_ckpt.get('val_metrics', {}).get('terrain_miou', 0):.4f})"
        )
    else:
        raise ValueError(f"Unsupported loss '{args.loss}'")

    # Optimizer & LR schedule
    backbone_lr = float(args.backbone_lr)
    head_lr = float(args.head_lr)
    optimizer = build_optimizer(model, backbone_lr=backbone_lr, head_lr=head_lr, weight_decay=args.weight_decay)

    grad_accum = max(1, int(args.grad_accum))
    steps_per_epoch = max(1, math.ceil(len(train_loader) / grad_accum))
    total_steps = steps_per_epoch * int(args.epochs)
    warmup_steps = int(round(steps_per_epoch * float(args.warmup_epochs)))
    scheduler = build_cosine_warmup_scheduler(
        optimizer, total_steps=total_steps, warmup_steps=warmup_steps, min_lr_ratio=0.01
    )

    use_amp = bool(args.amp and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    ema = ModelEMA(model, decay=args.ema_decay) if args.ema_decay > 0.0 else None

    print(
        f"=== Starting {args.exp_name} | arch={args.arch} ({n_params/1e6:.2f}M) | loss={args.loss} | "
        f"train={len(train_ds)} ({train_ds.source_counts}) | val={len(val_ds)} | "
        f"img={img_size} | bs={args.batch_size}x{grad_accum} | epochs={args.epochs} | "
        f"lr=({backbone_lr:.1e}/{head_lr:.1e}) | ema={args.ema_decay} ===",
        flush=True,
    )
    if class_weights is not None:
        cw_map = {CLASS_NAMES[i]: round(float(class_weights[i]), 3) for i in range(NUM_CLASSES)}
        print(f"Class weights: {cw_map}", flush=True)

    train_config = vars(args).copy()
    train_config["n_params"] = n_params
    train_config["train_samples"] = len(train_ds)
    train_config["val_samples"] = len(val_ds)

    out_ckpt = Path(args.output)
    history: List[Dict[str, Any]] = []
    best_score = -1.0
    best_epoch = -1
    best_metrics: Dict[str, Any] = {}
    t_start = time.time()

    for epoch in range(1, int(args.epochs) + 1):
        model.train()
        ep_t0 = time.time()
        running_loss = 0.0
        n_batches = 0
        optimizer.zero_grad(set_to_none=True)

        for step_idx, (images, masks) in enumerate(train_loader, start=1):
            images = images.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)

            teacher_logits = None
            if teacher is not None:
                with torch.no_grad(), torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.float16):
                    teacher_logits = teacher(images)

            with torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.float16):
                aux_logits = None
                if args.aux_weight > 0.0 and hasattr(model, "forward_with_aux"):
                    logits, aux_logits = model.forward_with_aux(images)
                else:
                    logits = model(images)

                if isinstance(criterion, DistillationLoss):
                    loss = criterion(logits, masks, teacher_logits=teacher_logits)
                else:
                    loss = criterion(logits, masks)

                if aux_logits is not None:
                    loss = loss + float(args.aux_weight) * aux_criterion(aux_logits, masks)

                loss_scaled = loss / float(grad_accum)

            scaler.scale(loss_scaled).backward()
            running_loss += float(loss.detach().item())
            n_batches += 1

            is_step = (step_idx % grad_accum == 0) or (step_idx == len(train_loader))
            if is_step:
                if args.grad_clip > 0.0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), float(args.grad_clip))
                scale_before = scaler.get_scale() if use_amp else 1.0
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                if not use_amp or scaler.get_scale() >= scale_before:
                    scheduler.step()
                if ema is not None:
                    ema.update(model)

            if epoch == 1 and step_idx == len(train_loader) // 2:
                elapsed = time.time() - ep_t0
                print(
                    f"  [Ep 01 midpoint {step_idx}/{len(train_loader)}] loss={running_loss/n_batches:.4f} elapsed={elapsed:.1f}s",
                    flush=True,
                )

        train_time = time.time() - ep_t0
        avg_loss = running_loss / max(1, n_batches)

        # Evaluate EMA weights (when enabled) or raw model to keep per-epoch validation fast
        val_t0 = time.time()
        if ema is not None and epoch >= 2:
            chosen_model = ema.ema
            chosen_val = evaluate_loader(ema.ema, val_loader, device, amp=use_amp)
            used_ema = True
        else:
            chosen_model = model
            chosen_val = evaluate_loader(model, val_loader, device, amp=use_amp)
            used_ema = False
        val_time = time.time() - val_t0

        cur_lr = optimizer.param_groups[-1]["lr"]
        hi_iou = chosen_val["per_class_iou"].get("high_resistance") or 0.0
        wa_iou = chosen_val["per_class_iou"].get("water_hazard") or 0.0
        ep_record = {
            "epoch": epoch,
            "train_loss": round(avg_loss, 5),
            "lr": cur_lr,
            "train_sec": round(train_time, 1),
            "val_sec": round(val_time, 1),
            "used_ema": used_ema,
            "val_overall_miou": round(chosen_val["overall_miou"], 5),
            "val_terrain_miou": round(chosen_val["terrain_miou"], 5),
            "val_hazard_miou": round(chosen_val["hazard_miou"], 5),
            "val_selection_score": round(chosen_val["selection_score"], 5),
            "val_high_resistance_iou": round(hi_iou, 5),
            "val_water_hazard_iou": round(wa_iou, 5),
            "val_cost_mae": round(chosen_val["traversability_cost_mae"], 4),
        }
        history.append(ep_record)

        is_best = chosen_val["selection_score"] > best_score
        if is_best:
            best_score = chosen_val["selection_score"]
            best_epoch = epoch
            best_metrics = chosen_val
            save_checkpoint(
                out_ckpt,
                arch=args.arch,
                model=chosen_model,
                img_size=img_size,
                epoch=epoch,
                val_metrics=chosen_val,
                train_config=train_config,
                history=history,
            )

        tag = " *BEST*" if is_best else ""
        ema_tag = " [EMA]" if used_ema else ""
        print(
            f"Ep {epoch:02d}/{args.epochs:02d} | loss={avg_loss:.4f} | "
            f"mIoU={chosen_val['overall_miou']*100:.2f}% terr={chosen_val['terrain_miou']*100:.2f}% "
            f"haz={chosen_val['hazard_miou']*100:.2f}% (mud={hi_iou*100:.2f}% wat={wa_iou*100:.2f}%) "
            f"costMAE={chosen_val['traversability_cost_mae']:.2f} | "
            f"t={train_time:.1f}s+{val_time:.1f}s{ema_tag}{tag}",
            flush=True,
        )

    total_min = (time.time() - t_start) / 60.0
    print(
        f"=== Finished {args.exp_name} in {total_min:.2f} min | best_ep={best_epoch} | "
        f"best_sel={best_score*100:.2f}% | saved={out_ckpt} ===",
        flush=True,
    )

    # Write per-experiment history JSON next to checkpoint
    hist_path = out_ckpt.with_suffix(".history.json")
    hist_payload = {
        "exp_name": args.exp_name,
        "arch": args.arch,
        "best_epoch": best_epoch,
        "best_selection_score": best_score,
        "total_minutes": round(total_min, 2),
        "train_config": train_config,
        "history": history,
        "best_val_metrics": best_metrics,
    }
    hist_path.write_text(json.dumps(hist_payload, indent=2), encoding="utf-8")
    try:
        os.chmod(hist_path, 0o666)
    except OSError:
        pass
    return hist_payload


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train off-road semantic segmentation models.")
    p.add_argument("--exp-name", type=str, required=True)
    p.add_argument("--arch", type=str, required=True, choices=SUPPORTED_ARCHITECTURES)
    p.add_argument("--loss", type=str, default="imbalance", choices=("ce", "imbalance", "kd"))
    p.add_argument("--teacher-ckpt", type=str, default=None)
    p.add_argument("--data-root", type=str, default="/root/ugv_ws/datasets")
    p.add_argument("--sources", nargs="+", default=["rugd", "rellis3d"])
    p.add_argument("--freq-cache", type=str, default="/root/ugv_ws/offroad_traversability_ml/reports/class_frequencies.json")
    p.add_argument("--output", type=str, required=True)
    p.add_argument("--img-height", type=int, default=384)
    p.add_argument("--img-width", type=int, default=512)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--backbone-lr", type=float, default=6e-5)
    p.add_argument("--head-lr", type=float, default=6e-4)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--warmup-epochs", type=float, default=0.5)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--ignore-index", type=int, default=-100)
    p.add_argument("--enet-c", type=float, default=1.08)
    p.add_argument("--max-weight-ratio", type=float, default=5.0)
    p.add_argument("--focal-gamma", type=float, default=2.0)
    p.add_argument("--focal-weight", type=float, default=1.0)
    p.add_argument("--dice-weight", type=float, default=0.5)
    p.add_argument("--kd-temp", type=float, default=3.0)
    p.add_argument("--kd-alpha", type=float, default=0.4)
    p.add_argument("--aux-weight", type=float, default=0.0)
    p.add_argument("--ema-decay", type=float, default=0.995)
    p.add_argument("--num-workers", type=int, default=6)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--amp", action="store_true", default=True)
    p.add_argument("--no-amp", dest="amp", action="store_false")
    p.add_argument("--no-pretrained", action="store_true", default=False)
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    train_experiment(args)


if __name__ == "__main__":
    main()
