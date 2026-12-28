"""Fast vectorized semantic segmentation and traversability cost metrics.

Computes:
- Exact 7x7 confusion matrix (GPU/CPU vectorized via ``torch.bincount``)
- Per-class IoU, precision, recall for all 7 unified classes
- Overall mIoU (present classes in ``0..6``)
- Terrain mIoU (present terrain classes in ``1..6``)
- Hazard mIoU (``high_resistance`` mud/puddle + ``water_hazard``)
- Pixel accuracy (overall & terrain-only)
- Continuous traversability cost MAE (expected cost in ``[0, 100]`` from softmax
  probabilities conditioned on terrain classes ``1..6`` vs ground-truth terrain cost)
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from offroad_ml.taxonomy import (
    CLASS_NAMES,
    NUM_CLASSES,
    TRAVERSABILITY_COSTS,
    TraversabilityClass,
)

HAZARD_CLASS_IDS = (
    int(TraversabilityClass.HIGH_RESISTANCE),
    int(TraversabilityClass.WATER_HAZARD),
)
TERRAIN_CLASS_IDS = tuple(range(1, NUM_CLASSES))


def logits_to_expected_traversability_cost(
    logits: torch.Tensor,
    *,
    mask_sky_as_nan: bool = False,
) -> torch.Tensor:
    """Map raw 7-class logits ``(B, 7, H, W)`` to continuous expected cost in ``[0, 100]``.

    Because class 0 (``sky_void``) carries sentinel cost ``-1`` (ignore in costmap),
    the continuous expected cost is computed from the conditional terrain probability
    distribution over classes ``1..6``:

        E[cost | terrain] = sum_{c=1..6} P(c | terrain) * cost[c]
    """
    if logits.ndim != 4 or logits.shape[1] != NUM_CLASSES:
        raise ValueError(f"Expected logits (B, {NUM_CLASSES}, H, W), got {tuple(logits.shape)}")

    probs = F.softmax(logits.float(), dim=1)
    terrain_probs = probs[:, 1:, :, :]
    terrain_sum = terrain_probs.sum(dim=1, keepdim=True).clamp(min=1e-6)
    cond_terrain_probs = terrain_probs / terrain_sum

    terrain_costs = torch.tensor(
        TRAVERSABILITY_COSTS[1:], dtype=torch.float32, device=logits.device
    ).view(1, NUM_CLASSES - 1, 1, 1)
    expected_cost = (cond_terrain_probs * terrain_costs).sum(dim=1)

    if mask_sky_as_nan:
        is_sky = logits.argmax(dim=1) == int(TraversabilityClass.SKY_VOID)
        expected_cost = torch.where(is_sky, torch.full_like(expected_cost, float("nan")), expected_cost)
    return expected_cost


class SegmentationMetrics:
    """Streaming confusion-matrix and continuous traversability cost evaluator."""

    def __init__(
        self,
        num_classes: int = NUM_CLASSES,
        class_names: Sequence[str] = CLASS_NAMES,
    ) -> None:
        self.num_classes = int(num_classes)
        self.class_names = tuple(class_names)
        if len(self.class_names) != self.num_classes:
            raise ValueError("len(class_names) must match num_classes")
        self.reset()

    def reset(self) -> None:
        self.confusion_matrix = np.zeros((self.num_classes, self.num_classes), dtype=np.int64)
        self.cost_abs_err_sum: float = 0.0
        self.cost_pixel_count: int = 0

    @torch.no_grad()
    def update(self, preds_or_logits: torch.Tensor, targets: torch.Tensor) -> None:
        """Accumulate a batch of predictions (``(B, C, H, W)`` logits or ``(B, H, W)`` IDs) and targets."""
        targets_l = targets.long()
        if preds_or_logits.ndim == 4:
            logits = preds_or_logits
            preds_l = logits.argmax(dim=1).long()
            expected_cost = logits_to_expected_traversability_cost(logits)
        elif preds_or_logits.ndim == 3:
            preds_l = preds_or_logits.long()
            costs_t = torch.tensor(
                np.maximum(TRAVERSABILITY_COSTS, 0), dtype=torch.float32, device=preds_l.device
            )
            expected_cost = costs_t[preds_l.clamp(0, self.num_classes - 1)]
        else:
            raise ValueError(
                f"Expected preds_or_logits of shape (B, C, H, W) or (B, H, W), got {tuple(preds_or_logits.shape)}"
            )

        valid = (targets_l >= 0) & (targets_l < self.num_classes)
        if torch.any(valid):
            flat_idx = targets_l[valid] * self.num_classes + preds_l[valid].clamp(
                0, self.num_classes - 1
            )
            cm_batch = torch.bincount(
                flat_idx, minlength=self.num_classes * self.num_classes
            ).reshape(self.num_classes, self.num_classes)
            self.confusion_matrix += cm_batch.cpu().numpy()

        # Continuous traversability cost MAE over all ground/terrain GT pixels (classes 1..6)
        terrain_valid = (targets_l >= 1) & (targets_l < self.num_classes)
        n_terrain = int(terrain_valid.sum().item())
        if n_terrain > 0:
            gt_costs_lut = torch.tensor(
                TRAVERSABILITY_COSTS, dtype=torch.float32, device=targets_l.device
            )
            gt_cost = gt_costs_lut[targets_l[terrain_valid]]
            pred_cost = expected_cost[terrain_valid]
            self.cost_abs_err_sum += float((pred_cost - gt_cost).abs().sum().item())
            self.cost_pixel_count += n_terrain

    def compute(self) -> Dict[str, Any]:
        cm = self.confusion_matrix.astype(np.float64)
        tp = np.diag(cm)
        gt_support = cm.sum(axis=1)
        pred_support = cm.sum(axis=0)
        union = gt_support + pred_support - tp

        per_class_iou: Dict[str, Optional[float]] = {}
        per_class_precision: Dict[str, Optional[float]] = {}
        per_class_recall: Dict[str, Optional[float]] = {}
        per_class_gt_pixels: Dict[str, int] = {}

        for cid, name in enumerate(self.class_names):
            per_class_gt_pixels[name] = int(self.confusion_matrix[cid].sum())
            if gt_support[cid] > 0:
                per_class_iou[name] = float(tp[cid] / union[cid]) if union[cid] > 0 else 0.0
                per_class_recall[name] = float(tp[cid] / gt_support[cid])
            else:
                per_class_iou[name] = None
                per_class_recall[name] = None

            if pred_support[cid] > 0:
                per_class_precision[name] = float(tp[cid] / pred_support[cid])
            else:
                per_class_precision[name] = None

        present_all = [cid for cid in range(self.num_classes) if gt_support[cid] > 0]
        present_terrain = [cid for cid in TERRAIN_CLASS_IDS if gt_support[cid] > 0]
        present_hazard = [cid for cid in HAZARD_CLASS_IDS if gt_support[cid] > 0]

        overall_miou = (
            float(np.mean([per_class_iou[self.class_names[c]] for c in present_all]))
            if present_all
            else 0.0
        )
        terrain_miou = (
            float(np.mean([per_class_iou[self.class_names[c]] for c in present_terrain]))
            if present_terrain
            else 0.0
        )
        hazard_miou = (
            float(np.mean([per_class_iou[self.class_names[c]] for c in present_hazard]))
            if present_hazard
            else 0.0
        )

        total_pixels = float(cm.sum())
        pixel_accuracy = float(tp.sum() / total_pixels) if total_pixels > 0 else 0.0

        terrain_gt_total = float(gt_support[1:].sum())
        terrain_pixel_accuracy = (
            float(tp[1:].sum() / terrain_gt_total) if terrain_gt_total > 0 else 0.0
        )

        cost_mae = (
            float(self.cost_abs_err_sum / self.cost_pixel_count)
            if self.cost_pixel_count > 0
            else 0.0
        )

        return {
            "overall_miou": overall_miou,
            "terrain_miou": terrain_miou,
            "hazard_miou": hazard_miou,
            "selection_score": 0.5 * terrain_miou + 0.5 * hazard_miou,
            "pixel_accuracy": pixel_accuracy,
            "terrain_pixel_accuracy": terrain_pixel_accuracy,
            "traversability_cost_mae": cost_mae,
            "per_class_iou": per_class_iou,
            "per_class_precision": per_class_precision,
            "per_class_recall": per_class_recall,
            "per_class_gt_pixels": per_class_gt_pixels,
            "present_classes": [self.class_names[c] for c in present_all],
            "confusion_matrix": self.confusion_matrix.tolist(),
        }
