"""Loss functions for imbalanced off-road semantic traversability segmentation.

Implements:
- ``compute_enet_class_weights``: Bounded inverse-log class weighting from pixel counts.
- ``StandardCELoss``: Plain unweighted cross-entropy baseline.
- ``MultiClassFocalLoss``: Class-weighted multi-class focal loss (FP16-safe via float32 math).
- ``MultiClassSoftDiceLoss``: Multi-class soft Dice loss over batch-present classes.
- ``ImbalanceTraversabilityLoss``: Focal + Soft Dice targeting rare mud/puddle & water hazards.
- ``DistillationLoss``: Hard ``ImbalanceTraversabilityLoss`` + temperature-scaled KL divergence.
"""

from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from offroad_ml.taxonomy import NUM_CLASSES


def compute_enet_class_weights(
    pixel_counts: Union[Sequence[float], np.ndarray, torch.Tensor],
    *,
    num_classes: int = NUM_CLASSES,
    ignore_index: Optional[int] = None,
    enet_c: float = 1.08,
    max_ratio: Optional[float] = 5.0,
) -> torch.Tensor:
    """Compute bounded inverse-log ENet class weights ``w_c = 1 / ln(c + p_c)``.

    Classes with zero pixels (or ``ignore_index``) receive weight ``0.0`` and are
    excluded from mean normalization. Active class weights are normalized to have
    mean ``1.0`` and optionally capped so ``max(w) / min(w) <= max_ratio``.
    """
    counts = np.asarray(pixel_counts, dtype=np.float64)
    if counts.shape != (num_classes,):
        raise ValueError(f"Expected pixel_counts of shape ({num_classes},), got {counts.shape}")

    valid = counts > 0
    if ignore_index is not None and 0 <= ignore_index < num_classes:
        valid[ignore_index] = False

    weights = np.zeros(num_classes, dtype=np.float64)
    if not np.any(valid):
        return torch.ones(num_classes, dtype=torch.float32)

    freqs = np.zeros(num_classes, dtype=np.float64)
    freqs[valid] = counts[valid] / float(counts[valid].sum())
    weights[valid] = 1.0 / np.log(float(enet_c) + freqs[valid])

    if max_ratio is not None and max_ratio > 1.0:
        min_w = float(weights[valid].min())
        weights[valid] = np.minimum(weights[valid], min_w * float(max_ratio))

    weights[valid] /= float(weights[valid].mean())
    return torch.tensor(weights, dtype=torch.float32)


class StandardCELoss(nn.Module):
    """Plain unweighted Cross-Entropy loss baseline.

    Defaults to ``ignore_index=-100`` so all 7 unified classes (including ``sky_void``)
    are supervised cleanly; callers may optionally set ``ignore_index=0`` to evaluate
    terrain-only supervision.
    """

    def __init__(
        self,
        ignore_index: int = -100,
        label_smoothing: float = 0.0,
    ) -> None:
        super().__init__()
        self.ignore_index = int(ignore_index)
        self.label_smoothing = float(label_smoothing)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return F.cross_entropy(
            logits.float(),
            target.long(),
            ignore_index=self.ignore_index,
            label_smoothing=self.label_smoothing,
        )


class MultiClassFocalLoss(nn.Module):
    """Numerically stable multi-class Focal Loss with optional class weights."""

    def __init__(
        self,
        gamma: float = 2.0,
        class_weights: Optional[Union[Sequence[float], np.ndarray, torch.Tensor]] = None,
        ignore_index: int = -100,
    ) -> None:
        super().__init__()
        self.gamma = float(gamma)
        self.ignore_index = int(ignore_index)
        if class_weights is not None:
            w = torch.as_tensor(class_weights, dtype=torch.float32)
            self.register_buffer("class_weights", w)
        else:
            self.class_weights: Optional[torch.Tensor] = None

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        logits_f = logits.float()
        target_l = target.long()
        num_classes = logits_f.shape[1]

        valid_mask = (target_l >= 0) & (target_l < num_classes)
        if 0 <= self.ignore_index < num_classes:
            valid_mask = valid_mask & (target_l != self.ignore_index)

        if not torch.any(valid_mask):
            return logits_f.sum() * 0.0

        safe_target = torch.where(valid_mask, target_l, torch.zeros_like(target_l))
        log_probs = F.log_softmax(logits_f, dim=1)
        log_pt = log_probs.gather(1, safe_target.unsqueeze(1)).squeeze(1)
        pt = log_pt.exp().clamp(min=1e-6, max=1.0)
        focal_mod = (1.0 - pt).pow(self.gamma)
        loss = -focal_mod * log_pt

        if self.class_weights is not None:
            cw = self.class_weights.to(device=logits_f.device, dtype=torch.float32)
            alpha_t = cw[safe_target]
            alpha_t = torch.where(valid_mask, alpha_t, torch.zeros_like(alpha_t))
            denom = alpha_t.sum().clamp(min=1e-6)
            return (loss * alpha_t).sum() / denom

        valid_f = valid_mask.float()
        return (loss * valid_f).sum() / valid_f.sum().clamp(min=1.0)


class MultiClassSoftDiceLoss(nn.Module):
    """Multi-class Soft Dice Loss averaged over classes present in each batch.

    Gives rare hazard classes (``high_resistance`` mud/puddle and ``water_hazard``)
    equal structural region-overlap gradient weight whenever present in a mini-batch,
    while skipping absent classes (e.g., ``compliant_vegetation`` in real-only training)
    so missing classes never distort gradients.
    """

    def __init__(
        self,
        smooth: float = 1.0,
        ignore_index: int = -100,
        present_only: bool = True,
    ) -> None:
        super().__init__()
        self.smooth = float(smooth)
        self.ignore_index = int(ignore_index)
        self.present_only = bool(present_only)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        logits_f = logits.float()
        target_l = target.long()
        num_classes = logits_f.shape[1]

        valid_mask = (target_l >= 0) & (target_l < num_classes)
        if 0 <= self.ignore_index < num_classes:
            valid_mask = valid_mask & (target_l != self.ignore_index)

        if not torch.any(valid_mask):
            return logits_f.sum() * 0.0

        probs = F.softmax(logits_f, dim=1)
        safe_target = torch.where(valid_mask, target_l, torch.zeros_like(target_l))
        one_hot = F.one_hot(safe_target, num_classes=num_classes).permute(0, 3, 1, 2).float()

        valid_f = valid_mask.unsqueeze(1).float()
        probs = probs * valid_f
        one_hot = one_hot * valid_f

        reduce_dims = (0, 2, 3)
        intersection = (probs * one_hot).sum(dim=reduce_dims)
        cardinality = probs.sum(dim=reduce_dims) + one_hot.sum(dim=reduce_dims)
        dice_per_class = (2.0 * intersection + self.smooth) / (cardinality + self.smooth)
        loss_per_class = 1.0 - dice_per_class

        active_classes = torch.ones(num_classes, dtype=torch.bool, device=logits_f.device)
        if 0 <= self.ignore_index < num_classes:
            active_classes[self.ignore_index] = False
        if self.present_only:
            active_classes = active_classes & (one_hot.sum(dim=reduce_dims) > 0)

        if not torch.any(active_classes):
            return logits_f.sum() * 0.0

        return loss_per_class[active_classes].mean()


class ImbalanceTraversabilityLoss(nn.Module):
    """Combined Focal (gamma=2.0, ENet-weighted) + Soft Dice loss for off-road hazards."""

    def __init__(
        self,
        class_weights: Optional[Union[Sequence[float], np.ndarray, torch.Tensor]] = None,
        gamma: float = 2.0,
        focal_weight: float = 1.0,
        dice_weight: float = 0.5,
        dice_smooth: float = 1.0,
        ignore_index: int = -100,
    ) -> None:
        super().__init__()
        self.focal_weight = float(focal_weight)
        self.dice_weight = float(dice_weight)
        self.ignore_index = int(ignore_index)
        self.focal = MultiClassFocalLoss(
            gamma=gamma,
            class_weights=class_weights,
            ignore_index=ignore_index,
        )
        self.dice = MultiClassSoftDiceLoss(
            smooth=dice_smooth,
            ignore_index=ignore_index,
            present_only=True,
        )

    def forward(
        self,
        logits: torch.Tensor,
        target: torch.Tensor,
        *,
        return_components: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Dict[str, float]]]:
        l_focal = self.focal(logits, target)
        l_dice = self.dice(logits, target)
        total = self.focal_weight * l_focal + self.dice_weight * l_dice
        if return_components:
            return total, {
                "focal": float(l_focal.detach().item()),
                "dice": float(l_dice.detach().item()),
                "total": float(total.detach().item()),
            }
        return total


class DistillationLoss(nn.Module):
    """Hard ``ImbalanceTraversabilityLoss`` + temperature-scaled KL divergence from teacher."""

    def __init__(
        self,
        hard_loss: Optional[nn.Module] = None,
        *,
        class_weights: Optional[Union[Sequence[float], np.ndarray, torch.Tensor]] = None,
        temperature: float = 3.0,
        alpha: float = 0.4,
        ignore_index: int = -100,
        focal_gamma: float = 2.0,
        focal_weight: float = 1.0,
        dice_weight: float = 0.5,
    ) -> None:
        super().__init__()
        if not (0.0 <= alpha <= 1.0):
            raise ValueError(f"alpha must be in [0, 1], got {alpha}")
        if temperature <= 0.0:
            raise ValueError(f"temperature must be > 0, got {temperature}")

        self.hard_loss = (
            hard_loss
            if hard_loss is not None
            else ImbalanceTraversabilityLoss(
                class_weights=class_weights,
                gamma=focal_gamma,
                focal_weight=focal_weight,
                dice_weight=dice_weight,
                ignore_index=ignore_index,
            )
        )
        self.temperature = float(temperature)
        self.alpha = float(alpha)
        self.ignore_index = int(ignore_index)

        # Inherit ENet class weights for class-balanced pixel-wise KL distillation so rare
        # hazard pixels (mud/puddle & water) are not drowned out by dominant background pixels.
        resolved_cw = class_weights
        if resolved_cw is None and hasattr(self.hard_loss, "focal"):
            resolved_cw = getattr(self.hard_loss.focal, "class_weights", None)
        if resolved_cw is not None:
            self.register_buffer("kd_class_weights", torch.as_tensor(resolved_cw, dtype=torch.float32))
        else:
            self.kd_class_weights: Optional[torch.Tensor] = None

    def forward(
        self,
        student_logits: torch.Tensor,
        target: torch.Tensor,
        teacher_logits: Optional[torch.Tensor] = None,
        *,
        return_components: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Dict[str, float]]]:
        hard = self.hard_loss(student_logits, target)

        if teacher_logits is None or self.alpha == 0.0:
            if return_components:
                v = float(hard.detach().item())
                return hard, {"hard": v, "kd": 0.0, "total": v}
            return hard

        s_logits = student_logits.float()
        t_logits = teacher_logits.detach().float()
        if t_logits.shape[-2:] != s_logits.shape[-2:]:
            t_logits = F.interpolate(
                t_logits, size=s_logits.shape[-2:], mode="bilinear", align_corners=False
            )

        t = self.temperature
        s_log_p = F.log_softmax(s_logits / t, dim=1)
        t_p = F.softmax(t_logits / t, dim=1)
        kl_map = F.kl_div(s_log_p, t_p, reduction="none").sum(dim=1)  # (B, H, W)

        num_classes = s_logits.shape[1]
        target_l = target.long()
        valid_mask = (target_l >= 0) & (target_l < num_classes)
        if 0 <= self.ignore_index < num_classes:
            valid_mask = valid_mask & (target_l != self.ignore_index)

        if torch.any(valid_mask):
            if self.kd_class_weights is not None:
                cw = self.kd_class_weights.to(device=s_logits.device, dtype=torch.float32)
                safe_t = torch.where(valid_mask, target_l, torch.zeros_like(target_l))
                w_pix = torch.where(valid_mask, cw[safe_t], torch.zeros_like(kl_map))
                kd = (kl_map * w_pix).sum() / w_pix.sum().clamp(min=1e-6) * (t * t)
            else:
                kd = kl_map[valid_mask].mean() * (t * t)
        else:
            kd = s_logits.sum() * 0.0

        total = (1.0 - self.alpha) * hard + self.alpha * kd
        if return_components:
            return total, {
                "hard": float(hard.detach().item()),
                "kd": float(kd.detach().item()),
                "total": float(total.detach().item()),
            }
        return total
