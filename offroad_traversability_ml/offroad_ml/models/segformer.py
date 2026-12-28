"""SegFormer semantic segmentation wrapper (MiT-B0 and MiT-B2 backbones).

Contract:
- Input: float32 tensor ``(B, 3, H, W)`` normalized with ImageNet mean/std.
- Output: float32 raw logits ``(B, num_classes, H, W)`` bilinearly upsampled to ``(H, W)``.
- ONNX opset-17 & TensorRT 10.16 FP16 export safe (returns a pure tensor with static-friendly ops).
"""

from __future__ import annotations

from typing import Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import SegformerConfig, SegformerForSemanticSegmentation

MIT_PRETRAINED_IDS: Dict[str, str] = {
    "b0": "nvidia/mit-b0",
    "b2": "nvidia/mit-b2",
}

MIT_CONFIG_SPECS: Dict[str, Dict[str, object]] = {
    "b0": dict(
        num_channels=3,
        num_encoder_blocks=4,
        depths=[2, 2, 2, 2],
        sr_ratios=[8, 4, 2, 1],
        hidden_sizes=[32, 64, 160, 256],
        patch_sizes=[7, 3, 3, 3],
        strides=[4, 2, 2, 2],
        num_attention_heads=[1, 2, 5, 8],
        mlp_ratios=[4, 4, 4, 4],
        hidden_act="gelu",
        hidden_dropout_prob=0.0,
        attention_probs_dropout_prob=0.0,
        classifier_dropout_prob=0.1,
        drop_path_rate=0.1,
        decoder_hidden_size=256,
        reshape_last_stage=True,
    ),
    "b2": dict(
        num_channels=3,
        num_encoder_blocks=4,
        depths=[3, 4, 6, 3],
        sr_ratios=[8, 4, 2, 1],
        hidden_sizes=[64, 128, 320, 512],
        patch_sizes=[7, 3, 3, 3],
        strides=[4, 2, 2, 2],
        num_attention_heads=[1, 2, 5, 8],
        mlp_ratios=[4, 4, 4, 4],
        hidden_act="gelu",
        hidden_dropout_prob=0.0,
        attention_probs_dropout_prob=0.0,
        classifier_dropout_prob=0.1,
        drop_path_rate=0.1,
        decoder_hidden_size=256,
        reshape_last_stage=True,
    ),
}


class SegFormerModel(nn.Module):
    """SegFormer (MiT-B0 or MiT-B2) returning full-resolution ``(B, C, H, W)`` logits."""

    def __init__(
        self,
        variant: str = "b0",
        num_classes: int = 7,
        pretrained: bool = True,
    ) -> None:
        super().__init__()
        variant = variant.lower()
        if variant not in MIT_CONFIG_SPECS:
            raise ValueError(
                f"Unsupported SegFormer variant '{variant}'. Expected one of {sorted(MIT_CONFIG_SPECS)}."
            )
        self.variant = variant
        self.num_classes = int(num_classes)
        self.pretrained_id = MIT_PRETRAINED_IDS[variant]

        if pretrained:
            # Build config with target num_labels while loading pretrained ImageNet MiT backbone weights.
            self.net = SegformerForSemanticSegmentation.from_pretrained(
                self.pretrained_id,
                num_labels=self.num_classes,
                ignore_mismatched_sizes=True,
            )
            # Match canonical decoder_hidden_size (256 for B0, 768 for B2) if HF hub defaults differ.
            expected_dec = int(MIT_CONFIG_SPECS[variant]["decoder_hidden_size"])
            if self.net.config.decoder_hidden_size != expected_dec:
                cfg = self.net.config
                cfg.decoder_hidden_size = expected_dec
                rebuilt = SegformerForSemanticSegmentation(cfg)
                rebuilt.segformer.load_state_dict(self.net.segformer.state_dict(), strict=True)
                self.net = rebuilt
        else:
            cfg = SegformerConfig(num_labels=self.num_classes, **MIT_CONFIG_SPECS[variant])
            self.net = SegformerForSemanticSegmentation(cfg)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.net(pixel_values=x, return_dict=False)[0]
        return F.interpolate(
            out,
            size=(x.shape[-2], x.shape[-1]),
            mode="bilinear",
            align_corners=False,
        )

    def get_param_groups(
        self,
        backbone_lr: float,
        head_lr: float,
        weight_decay: float = 1e-2,
    ) -> List[Dict[str, object]]:
        """Differential learning-rate parameter groups (no weight decay on norms/biases)."""
        backbone_decay, backbone_no_decay = [], []
        head_decay, head_no_decay = [], []

        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            no_decay = (
                param.ndim == 1
                or name.endswith(".bias")
                or "layer_norm" in name
                or "batch_norm" in name
            )
            is_head = "decode_head" in name
            if is_head:
                (head_no_decay if no_decay else head_decay).append(param)
            else:
                (backbone_no_decay if no_decay else backbone_decay).append(param)

        groups: List[Dict[str, object]] = []
        if backbone_decay:
            groups.append({"params": backbone_decay, "lr": backbone_lr, "weight_decay": weight_decay})
        if backbone_no_decay:
            groups.append({"params": backbone_no_decay, "lr": backbone_lr, "weight_decay": 0.0})
        if head_decay:
            groups.append({"params": head_decay, "lr": head_lr, "weight_decay": weight_decay})
        if head_no_decay:
            groups.append({"params": head_no_decay, "lr": head_lr, "weight_decay": 0.0})
        return groups
