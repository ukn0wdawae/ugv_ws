"""Shared model factory for off-road semantic segmentation models.

Shared Contract:
- ``build_model(arch: str, num_classes: int = 7, pretrained: bool = True) -> nn.Module``
- Supported ``arch`` values: ``'segformer_b0'``, ``'segformer_b2'``, ``'ddrnet23_slim'``.
- Input: float32 tensor ``(B, 3, H, W)`` normalized with ImageNet mean/std.
- Output: float32 raw logits ``(B, num_classes, H, W)`` matching exact input ``(H, W)``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Tuple, Union

import torch
import torch.nn as nn

from offroad_ml.models.ddrnet import DDRNet23Slim
from offroad_ml.models.segformer import SegFormerModel

SUPPORTED_ARCHITECTURES: Tuple[str, ...] = (
    "segformer_b0",
    "segformer_b2",
    "ddrnet23_slim",
)


def build_model(
    arch: str,
    num_classes: int = 7,
    pretrained: bool = True,
) -> nn.Module:
    """Instantiate a semantic segmentation model by canonical architecture name."""
    arch_key = arch.strip().lower()
    if arch_key == "segformer_b0":
        return SegFormerModel(variant="b0", num_classes=num_classes, pretrained=pretrained)
    if arch_key == "segformer_b2":
        return SegFormerModel(variant="b2", num_classes=num_classes, pretrained=pretrained)
    if arch_key == "ddrnet23_slim":
        return DDRNet23Slim(num_classes=num_classes, pretrained=pretrained)
    raise ValueError(
        f"Unsupported architecture '{arch}'. Supported values: {SUPPORTED_ARCHITECTURES}"
    )


def load_model_from_checkpoint(
    checkpoint_path: Union[str, Path],
    map_location: Union[str, torch.device] = "cpu",
) -> Tuple[nn.Module, Dict[str, Any]]:
    """Load a saved Checkpoint 2 ``.pth`` file and return ``(model, checkpoint_dict)``."""
    ckpt = torch.load(Path(checkpoint_path), map_location=map_location, weights_only=False)
    arch = str(ckpt["arch"])
    num_classes = int(ckpt.get("num_classes", 7))
    model = build_model(arch=arch, num_classes=num_classes, pretrained=False)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    return model, ckpt


__all__ = [
    "DDRNet23Slim",
    "SUPPORTED_ARCHITECTURES",
    "SegFormerModel",
    "build_model",
    "load_model_from_checkpoint",
]
