"""DDRNet-23-Slim dual-resolution real-time semantic segmentation network.

Implements the dual-resolution bilateral fusion architecture with Deep Aggregation
Pyramid Pooling Module (DAPPM) following Hong et al. (2021), ~5.7M parameters.

Design notes for ONNX opset-17 & TensorRT 10.16 FP16 safety:
- Global average pooling in DAPPM uses ``x.mean(dim=(-2, -1), keepdim=True)``
  instead of ``AdaptiveAvgPool2d(1)`` so ONNX/TRT emits a clean ``ReduceMean`` op.
- ``forward(x)`` ALWAYS returns a single float32 logits tensor ``(B, num_classes, H, W)``
  matching the exact input spatial size ``(H, W)``.
- ``forward_with_aux(x)`` optionally returns ``(main_logits, aux_logits)`` during training
  for deep supervision of the high-resolution spatial branch.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

BN_MOMENTUM = 0.1


class BasicBlock(nn.Module):
    expansion: int = 1

    def __init__(
        self,
        inplanes: int,
        planes: int,
        stride: int = 1,
        downsample: Optional[nn.Module] = None,
        no_relu: bool = False,
    ) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes, momentum=BN_MOMENTUM)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes, momentum=BN_MOMENTUM)
        self.downsample = downsample
        self.no_relu = no_relu

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.downsample is not None:
            residual = self.downsample(x)
        out = out + residual
        return out if self.no_relu else self.relu(out)


class Bottleneck(nn.Module):
    expansion: int = 2

    def __init__(
        self,
        inplanes: int,
        planes: int,
        stride: int = 1,
        downsample: Optional[nn.Module] = None,
        no_relu: bool = True,
    ) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes, momentum=BN_MOMENTUM)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes, momentum=BN_MOMENTUM)
        self.conv3 = nn.Conv2d(planes, planes * self.expansion, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(planes * self.expansion, momentum=BN_MOMENTUM)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.no_relu = no_relu

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        if self.downsample is not None:
            residual = self.downsample(x)
        out = out + residual
        return out if self.no_relu else self.relu(out)


class DAPPM(nn.Module):
    """Deep Aggregation Pyramid Pooling Module (5-scale multi-context fusion)."""

    def __init__(self, inplanes: int, branch_planes: int, outplanes: int) -> None:
        super().__init__()
        self.scale1 = nn.Sequential(
            nn.AvgPool2d(kernel_size=5, stride=2, padding=2),
            nn.BatchNorm2d(inplanes, momentum=BN_MOMENTUM),
            nn.ReLU(inplace=True),
            nn.Conv2d(inplanes, branch_planes, kernel_size=1, bias=False),
        )
        self.scale2 = nn.Sequential(
            nn.AvgPool2d(kernel_size=9, stride=4, padding=4),
            nn.BatchNorm2d(inplanes, momentum=BN_MOMENTUM),
            nn.ReLU(inplace=True),
            nn.Conv2d(inplanes, branch_planes, kernel_size=1, bias=False),
        )
        self.scale3 = nn.Sequential(
            nn.AvgPool2d(kernel_size=17, stride=8, padding=8),
            nn.BatchNorm2d(inplanes, momentum=BN_MOMENTUM),
            nn.ReLU(inplace=True),
            nn.Conv2d(inplanes, branch_planes, kernel_size=1, bias=False),
        )
        # Global pooling branch uses explicit mean(dim=(-2, -1), keepdim=True) for TRT safety.
        self.scale4_proj = nn.Sequential(
            nn.BatchNorm2d(inplanes, momentum=BN_MOMENTUM),
            nn.ReLU(inplace=True),
            nn.Conv2d(inplanes, branch_planes, kernel_size=1, bias=False),
        )
        self.scale0 = nn.Sequential(
            nn.BatchNorm2d(inplanes, momentum=BN_MOMENTUM),
            nn.ReLU(inplace=True),
            nn.Conv2d(inplanes, branch_planes, kernel_size=1, bias=False),
        )
        self.process1 = nn.Sequential(
            nn.BatchNorm2d(branch_planes, momentum=BN_MOMENTUM),
            nn.ReLU(inplace=True),
            nn.Conv2d(branch_planes, branch_planes, kernel_size=3, padding=1, bias=False),
        )
        self.process2 = nn.Sequential(
            nn.BatchNorm2d(branch_planes, momentum=BN_MOMENTUM),
            nn.ReLU(inplace=True),
            nn.Conv2d(branch_planes, branch_planes, kernel_size=3, padding=1, bias=False),
        )
        self.process3 = nn.Sequential(
            nn.BatchNorm2d(branch_planes, momentum=BN_MOMENTUM),
            nn.ReLU(inplace=True),
            nn.Conv2d(branch_planes, branch_planes, kernel_size=3, padding=1, bias=False),
        )
        self.process4 = nn.Sequential(
            nn.BatchNorm2d(branch_planes, momentum=BN_MOMENTUM),
            nn.ReLU(inplace=True),
            nn.Conv2d(branch_planes, branch_planes, kernel_size=3, padding=1, bias=False),
        )
        self.compression = nn.Sequential(
            nn.BatchNorm2d(branch_planes * 5, momentum=BN_MOMENTUM),
            nn.ReLU(inplace=True),
            nn.Conv2d(branch_planes * 5, outplanes, kernel_size=1, bias=False),
        )
        self.shortcut = nn.Sequential(
            nn.BatchNorm2d(inplanes, momentum=BN_MOMENTUM),
            nn.ReLU(inplace=True),
            nn.Conv2d(inplanes, outplanes, kernel_size=1, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        height, width = x.shape[-2], x.shape[-1]
        x0 = self.scale0(x)
        x1 = self.process1(
            F.interpolate(self.scale1(x), size=(height, width), mode="bilinear", align_corners=False) + x0
        )
        x2 = self.process2(
            F.interpolate(self.scale2(x), size=(height, width), mode="bilinear", align_corners=False) + x1
        )
        x3 = self.process3(
            F.interpolate(self.scale3(x), size=(height, width), mode="bilinear", align_corners=False) + x2
        )
        g = self.scale4_proj(x.mean(dim=(-2, -1), keepdim=True))
        x4 = self.process4(
            F.interpolate(g, size=(height, width), mode="bilinear", align_corners=False) + x3
        )
        out = self.compression(torch.cat([x0, x1, x2, x3, x4], dim=1)) + self.shortcut(x)
        return out


class SegmentHead(nn.Module):
    def __init__(self, inplanes: int, interplanes: int, outplanes: int) -> None:
        super().__init__()
        self.bn1 = nn.BatchNorm2d(inplanes, momentum=BN_MOMENTUM)
        self.conv1 = nn.Conv2d(inplanes, interplanes, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(interplanes, momentum=BN_MOMENTUM)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(interplanes, outplanes, kernel_size=1, padding=0, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(self.relu(self.bn1(x)))
        x = self.conv2(self.relu(self.bn2(x)))
        return x


class DDRNet23Slim(nn.Module):
    """DDRNet-23-Slim (~5.7M params) returning full-resolution ``(B, num_classes, H, W)`` logits."""

    def __init__(
        self,
        num_classes: int = 7,
        planes: int = 32,
        spp_planes: int = 128,
        head_planes: int = 64,
        pretrained: bool = False,
    ) -> None:
        super().__init__()
        self.num_classes = int(num_classes)
        self.pretrained = bool(pretrained)
        highres_planes = planes * 2  # 64

        self.conv1 = nn.Sequential(
            nn.Conv2d(3, planes, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(planes, momentum=BN_MOMENTUM),
            nn.ReLU(inplace=True),
            nn.Conv2d(planes, planes, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(planes, momentum=BN_MOMENTUM),
            nn.ReLU(inplace=True),
        )
        self.relu = nn.ReLU(inplace=True)

        self.layer1 = self._make_layer(BasicBlock, planes, planes, blocks=2, stride=1)
        self.layer2 = self._make_layer(BasicBlock, planes, planes * 2, blocks=2, stride=2)
        self.layer3 = self._make_layer(BasicBlock, planes * 2, planes * 4, blocks=2, stride=2)
        self.layer4 = self._make_layer(BasicBlock, planes * 4, planes * 8, blocks=2, stride=2)

        self.compression3 = nn.Sequential(
            nn.Conv2d(planes * 4, highres_planes, kernel_size=1, bias=False),
            nn.BatchNorm2d(highres_planes, momentum=BN_MOMENTUM),
        )
        self.compression4 = nn.Sequential(
            nn.Conv2d(planes * 8, highres_planes, kernel_size=1, bias=False),
            nn.BatchNorm2d(highres_planes, momentum=BN_MOMENTUM),
        )

        self.down3 = nn.Sequential(
            nn.Conv2d(highres_planes, planes * 4, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(planes * 4, momentum=BN_MOMENTUM),
        )
        self.down4 = nn.Sequential(
            nn.Conv2d(highres_planes, planes * 4, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(planes * 4, momentum=BN_MOMENTUM),
            nn.ReLU(inplace=True),
            nn.Conv2d(planes * 4, planes * 8, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(planes * 8, momentum=BN_MOMENTUM),
        )

        self.layer3_ = self._make_layer(BasicBlock, planes * 2, highres_planes, blocks=2, stride=1)
        self.layer4_ = self._make_layer(BasicBlock, highres_planes, highres_planes, blocks=2, stride=1)
        self.layer5_ = self._make_layer(Bottleneck, highres_planes, highres_planes, blocks=1, stride=1)
        self.layer5 = self._make_layer(Bottleneck, planes * 8, planes * 8, blocks=1, stride=2)

        self.spp = DAPPM(planes * 16, spp_planes, planes * 4)
        self.final_layer = SegmentHead(planes * 4, head_planes, self.num_classes)
        self.aux_head = SegmentHead(highres_planes, head_planes, self.num_classes)

        self._init_weights()

    def _make_layer(
        self,
        block: type[nn.Module],
        inplanes: int,
        planes: int,
        blocks: int,
        stride: int = 1,
    ) -> nn.Sequential:
        downsample = None
        if stride != 1 or inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(
                    inplanes,
                    planes * block.expansion,
                    kernel_size=1,
                    stride=stride,
                    bias=False,
                ),
                nn.BatchNorm2d(planes * block.expansion, momentum=BN_MOMENTUM),
            )
        layers = [block(inplanes, planes, stride=stride, downsample=downsample)]
        inplanes = planes * block.expansion
        for i in range(1, blocks):
            no_relu = i == (blocks - 1)
            layers.append(block(inplanes, planes, stride=1, no_relu=no_relu))
        return nn.Sequential(*layers)

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def _forward_features(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.conv1(x)
        x = self.layer1(x)
        x = self.relu(self.layer2(self.relu(x)))
        high_h, high_w = x.shape[-2], x.shape[-1]

        x_low = self.layer3(x)
        x_high = self.layer3_(x)
        x_fused = x_low + self.down3(self.relu(x_high))
        x_high = x_high + F.interpolate(
            self.compression3(self.relu(x_low)),
            size=(high_h, high_w),
            mode="bilinear",
            align_corners=False,
        )

        aux_feat = x_high

        x_low = self.layer4(self.relu(x_fused))
        x_high = self.layer4_(self.relu(x_high))
        x_fused = x_low + self.down4(self.relu(x_high))
        x_high = x_high + F.interpolate(
            self.compression4(self.relu(x_low)),
            size=(high_h, high_w),
            mode="bilinear",
            align_corners=False,
        )

        x_high = self.layer5_(self.relu(x_high))
        x_low = F.interpolate(
            self.spp(self.layer5(self.relu(x_fused))),
            size=(high_h, high_w),
            mode="bilinear",
            align_corners=False,
        )
        main_feat = x_low + x_high
        return main_feat, aux_feat

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        in_h, in_w = x.shape[-2], x.shape[-1]
        main_feat, _ = self._forward_features(x)
        logits = self.final_layer(main_feat)
        return F.interpolate(logits, size=(in_h, in_w), mode="bilinear", align_corners=False)

    def forward_with_aux(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return ``(main_logits, aux_logits)`` both upsampled to input ``(H, W)``."""
        in_h, in_w = x.shape[-2], x.shape[-1]
        main_feat, aux_feat = self._forward_features(x)
        main_logits = F.interpolate(
            self.final_layer(main_feat), size=(in_h, in_w), mode="bilinear", align_corners=False
        )
        aux_logits = F.interpolate(
            self.aux_head(aux_feat), size=(in_h, in_w), mode="bilinear", align_corners=False
        )
        return main_logits, aux_logits

    def get_param_groups(
        self,
        backbone_lr: float,
        head_lr: float,
        weight_decay: float = 1e-4,
    ) -> List[Dict[str, object]]:
        """Separate decay / no-decay parameter groups (compatible with unified trainer)."""
        decay, no_decay = [], []
        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            if param.ndim == 1 or name.endswith(".bias") or "bn" in name:
                no_decay.append(param)
            else:
                decay.append(param)
        lr = head_lr if head_lr is not None else backbone_lr
        groups: List[Dict[str, object]] = []
        if decay:
            groups.append({"params": decay, "lr": lr, "weight_decay": weight_decay})
        if no_decay:
            groups.append({"params": no_decay, "lr": lr, "weight_decay": 0.0})
        return groups
