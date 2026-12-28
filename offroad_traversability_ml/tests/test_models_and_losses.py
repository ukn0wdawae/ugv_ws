"""Unit tests for Checkpoint 2 models, losses, metrics, checkpoint format, and ONNX export."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnx
import pytest
import torch

from offroad_ml.losses import (
    DistillationLoss,
    ImbalanceTraversabilityLoss,
    MultiClassFocalLoss,
    MultiClassSoftDiceLoss,
    StandardCELoss,
    compute_enet_class_weights,
)
from offroad_ml.metrics import SegmentationMetrics, logits_to_expected_traversability_cost
from offroad_ml.models import (
    SUPPORTED_ARCHITECTURES,
    build_model,
    load_model_from_checkpoint,
)
from offroad_ml.taxonomy import CLASS_NAMES, NUM_CLASSES, TRAVERSABILITY_COSTS
from offroad_ml.train import save_checkpoint


# ---------------------------------------------------------------------------
# 1. Model Factory & Forward Contract Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("arch", SUPPORTED_ARCHITECTURES)
def test_build_model_forward_contract_and_gradients(arch: str) -> None:
    model = build_model(arch=arch, num_classes=NUM_CLASSES, pretrained=False)
    model.train()

    x = torch.randn(2, 3, 128, 160, dtype=torch.float32)
    logits = model(x)

    assert isinstance(logits, torch.Tensor)
    assert logits.dtype == torch.float32
    assert tuple(logits.shape) == (2, NUM_CLASSES, 128, 160)
    assert torch.isfinite(logits).all()

    # Backprop check
    loss = logits.mean()
    loss.backward()
    has_grad = any(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    assert has_grad


def test_build_model_invalid_arch_raises() -> None:
    with pytest.raises(ValueError, match="Unsupported architecture"):
        build_model("nonexistent_arch", num_classes=7, pretrained=False)


def test_ddrnet_aux_head_and_param_count() -> None:
    model = build_model("ddrnet23_slim", num_classes=7, pretrained=False)
    n_params = sum(p.numel() for p in model.parameters())
    assert 4_500_000 <= n_params <= 7_000_000, f"Unexpected DDRNet-23-Slim params: {n_params}"

    x = torch.randn(2, 3, 192, 256)
    main_logits, aux_logits = model.forward_with_aux(x)
    assert tuple(main_logits.shape) == (2, 7, 192, 256)
    assert tuple(aux_logits.shape) == (2, 7, 192, 256)


def test_checkpoint_save_and_reload_contract(tmp_path: Path) -> None:
    model = build_model("ddrnet23_slim", num_classes=7, pretrained=False).eval()
    ckpt_path = tmp_path / "test_ckpt.pth"
    val_metrics = {"overall_miou": 0.71, "terrain_miou": 0.68, "hazard_miou": 0.52}
    save_checkpoint(
        ckpt_path,
        arch="ddrnet23_slim",
        model=model,
        img_size=[384, 512],
        epoch=3,
        val_metrics=val_metrics,
    )

    reloaded, ckpt = load_model_from_checkpoint(ckpt_path, map_location="cpu")
    reloaded.eval()
    assert ckpt["arch"] == "ddrnet23_slim"
    assert ckpt["num_classes"] == 7
    assert ckpt["img_size"] == [384, 512]
    assert ckpt["epoch"] == 3
    assert ckpt["class_names"] == list(CLASS_NAMES)
    assert ckpt["val_metrics"]["terrain_miou"] == pytest.approx(0.68)

    x = torch.randn(1, 3, 128, 160)
    with torch.no_grad():
        assert torch.allclose(model(x), reloaded(x), atol=1e-5)


# ---------------------------------------------------------------------------
# 2. Losses & Class Weighting Tests
# ---------------------------------------------------------------------------


def test_compute_enet_class_weights_properties() -> None:
    counts = np.array([2500, 120, 3400, 0, 470, 14, 3400], dtype=np.int64)
    w = compute_enet_class_weights(counts, num_classes=7, enet_c=1.08, max_ratio=5.0)
    assert w.shape == (7,)
    assert w.dtype == torch.float32
    assert float(w[3]) == 0.0  # absent class gets 0
    active = w[counts > 0]
    assert float(active.mean()) == pytest.approx(1.0, abs=1e-4)
    # Rare water_hazard (idx 5) > high_resistance (idx 4) > traversable_ground (idx 2)
    assert float(w[5]) > float(w[4]) > float(w[2])
    assert float(active.max() / active.min()) <= 5.0 + 1e-4


def test_all_losses_finite_and_differentiable() -> None:
    torch.manual_seed(0)
    B, C, H, W = 2, NUM_CLASSES, 32, 32
    logits = torch.randn(B, C, H, W, requires_grad=True)
    teacher_logits = torch.randn(B, C, H, W)
    # Target includes rare classes 4 & 5, excludes absent class 3
    target = torch.randint(0, C, (B, H, W))
    target[target == 3] = 2

    counts = np.array([2500, 120, 3400, 0, 470, 14, 3400], dtype=np.int64)
    w = compute_enet_class_weights(counts)

    ce = StandardCELoss()
    l_ce = ce(logits, target)
    assert torch.isfinite(l_ce) and l_ce.item() > 0.0

    ce_ign = StandardCELoss(ignore_index=0)
    l_ce_ign = ce_ign(logits, target)
    assert torch.isfinite(l_ce_ign) and l_ce_ign.item() > 0.0

    focal = MultiClassFocalLoss(gamma=2.0, class_weights=w)
    dice = MultiClassSoftDiceLoss(present_only=True)
    imb = ImbalanceTraversabilityLoss(class_weights=w, gamma=2.0, focal_weight=1.0, dice_weight=0.5)
    l_imb, comps = imb(logits, target, return_components=True)
    assert torch.isfinite(l_imb) and l_imb.item() > 0.0
    assert comps["total"] == pytest.approx(comps["focal"] + 0.5 * comps["dice"], rel=1e-4)
    assert torch.isfinite(focal(logits, target))
    assert 0.0 <= dice(logits, target).item() <= 1.0

    kd = DistillationLoss(class_weights=w, temperature=3.0, alpha=0.4)
    l_kd, kd_comps = kd(logits, target, teacher_logits=teacher_logits, return_components=True)
    assert torch.isfinite(l_kd) and l_kd.item() > 0.0
    assert kd_comps["kd"] > 0.0
    l_kd.backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()

    # Exact teacher match should have near-zero KL divergence
    l_same, same_comps = kd(teacher_logits.detach(), target, teacher_logits=teacher_logits, return_components=True)
    assert same_comps["kd"] == pytest.approx(0.0, abs=1e-5)


def test_focal_and_dice_edge_case_all_ignored() -> None:
    logits = torch.randn(1, NUM_CLASSES, 16, 16, requires_grad=True)
    target = torch.zeros(1, 16, 16, dtype=torch.long)  # all sky_void=0
    imb = ImbalanceTraversabilityLoss(ignore_index=0)
    loss = imb(logits, target)
    assert torch.isfinite(loss) and loss.item() == 0.0
    loss.backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()


# ---------------------------------------------------------------------------
# 3. Metrics & Continuous Traversability Cost MAE Tests
# ---------------------------------------------------------------------------


def test_metrics_perfect_and_imperfect_predictions() -> None:
    B, H, W = 2, 16, 16
    target = torch.zeros(B, H, W, dtype=torch.long)
    target[:, 0:4, :] = 0   # sky_void (cost -1)
    target[:, 4:8, :] = 1   # smooth_trail (cost 0)
    target[:, 8:10, :] = 2  # traversable_ground (cost 12)
    target[:, 10:12, :] = 4 # high_resistance (cost 74)
    target[:, 12:14, :] = 5 # water_hazard (cost 100)
    target[:, 14:16, :] = 6 # rigid_obstacle (cost 100)

    # Near-one-hot perfect logits
    perfect_logits = torch.full((B, NUM_CLASSES, H, W), -20.0)
    perfect_logits.scatter_(1, target.unsqueeze(1), 20.0)

    m = SegmentationMetrics()
    m.update(perfect_logits, target)
    res = m.compute()

    assert res["overall_miou"] == pytest.approx(1.0, abs=1e-5)
    assert res["terrain_miou"] == pytest.approx(1.0, abs=1e-5)
    assert res["hazard_miou"] == pytest.approx(1.0, abs=1e-5)
    assert res["pixel_accuracy"] == pytest.approx(1.0, abs=1e-5)
    assert res["per_class_iou"]["compliant_vegetation"] is None  # absent in GT
    assert res["traversability_cost_mae"] == pytest.approx(0.0, abs=1e-3)

    # Expected cost range check
    cost_map = logits_to_expected_traversability_cost(perfect_logits)
    assert float(cost_map.min()) >= 0.0 and float(cost_map.max()) <= 100.0 + 1e-4

    # Deliberate mistake: predict smooth_trail (cost 0) everywhere on water_hazard (cost 100)
    bad_logits = perfect_logits.clone()
    bad_logits[:, :, 12:14, :] = -20.0
    bad_logits[:, 1, 12:14, :] = 20.0  # predict smooth_trail on water rows (1/6 of terrain pixels)
    m2 = SegmentationMetrics()
    m2.update(bad_logits, target)
    res2 = m2.compute()
    assert res2["per_class_iou"]["water_hazard"] == pytest.approx(0.0, abs=1e-5)
    # 2 of 12 terrain rows have error 100 -> MAE = 100 * 2 / 12 = 16.6667
    assert res2["traversability_cost_mae"] == pytest.approx(100.0 * 2.0 / 12.0, abs=0.05)


# ---------------------------------------------------------------------------
# 4. ONNX Opset-17 Static Export Compatibility Test
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("arch", ("segformer_b0", "ddrnet23_slim"))
def test_onnx_opset17_static_export(arch: str, tmp_path: Path) -> None:
    model = build_model(arch=arch, num_classes=7, pretrained=False).eval()
    dummy = torch.randn(1, 3, 384, 512, dtype=torch.float32)
    onnx_path = tmp_path / f"{arch}.onnx"

    torch.onnx.export(
        model,
        dummy,
        str(onnx_path),
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["logits"],
        dynamo=False,
    )
    m_onnx = onnx.load(str(onnx_path))
    assert m_onnx.ir_version <= 10
    assert any(op.version == 17 for op in m_onnx.opset_import)
    onnx.checker.check_model(m_onnx)
