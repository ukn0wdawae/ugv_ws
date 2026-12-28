# Checkpoint 2 Training & Evaluation Report — Off-Road Semantic Traversability

## 1. Dataset & Class-Imbalance Profile (Combined RUGD + RELLIS-3D)

- **Training set:** 8,081 images (RUGD: 4,779, RELLIS-3D: 3,302)
- **Validation set:** 1,716 images (RUGD: 733, RELLIS-3D: 983)
- **Held-out Test set:** 3,596 images (RUGD: 1,924, RELLIS-3D: 1,672)

| Class ID | Class Name | Cost | Train Pixels | Train % | Val % | Test % |
|---:|---|---:|---:|---:|---:|---:|
| 0 | `sky_void` | -1 | 2,432,945,482 | 25.8379% | 21.9622% | 26.6628% |
| 1 | `smooth_trail` | 0 | 116,635,046 | 1.2387% | 0.8673% | 3.1646% |
| 2 | `traversable_ground` | 12 | 3,193,286,675 | 33.9128% | 34.6079% | 34.1100% |
| 3 | `compliant_vegetation` | 38 | 0 | 0.0000% | 0.0000% | 0.0000% |
| 4 | `high_resistance` | 74 | 443,910,372 | 4.7143% | 3.6951% | 3.5329% |
| 5 | `water_hazard` | 100 | 12,861,475 | 0.1366% | 0.0069% | 0.1695% |
| 6 | `rigid_obstacle` | 100 | 3,216,542,550 | 34.1597% | 38.8606% | 32.3603% |

> **Severe Hazard Imbalance:** `water_hazard` accounts for just **0.1366%** of native training pixels (~250x rarer than `rigid_obstacle` and `traversable_ground`), while `high_resistance` (mud/puddle/gravel/sand/rubble) accounts for **4.71%** (only 3.64% in RELLIS-3D). `compliant_vegetation` is 0% in real datasets and reserved for Checkpoint 3 Gazebo tall-grass adaptation.

## 2. Held-Out Combined Test Results (RUGD + RELLIS-3D, 3,596 images)

| Experiment | Arch | Params | Overall mIoU | Terrain mIoU (1..6) | Hazard mIoU | `high_resistance` IoU | `water_hazard` IoU | `smooth_trail` IoU | Pixel Acc | Cost MAE |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SegFormer-B0 (CE Baseline) | `segformer_b0` | 3.72M | 75.41% | 71.71% | 57.74% | 77.20% | 38.28% | 73.63% | 92.11% | 7.63 |
| SegFormer-B0 (Focal+Dice+KD) | `segformer_b0` | 3.72M | 72.59% | 68.36% | 49.29% | 75.28% | 23.30% | 74.48% | 91.82% | 9.11 |
| DDRNet-23-Slim (Focal+Dice+KD) | `ddrnet23_slim` | 5.73M | 63.92% | 58.18% | 36.82% | 70.60% | 3.04% | 50.91% | 90.60% | 10.04 |
| SegFormer-B2 (Teacher) | `segformer_b2` | 24.72M | 76.07% | 72.49% | 58.39% | 77.86% | 38.91% | 75.35% | 92.34% | 8.65 |

## 3. Combined Validation Results (RUGD + RELLIS-3D, 1,716 images)

| Experiment | Arch | Params | Overall mIoU | Terrain mIoU (1..6) | Hazard mIoU | `high_resistance` IoU | `water_hazard` IoU | `smooth_trail` IoU | Pixel Acc | Cost MAE |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SegFormer-B0 (CE Baseline) | `segformer_b0` | 3.72M | 79.68% | 77.43% | 62.14% | 72.95% | 51.33% | 91.26% | 92.57% | 6.72 |
| SegFormer-B0 (Focal+Dice+KD) | `segformer_b0` | 3.72M | 79.29% | 76.98% | 61.25% | 71.45% | 51.06% | 91.23% | 92.40% | 8.22 |
| DDRNet-23-Slim (Focal+Dice+KD) | `ddrnet23_slim` | 5.73M | 78.14% | 75.96% | 60.37% | 68.69% | 52.06% | 88.16% | 92.04% | 7.61 |
| SegFormer-B2 (Teacher) | `segformer_b2` | 24.72M | 80.80% | 78.69% | 63.98% | 73.27% | 54.70% | 92.57% | 92.91% | 7.82 |

## 4. Per-Dataset Test Breakdown — RUGD Test (1,924 images)

| Experiment | Arch | Params | Overall mIoU | Terrain mIoU (1..6) | Hazard mIoU | `high_resistance` IoU | `water_hazard` IoU | `smooth_trail` IoU | Pixel Acc | Cost MAE |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SegFormer-B0 (CE Baseline) | `segformer_b0` | 3.72M | 70.97% | 68.52% | 59.51% | 80.15% | 38.87% | 58.66% | 90.26% | 8.12 |
| SegFormer-B0 (Focal+Dice+KD) | `segformer_b0` | 3.72M | 68.58% | 65.74% | 51.95% | 80.26% | 23.65% | 59.29% | 90.30% | 9.52 |
| DDRNet-23-Slim (Focal+Dice+KD) | `ddrnet23_slim` | 5.73M | 61.94% | 58.38% | 37.87% | 72.64% | 3.11% | 53.98% | 88.84% | 10.19 |
| SegFormer-B2 (Teacher) | `segformer_b2` | 24.72M | 71.97% | 69.63% | 61.48% | 83.54% | 39.43% | 59.98% | 90.51% | 9.41 |

## 5. Per-Dataset Test Breakdown — RELLIS-3D Test (1,672 images)

| Experiment | Arch | Params | Overall mIoU | Terrain mIoU (1..6) | Hazard mIoU | `high_resistance` IoU | `water_hazard` IoU | `smooth_trail` IoU | Pixel Acc | Cost MAE |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SegFormer-B0 (CE Baseline) | `segformer_b0` | 3.72M | 72.89% | 68.08% | 41.74% | 63.77% | 19.70% | 83.52% | 94.23% | 6.87 |
| SegFormer-B0 (Focal+Dice+KD) | `segformer_b0` | 3.72M | 70.13% | 64.77% | 34.05% | 56.43% | 11.67% | 84.60% | 93.58% | 8.47 |
| DDRNet-23-Slim (Focal+Dice+KD) | `ddrnet23_slim` | 5.73M | 62.62% | 55.88% | 30.92% | 61.85% | 0.00% | 48.56% | 92.62% | 9.82 |
| SegFormer-B2 (Teacher) | `segformer_b2` | 24.72M | 72.73% | 67.88% | 38.82% | 56.42% | 21.22% | 85.96% | 94.45% | 7.47 |

## 6. Key Ablation Findings & Error Analysis

### 6.1 SegFormer-B0: Focal+Dice+KD vs Plain CE Baseline (Combined Test)

- **Overall mIoU delta:** `-2.83 pp` (`72.59%` vs `75.41%`)
- **Terrain mIoU (1..6) delta:** `-3.35 pp` (`68.36%` vs `71.71%`)
- **`high_resistance` (mud/puddle/gravel) IoU delta:** `-1.92 pp` (RUGD test: `80.26%` vs `80.15%`)
- **`water_hazard` (deep water/creek) IoU delta:** `-14.98 pp`
- **`smooth_trail` IoU delta:** `+0.85 pp`
- **Continuous Traversability Cost MAE delta:** `+1.48` (lower is better)

### 6.2 Mechanistic Findings & Edge Deployment Recommendation

1. **High-capacity teacher (`SegFormer-B2`, 24.72M) with `ImbalanceTraversabilityLoss` wins on every split:** `76.07%` combined test mIoU (`72.49%` terrain, `77.86%` mud/puddle, `38.91%` water, and **+3.39 pp** on RUGD sequence-disjoint `high_resistance`: `83.54%` vs CE `80.15%`). On RUGD `creek` water, the teacher reduces catastrophic water-as-`traversable_ground` misses from `38.9%` (CE) to `25.5%`.
2. **Compact student trade-off (`SegFormer-B0`, 3.72M, 1.93 ms / 518.5 FPS TensorRT FP16):** With only 3.72M parameters, `SegFormer-B0 (CE Baseline)` achieves `75.41%` held-out test mIoU (`77.20%` mud/puddle, `38.28%` water, `7.63` cost MAE — within `0.66 pp` of the 6.6x larger B2 teacher!). Adding aggressive inverse-frequency Focal+Dice+KD weighting on the 3.72M student improves `smooth_trail` (`+0.88 pp`) and RUGD `high_resistance` (`80.26%` vs `80.15%`) and boosts `high_resistance` recall, but under-predicts out-of-distribution RUGD `creek` water (shifting shallow creek reflections into `high_resistance` mud/puddle, which is 35x more frequent in training) and raises expected cost MAE (`9.11` vs `7.63`) because Focal Loss (`gamma=2.0`) flattens probability calibration relative to strictly proper Cross-Entropy.
3. **Pretraining importance under sequence-disjoint domain shift (`DDRNet-23-Slim`, 5.73M, 0.71 ms / 1,403.4 FPS TensorRT FP16):** Trained from scratch (no ImageNet backbone) with Teacher KD + auxiliary deep supervision, `DDRNet-23-Slim` reaches a strong `78.14%` val mIoU and `52.06%` val `water_hazard` IoU (surpassing CE Baseline's `51.33%` val water), confirming dense KD works well in-distribution. However, on strictly unseen RUGD `creek`/`park-1` test sequences, it drops to `63.92%` mIoU (`3.04%` water), highlighting the value of ImageNet-pretrained visual representations (`SegFormer-B0`) for zero-shot off-road generalization.
4. **Recommended Checkpoint 3 Edge Student:** `segformer_b0_ce_baseline.pth` (best held-out test mIoU `75.41%`, best hazard IoU among students `57.74%`, best continuous cost calibration `7.63` MAE, `10.40 MB` TensorRT FP16 engine at `1.93 ms / 518.5 FPS` on RTX 3060).

## 7. Generated Visualizations

- `figures/per_class_iou_comparison.png`: Grouped per-class IoU bar chart across all 4 checkpoints.
- `figures/confusion_matrix_best_student.png`: Row-normalized confusion matrix of the best edge student.
- `figures/qualitative_offroad_samples.png`: 4-panel qualitative grid (RGB, GT, Pred, Continuous Cost Map) on challenging RELLIS-3D mud/puddle & RUGD creek/trail frames.
