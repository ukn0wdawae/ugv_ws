# RUGD and RELLIS-3D test split

**GPU:** NVIDIA GeForce RTX 3060 Laptop GPU | **Host:** x86_64 / Python 3.10.12 | **Input Size:** 384×512

## 1. Accuracy, Speed & Footprint Summary

| Model | Backend | Precision | Size (MB) | mIoU | Terrain mIoU | High-Res IoU | Water IoU | Cost MAE | Argmax vs FP32 | Mean (ms) | p50 (ms) | p95 (ms) | FPS | VRAM Δ (MB) | RSS (MB) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **segformer_b0_ce_baseline** | `pytorch_fp32` | FP32 | 14.3 | 75.42% | 71.71% | 77.20% | 38.28% | 7.63 | 100.00% | 8.67 | 8.47 | 9.89 | 115.3 | 229.6 | 2233.6 |
| **segformer_b0_ce_baseline** | `onnx_gpu` | FP32 | 14.3 | 75.42% | 71.72% | 77.21% | 38.30% | 7.63 | 100.00% | 6.96 | 6.87 | 7.39 | 143.7 | 291.6 | 2370.3 |
| **segformer_b0_ce_baseline** | `tensorrt_fp16` | FP16 | 9.9 | 75.41% | 71.71% | 77.20% | 38.25% | 7.63 | 99.98% | 3.69 | 3.64 | 3.95 | 271.1 | 121.2 | 2786.1 |
| **segformer_b0_ce_baseline** | `tensorrt_int8` | INT8 | 9.6 | 75.22% | 71.49% | 76.98% | 37.66% | 7.67 | 99.72% | 4.09 | 4.08 | 4.42 | 244.6 | 90.0 | 2813.2 |
| **ddrnet23_slim_focal_dice_kd** | `pytorch_fp32` | FP32 | 22.1 | 63.91% | 58.18% | 70.59% | 3.01% | 10.04 | 100.00% | 6.95 | 6.77 | 7.93 | 143.9 | 82.9 | 2220.4 |
| **ddrnet23_slim_focal_dice_kd** | `onnx_gpu` | FP32 | 21.8 | 63.91% | 58.18% | 70.59% | 3.01% | 10.04 | 100.00% | 3.48 | 3.38 | 4.02 | 287.0 | 70.0 | 2477.4 |
| **ddrnet23_slim_focal_dice_kd** | `tensorrt_fp16` | FP16 | 11.6 | 63.91% | 58.18% | 70.59% | 3.01% | 10.04 | 99.97% | 2.40 | 2.41 | 2.63 | 416.4 | 52.0 | 2734.7 |
| **ddrnet23_slim_focal_dice_kd** | `tensorrt_int8` | INT8 | 7.6 | 63.88% | 58.14% | 70.68% | 2.85% | 10.06 | 99.66% | 2.35 | 2.34 | 2.55 | 426.1 | 41.8 | 2750.2 |

### Key Deltas vs PyTorch FP32 Reference

- **segformer_b0_ce_baseline** **`onnx_gpu` (FP32)**: **1.25×** speedup (143.7 FPS, p95 7.39 ms), mIoU Δ = **+0.00 pp**, artifact size = **1.01×** FP32.
- **segformer_b0_ce_baseline** **`tensorrt_fp16` (FP16)**: **2.35×** speedup (271.1 FPS, p95 3.95 ms), mIoU Δ = **-0.01 pp**, artifact size = **0.69×** FP32.
- **segformer_b0_ce_baseline** **`tensorrt_int8` (INT8)**: **2.12×** speedup (244.6 FPS, p95 4.42 ms), mIoU Δ = **-0.19 pp**, artifact size = **0.68×** FP32.
- **ddrnet23_slim_focal_dice_kd** **`onnx_gpu` (FP32)**: **1.99×** speedup (287.0 FPS, p95 4.02 ms), mIoU Δ = **+0.00 pp**, artifact size = **0.99×** FP32.
- **ddrnet23_slim_focal_dice_kd** **`tensorrt_fp16` (FP16)**: **2.89×** speedup (416.4 FPS, p95 2.63 ms), mIoU Δ = **+0.00 pp**, artifact size = **0.53×** FP32.
- **ddrnet23_slim_focal_dice_kd** **`tensorrt_int8` (INT8)**: **2.96×** speedup (426.1 FPS, p95 2.55 ms), mIoU Δ = **-0.03 pp**, artifact size = **0.35×** FP32.

## 2. 4 GB Jetson Orin Nano Unified-Memory Budget Analysis

Budget model: **4096 MB** total LPDDR5 unified RAM = OS/JetPack (**1100 MB**) + ROS 2 Humble / Nav2 / Drivers (**900 MB**) + Perception Stack + Safety Margin (target **≥ 512 MB** free headroom).

| Model | Backend | Framework Overhead (MB) | Model + Workspace (MB) | Perception Total (MB) | OS + ROS 2 / Nav2 (MB) | Projected Total (MB) | Remaining / 4096 MB | Status |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **segformer_b0_ce_baseline** | `pytorch_fp32` | 1450.0 | 229.6 | 1679.6 | 2000.0 | **3679.6** | **+416.4** | **TIGHT** |
| **segformer_b0_ce_baseline** | `onnx_gpu` | 480.0 | 291.6 | 771.6 | 2000.0 | **2771.6** | **+1324.4** | **PASS** |
| **segformer_b0_ce_baseline** | `tensorrt_fp16` | 210.0 | 121.2 | 331.2 | 2000.0 | **2331.2** | **+1764.8** | **PASS** |
| **segformer_b0_ce_baseline** | `tensorrt_int8` | 210.0 | 90.0 | 300.0 | 2000.0 | **2300.0** | **+1796.0** | **PASS** |
| **ddrnet23_slim_focal_dice_kd** | `pytorch_fp32` | 1450.0 | 82.9 | 1532.9 | 2000.0 | **3532.9** | **+563.1** | **PASS** |
| **ddrnet23_slim_focal_dice_kd** | `onnx_gpu` | 480.0 | 70.0 | 550.0 | 2000.0 | **2550.0** | **+1546.0** | **PASS** |
| **ddrnet23_slim_focal_dice_kd** | `tensorrt_fp16` | 210.0 | 52.0 | 262.0 | 2000.0 | **2262.0** | **+1834.0** | **PASS** |
| **ddrnet23_slim_focal_dice_kd** | `tensorrt_int8` | 210.0 | 41.8 | 251.8 | 2000.0 | **2251.8** | **+1844.2** | **PASS** |

Memory values use MiB. VRAM is the change in free device memory between load and evaluation, including PyTorch’s allocator peak where available. Short-lived peaks and allocations from other processes can affect these estimates. Jetson memory figures are projections. All timings come from the benchmark host.
