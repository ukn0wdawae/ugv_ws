# Off-Road Semantic Traversability Edge Deployment Benchmark

**Host:** x86_64 / Python 3.10.12 | **Input Size:** 384×512

## 1. Accuracy, Speed & Footprint Summary

| Model | Backend | Precision | Size (MB) | mIoU | Terrain mIoU | High-Res IoU | Water IoU | Cost MAE | Argmax vs FP32 | Mean (ms) | p50 (ms) | p95 (ms) | FPS | VRAM Δ (MB) | RSS (MB) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **ddrnet23_slim_focal_dice_kd** | `pytorch_fp32` | FP32 | 22.1 | 63.91% | 58.18% | 70.59% | 3.01% | 10.04 | 100.00% | 6.95 | 6.77 | 7.93 | 143.9 | 82.9 | 2220.4 |
| **ddrnet23_slim_focal_dice_kd** | `onnx_gpu` | FP32 | 21.8 | 63.91% | 58.18% | 70.59% | 3.01% | 10.04 | 100.00% | 3.48 | 3.38 | 4.02 | 287.0 | 70.0 | 2477.4 |
| **ddrnet23_slim_focal_dice_kd** | `tensorrt_fp16` | FP16 | 11.6 | 63.91% | 58.18% | 70.59% | 3.01% | 10.04 | 99.97% | 2.40 | 2.41 | 2.63 | 416.4 | 52.0 | 2734.7 |
| **ddrnet23_slim_focal_dice_kd** | `tensorrt_int8` | INT8 | 7.6 | 63.88% | 58.14% | 70.68% | 2.85% | 10.06 | 99.66% | 2.35 | 2.34 | 2.55 | 426.1 | 41.8 | 2750.2 |

### Key Deltas vs PyTorch FP32 Reference

- **ddrnet23_slim_focal_dice_kd** **`onnx_gpu` (FP32)**: **1.99×** speedup (287.0 FPS, p95 4.02 ms), mIoU Δ = **+0.00 pp**, artifact size = **0.99×** FP32.
- **ddrnet23_slim_focal_dice_kd** **`tensorrt_fp16` (FP16)**: **2.89×** speedup (416.4 FPS, p95 2.63 ms), mIoU Δ = **+0.00 pp**, artifact size = **0.53×** FP32.
- **ddrnet23_slim_focal_dice_kd** **`tensorrt_int8` (INT8)**: **2.96×** speedup (426.1 FPS, p95 2.55 ms), mIoU Δ = **-0.03 pp**, artifact size = **0.35×** FP32.

## 2. 4 GB Jetson Orin Nano Unified-Memory Budget Analysis

Budget model: **4096 MB** total LPDDR5 unified RAM = OS/JetPack (**1100 MB**) + ROS 2 Humble / Nav2 / Drivers (**900 MB**) + Perception Stack + Safety Margin (target **≥ 512 MB** free headroom).

| Model | Backend | Framework Overhead (MB) | Model + Workspace (MB) | Perception Total (MB) | OS + ROS 2 / Nav2 (MB) | Projected Total (MB) | Remaining / 4096 MB | Status |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **ddrnet23_slim_focal_dice_kd** | `pytorch_fp32` | 1450.0 | 82.9 | 1532.9 | 2000.0 | **3532.9** | **+563.1** | **PASS** |
| **ddrnet23_slim_focal_dice_kd** | `onnx_gpu` | 480.0 | 70.0 | 550.0 | 2000.0 | **2550.0** | **+1546.0** | **PASS** |
| **ddrnet23_slim_focal_dice_kd** | `tensorrt_fp16` | 210.0 | 52.0 | 262.0 | 2000.0 | **2262.0** | **+1834.0** | **PASS** |
| **ddrnet23_slim_focal_dice_kd** | `tensorrt_int8` | 210.0 | 41.8 | 251.8 | 2000.0 | **2251.8** | **+1844.2** | **PASS** |

Memory values use MiB. VRAM is the change in free device memory between load and evaluation, including PyTorch’s allocator peak where available. Short-lived peaks and allocations from other processes can affect these estimates. Jetson memory figures are projections. All timings come from the benchmark host.
