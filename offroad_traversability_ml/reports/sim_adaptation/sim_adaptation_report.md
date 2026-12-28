# Four-world Gazebo adaptation evaluation

Both backends used the same 111 validation poses. The training run selected its checkpoint on this spatial split. The test poses remain separate.

Each timing covers one forward pass after three warmups. TensorRT includes host/device transfers. PyTorch uses a GPU-resident input when running on CUDA.

| Backend | mIoU | Terrain mIoU | Hazard mIoU | Mean (ms) | p95 (ms) |
|---|---:|---:|---:|---:|---:|
| pytorch_fp32 | 0.8556 | 0.8501 | 0.8315 | 7.57 | 8.35 |
| tensorrt_fp16 | 0.8556 | 0.8501 | 0.8314 | 3.88 | 4.82 |

FP16 changed mIoU by -0.001 percentage points. The backends disagreed on 0.0096% of pixels.

## Per-world IoU

Means include classes present in the ground truth. A dash indicates no labeled pixels.

| Backend | World | mIoU | sky_void | smooth_trail | traversable_ground | compliant_vegetation | high_resistance | water_hazard | rigid_obstacle |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| pytorch_fp32 | all | 0.8556 | 0.8884 | 0.9475 | 0.9690 | 0.6897 | 0.7553 | 0.9077 | 0.8318 |
| pytorch_fp32 | forest | 0.8524 | 0.8903 | 0.9558 | 0.9605 | 0.5672 | — | — | 0.8884 |
| pytorch_fp32 | hill | 0.8101 | 0.6770 | 0.9437 | 0.9047 | 0.7247 | — | — | 0.8004 |
| pytorch_fp32 | park | 0.9170 | 0.9337 | 0.9426 | 0.9890 | — | — | — | 0.8028 |
| pytorch_fp32 | lake | 0.8250 | 0.9517 | — | 0.9934 | 0.4934 | 0.7570 | 0.9077 | 0.8470 |
| tensorrt_fp16 | all | 0.8556 | 0.8884 | 0.9475 | 0.9690 | 0.6897 | 0.7552 | 0.9076 | 0.8318 |
| tensorrt_fp16 | forest | 0.8525 | 0.8904 | 0.9558 | 0.9605 | 0.5672 | — | — | 0.8884 |
| tensorrt_fp16 | hill | 0.8101 | 0.6770 | 0.9437 | 0.9047 | 0.7248 | — | — | 0.8004 |
| tensorrt_fp16 | park | 0.9170 | 0.9337 | 0.9426 | 0.9890 | — | — | — | 0.8028 |
| tensorrt_fp16 | lake | 0.8250 | 0.9517 | — | 0.9934 | 0.4934 | 0.7569 | 0.9077 | 0.8470 |

![RGB, ground truth and FP16 predictions](sim_4world_qualitative.png)
