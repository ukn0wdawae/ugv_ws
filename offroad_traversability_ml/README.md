# Off-Road Semantic Traversability ML (`offroad_traversability_ml`)

Standalone, production-oriented semantic segmentation, dataset pipeline, and TensorRT edge deployment toolkit for off-road autonomous UGV traversability estimation.

## Unified 7-Class Traversability Taxonomy

Heterogeneous annotations from **RUGD**, **RELLIS-3D**, and **NEGS-UGV Gazebo worlds** (`forest`, `hill`, `park`, `lake`) are mapped into a single 7-class ontology aligned with Nav2 costmap semantics:

| ID | Class Name | Cost | Behavior | Source Examples |
|---:|---|---:|---|---|
| `0` | `sky_void` | `-1` | Ignore / non-ground | Sky, void, unlabeled pixels |
| `1` | `smooth_trail` | `0` | Preferred path | Asphalt, concrete, footbridge, packed dirt road (`camino`), park walkways |
| `2` | `traversable_ground` | `12` | Nominal terrain | Dirt, short grass, mulch, lawn |
| `3` | `compliant_vegetation` | `38` | Relaxes LiDAR `step_lethal` | Tall grass (`altaniv`), pliable weeds |
| `4` | `high_resistance` | `74` | Penalized terrain | Mud, puddle, gravel, sand, rubble, rock-bed |
| `5` | `water_hazard` | `100` | **Lethal** | Deep water, river, creek, lake (`lago`) |
| `6` | `rigid_obstacle` | `100` | **Lethal** | Tree, bush, rock, log, fence, bench, building, pole, barrier |

## Environment Setup (`ugv-gazebo` CUDA Container)

The GPU training & TensorRT export stack runs inside an isolated Python 3.10 virtual environment at `/root/ugv_ws/.venv_ml` inside the `ugv-gazebo` Docker container (leaving system ROS 2 Humble packages untouched):

```bash
docker exec ugv-gazebo /root/ugv_ws/.venv_ml/bin/python -c \
  "import torch, onnxruntime as ort, tensorrt as trt; \
   print('PyTorch:', torch.__version__, 'CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0)); \
   print('ORT providers:', ort.get_available_providers()); \
   print('TensorRT:', trt.__version__)"
```

## Datasets

### 1. RUGD & RELLIS-3D (2D RGB + Semantic Masks)

Run the resumable downloader (stores data in gitignored `datasets/`):

```bash
docker exec ugv-gazebo /root/ugv_ws/.venv_ml/bin/python -m offroad_ml.datasets.download_datasets \
  --datasets rugd rellis3d --data-root /root/ugv_ws/datasets
```

- **RUGD**: Official Wigness et al. (IROS 2019, Table I) sequence-disjoint splits (`train`: 12 seqs, `val`: `park-8` + `trail-5`, `test`: `creek` + `park-1` + `trail-7` + `trail-13`) — zero frame leakage.
- **RELLIS-3D**: Official `Rellis_3D_image_split.zip` contiguous-segment splits (`train.lst`: 3,302, `val.lst`: 983, `test.lst`: 1,672) — zero frame overlap, plus optional `split_mode="sequence_disjoint"`.

### 2. Gazebo Paired RGB + Semantic Masks (`gazebo_sim`)

Capture 1:1 pixel-aligned `(rgb, mask)` pairs across `forest`, `hill`, `park`, and `lake` inside `ugv-gazebo` (with ROS 2 Humble sourced):

```bash
docker exec ugv-gazebo bash -lc "source /opt/ros/humble/setup.bash && \
  PYTHONPATH=/root/ugv_ws/offroad_traversability_ml \
  python3 -m offroad_ml.sim_data.collect_gazebo_pairs \
    --worlds forest hill park lake --num-poses 200 --out-dir /root/ugv_ws/datasets/gazebo_sim"
```

## Testing

```bash
docker exec ugv-gazebo /root/ugv_ws/.venv_ml/bin/python -m pytest /root/ugv_ws/offroad_traversability_ml/tests
```

## Results on the real-data test split

The RTX 3060 Laptop GPU ran each backend on all 3,596 test images. The FP16
SegFormer retained the best student’s accuracy within 0.01 percentage points.
Its 38.25% water IoU still leaves substantial error. Keep the real-data results
separate from any score obtained after training on the simulated shoreline.

| TensorRT FP16 model | mIoU | High-resistance IoU | Water IoU | Mean | p95 | FPS |
|---|---:|---:|---:|---:|---:|---:|
| SegFormer-B0 CE | 75.41% | 77.20% | 38.25% | 3.69 ms | 3.95 ms | 271.1 |
| DDRNet-23-Slim KD | 63.91% | 70.59% | 3.01% | 2.40 ms | 2.63 ms | 416.4 |

![Accuracy versus inference latency for the two students and four backends](reports/edge_benchmark/pareto_latency_miou.png)

## Reproduce the deployment comparison

Run these commands inside `ugv-gazebo` from `/root/ugv_ws/offroad_traversability_ml`.
The [training report](reports/checkpoint2_training_report.md) describes the student checkpoints.
The [deployment report](reports/edge_benchmark/benchmark_report.md) compares the two students on
the same combined RUGD and RELLIS-3D test split. Calibration uses training images only.
Use a fresh calibration cache when changing data, weights or input shapes.

```bash
py=../.venv_ml/bin/python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
out=reports/edge_benchmark
for m in segformer_b0_ce_baseline ddrnet23_slim_focal_dice_kd; do
  "$py" -m offroad_ml.deploy.export_onnx --checkpoint "checkpoints/$m.pth" \
    --output "engines/$m.onnx" --report-json "engines/$m.onnx_report.json"
  "$py" -m offroad_ml.deploy.build_tensorrt --onnx "engines/$m.onnx" \
    --precisions fp16 int8 --calib-data-root ../datasets --calib-sources rugd rellis3d \
    --calib-samples 200 --timing-cache engines/trt_timing.cache --report-json "engines/$m.trt_report.json"
  "$py" -m offroad_ml.deploy.benchmark_edge --checkpoint "checkpoints/$m.pth" \
    --onnx "engines/$m.onnx" --trt-fp16 "engines/${m}_fp16.engine" \
    --trt-int8 "engines/${m}_int8.engine" --model-name "$m" \
    --data-root ../datasets --dataset combined --split test --output-dir "$out/$m"
done
"$py" -m offroad_ml.deploy.benchmark_edge --merge "$out"/*/benchmark_results.json \
  --hardware "$(nvidia-smi --query-gpu=name --format=csv,noheader)" \
  --title 'RUGD and RELLIS-3D test split' --output-dir "$out"
```

The latency measurement uses one 384 × 512 frame, 30 warmups and 200 synchronized inferences.
It includes transfers between host and GPU. The JSON contains separate end-to-end timings
with image preprocessing and postprocessing. Neither figure measures ROS or navigation latency.
Jetson RAM figures are estimates. Rebuild the engine on the target GPU and measure the
complete navigation stack before relying on a memory budget.

## Train and run the Gazebo model

Use an idle simulator and a working OpenGL display in the container. Run from `/root/ugv_ws`.
The collector renders each pose twice, once for RGB and once with emissive labels and depth.
It partitions camera positions along the world X axis. Views from different positions
can still include the same landmarks. These synthetic scores measure adaptation to the
four scenes and do not estimate accuracy on a new real-world route.

```bash
source /opt/ros/humble/setup.bash
source install/setup.bash
ROS_DOMAIN_ID=83 GAZEBO_MASTER_URI=http://localhost:11483 \
  PYTHONPATH="$PWD/offroad_traversability_ml:$PYTHONPATH" \
  python3 -m offroad_ml.sim_data.collect_gazebo_pairs --worlds forest hill park lake --num-poses 200
.venv_ml/bin/python -m offroad_ml.sim_data.evaluate_sim --sanity-only
```

Check [the paired frames](reports/sim_adaptation/gazebo_pair_sanity.png) before training.
The following script starts from the real-data SegFormer-B0 CE student, trains the full
network, selects the best validation mIoU, exports ONNX, builds FP16 and measures parity.
The real-data checkpoint stays separate. Model binaries and captured frames are gitignored.

```bash
bash offroad_traversability_ml/run_sim_adaptation.sh --batch-size 4 --grad-accum 1 --backbone-lr 0.00005
colcon build --symlink-install --packages-select ugv_gazebo ugv_traversability ugv_coqui_behavior
source install/setup.bash
bash docker/run_coqui_survey_trial.sh lake_vision 42 120 lidar lake false --semantic
```

The default survey still uses geometry alone. With `--semantic`, the inference node uses
`engines/segformer_b0_gazebo_4world_fp16.engine` and publishes a timestamped class and
confidence mask on `/semantic_traversability/mask`. Check the launch log for nonzero
`sem_masks` at the map node. The segmentation node's frame count alone does not establish fusion.
For a matched comparison, run `python3 tests/sim/run_semantic_surveys.py --seconds 60`.
Each run uses LiDAR localization, fixed spawn and frog positions, and the same seed.
The search budget excludes homing. The runner writes grades and logs under `coqui_surveys/`.

### Four-world validation results

The [adaptation report](reports/sim_adaptation/sim_adaptation_report.md) covers 111 validation
poses from 800 captured pairs. Training used 564 poses with extra crops of lake hazards.
The remaining 125 poses were held out of model selection. Epoch 12 of 15 gave the best
validation score. FP16 reached **85.56% mIoU** and **4.82 ms p95** on the RTX 3060.
The FP16 engine agreed with FP32 on 99.9904% of validation pixels. The Hill path uses
the same packed-trail material in collection and in the survey world. This is a scene
change, so comparisons with older Hill runs also reflect a different road appearance.

| World | FP16 mIoU | Selected class IoU |
|---|---:|---|
| Forest | 85.25% | Trail 95.58%, tall grass 56.72% |
| Hill | 81.01% | Switchback trail 94.37%, tall grass 72.48% |
| Park | 91.70% | Path 94.26%, rigid obstacles 80.28% |
| Lake | 82.50% | Mud 75.69%, water 90.77%, tall grass 49.34% |

Each world mean uses only classes present in that world's validation masks. The pooled
score uses a single confusion matrix across all four worlds. Thin grass and occluded
vegetation remain weak points. Check the [validation examples](reports/sim_adaptation/sim_4world_qualitative.png)
alongside the aggregate scores.

### Closed-loop navigation

The [four-world survey comparison](../tests/sim/reports/full_survey_comparison.md)
measures what happened when the rover used the Gazebo FP16 model at seed 42.

| Mode | Matched frogs | Visual confirmations | Returns home | Mean terrain map update |
|---|---:|---:|---:|---:|
| Geometry alone | 23/24 | 17 | 2/4 | 35.69 ms |
| Geometry with SegFormer-B0 | 24/24 | 18 | 4/4 | 38.76 ms |

The map timings exclude camera inference and projection. Both modes reached the
Hill ridge. Only the semantic run completed the descent and returned home.
At Lake, the analytical run entered water and capsized. The semantic run logged
no water entry. Park took longer with fusion. These observations cover one
layout per world and leave real-world water avoidance unverified.
