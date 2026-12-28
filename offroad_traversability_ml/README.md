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
    --worlds forest hill park lake --num-poses 150 --out-dir /root/ugv_ws/datasets/gazebo_sim"
```

## Testing

```bash
docker exec ugv-gazebo /root/ugv_ws/.venv_ml/bin/python -m pytest /root/ugv_ws/offroad_traversability_ml/tests
```
