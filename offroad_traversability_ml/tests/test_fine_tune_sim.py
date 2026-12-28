"""Focused checks for the compact Gazebo fine-tuning entry point."""

import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from offroad_ml.datasets.offroad_dataset import discover_gazebo_sim_samples
from offroad_ml.sim_data.fine_tune_sim import DEFAULT_INIT, DEFAULT_OUTPUT, _class_weights, parse_args
from offroad_ml.datasets.offroad_dataset import OffroadSegmentationDataset


def test_fine_tune_cli_defaults_and_overrides(tmp_path: Path) -> None:
    args = parse_args(["--data-root", str(tmp_path), "--epochs", "3", "--no-amp"])
    assert args.init_checkpoint == DEFAULT_INIT
    assert args.output == DEFAULT_OUTPUT
    assert args.epochs == 3
    assert args.no_amp
    assert args.worlds == ["forest", "hill", "park", "lake"]


def test_collector_split_layout_is_consumed(tmp_path: Path) -> None:
    world = tmp_path / "gazebo_sim" / "forest"
    (world / "rgb").mkdir(parents=True)
    (world / "mask").mkdir()
    (world / "splits.json").write_text(json.dumps({"train": ["pose_0001.png"], "val": ["pose_0002.png"]}))
    for name, label in (("pose_0001.png", 2), ("pose_0002.png", 3)):
        Image.fromarray(np.zeros((4, 5, 3), dtype=np.uint8)).save(world / "rgb" / name)
        Image.fromarray(np.full((4, 5), label, dtype=np.uint8)).save(world / "mask" / name)
    samples = discover_gazebo_sim_samples(tmp_path / "gazebo_sim", "train", worlds=["forest"])
    assert len(samples) == 1
    assert samples[0].sample_id == "gazebo_sim/forest/pose_0001"
    ds = OffroadSegmentationDataset(tmp_path, dataset_name="gazebo_sim", split="train", transforms=None, gazebo_worlds=["forest"])
    weights = _class_weights(ds, torch.device("cpu"))
    assert weights.shape == (7,)
    assert torch.isfinite(weights).all()


def test_training_augmentation_pipeline_covers_sim_conditions() -> None:
    from offroad_ml.datasets.offroad_dataset import build_train_transforms

    transform_names = {type(transform).__name__ for transform in build_train_transforms((384, 512)).transforms}
    assert "RandomBrightnessContrast" in transform_names
    assert "RandomShadow" in transform_names
    assert "OneOf" in transform_names  # motion or Gaussian blur
