"""Synthetic CPU coverage for the Gazebo simulation evaluator."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

from offroad_ml.sim_data import evaluate_sim


class _ConstantModel(nn.Module):
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        logits = torch.zeros((images.shape[0], 7, *images.shape[-2:]), device=images.device)
        logits[:, 1] = 1.0
        return logits


class _FakeDataset:
    def __init__(self, root: Path, **kwargs: object) -> None:
        self.samples = []
        self.images = []
        self.masks = []
        for world in evaluate_sim.WORLDS:
            image_path = root / f"{world}.png"
            Image.fromarray(np.full((8, 8, 3), 80, dtype=np.uint8)).save(image_path)
            self.samples.append(SimpleNamespace(sequence=world, image_path=image_path, sample_id=f"gazebo_sim/{world}/0"))
            image = torch.zeros((3, 8, 8), dtype=torch.float32)
            mask = torch.ones((8, 8), dtype=torch.long)
            mask[:2] = 4
            mask[2:4] = 5
            self.images.append(image)
            self.masks.append(mask)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.images[index], self.masks[index]

    def load_raw_mask(self, sample: object) -> np.ndarray:
        index = self.samples.index(sample)
        return self.masks[index].numpy()


class _FakeTensorRT:
    def __init__(self, engine: Path, input_size: tuple[int, int]) -> None:
        self.closed = False

    def predict_logits(self, images: np.ndarray) -> np.ndarray:
        logits = np.zeros((images.shape[0], 7, *images.shape[-2:]), dtype=np.float32)
        logits[:, 1] = 1.0
        return logits

    def close(self) -> None:
        self.closed = True


def test_full_eval_cpu_mock_backends(tmp_path: Path, monkeypatch) -> None:
    checkpoint = tmp_path / "model.pth"
    engine = tmp_path / "model.engine"
    checkpoint.touch()
    engine.touch()
    monkeypatch.setattr(evaluate_sim, "load_model_from_checkpoint", lambda *args, **kwargs: (_ConstantModel(), {"img_size": [8, 8]}))
    monkeypatch.setattr(evaluate_sim, "OffroadSegmentationDataset", _FakeDataset)
    monkeypatch.setattr(evaluate_sim, "build_eval_transforms", lambda size: object())
    monkeypatch.setattr(evaluate_sim, "TensorRTSegmenter", _FakeTensorRT)

    output = tmp_path / "reports"
    result = evaluate_sim.full_eval(tmp_path / "gazebo_sim", output, checkpoint, engine, "cpu")

    assert result["num_val_images"] == 4
    assert result["parity"]["pixel_disagreement_rate"] == 0.0
    assert set(result["worlds"]["tensorrt_fp16"]) == set(evaluate_sim.WORLDS)
    metrics = result["models"]["tensorrt_fp16"]
    assert "latency_ms_per_image_mean" in metrics
    assert "latency_ms_per_image_p95" in metrics
    assert (output / "sim_eval_metrics.json").is_file()
    assert (output / "sim_adaptation_report.md").is_file()
    assert (output / "sim_4world_qualitative.png").is_file()
    report = (output / "sim_adaptation_report.md").read_text()
    assert "| tensorrt_fp16 | lake |" in report
