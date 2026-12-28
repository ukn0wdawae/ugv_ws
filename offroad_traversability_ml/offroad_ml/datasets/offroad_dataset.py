"""PyTorch Dataset loaders, augmentations, and class-frequency utilities.

Supports four dataset modes under the unified 7-class traversability taxonomy:
  - ``rugd``: Official Wigness et al. (IROS 2019, Table I) sequence-disjoint splits.
  - ``rellis3d``: Official ``Rellis_3D_image_split`` contiguous-segment splits
    (zero frame overlap) or optional ``sequence_disjoint`` holdout splits.
  - ``gazebo_sim``: 1:1 aligned synthetic pairs from ``collect_gazebo_pairs.py``
    using spatially disjoint X-band splits.
  - ``combined``: Multi-domain dataset combining any subset of the above with
    optional per-source repeat factors for domain balancing.
"""

from __future__ import annotations

import inspect
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple, Union

import albumentations as A
import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from offroad_ml.taxonomy import (
    IGNORE_INDEX,
    NUM_CLASSES,
    rellis3d_id_to_unified,
    rugd_rgb_to_unified,
)

IMAGENET_MEAN: Tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: Tuple[float, float, float] = (0.229, 0.224, 0.225)

# Official RUGD sequence splits from Wigness et al., IROS 2019, Table I.
# Zero sequence overlap across train, val, and test.
RUGD_OFFICIAL_SPLITS: Dict[str, Tuple[str, ...]] = {
    "train": (
        "park-2",
        "trail",
        "trail-3",
        "trail-4",
        "trail-6",
        "trail-9",
        "trail-10",
        "trail-11",
        "trail-12",
        "trail-14",
        "trail-15",
        "village",
    ),
    "val": (
        "park-8",
        "trail-5",
    ),
    "test": (
        "creek",
        "park-1",
        "trail-7",
        "trail-13",
    ),
}

# Optional strict sequence-disjoint split for RELLIS-3D (alternative to official .lst blocks).
RELLIS3D_SEQUENCE_SPLITS: Dict[str, Tuple[str, ...]] = {
    "train": ("00000", "00002", "00004"),
    "val": ("00003",),
    "test": ("00001",),
}


@dataclass(frozen=True)
class SegmentationSample:
    """Single (RGB image, annotation mask) sample descriptor."""

    image_path: Path
    mask_path: Path
    source: str       # "rugd", "rellis3d", or "gazebo_sim"
    sequence: str     # e.g. "park-2", "00000", "forest"
    sample_id: str    # unique canonical identifier "<source>/<sequence>/<stem>"


def _make_random_resized_crop(height: int, width: int) -> A.BasicTransform:
    """Construct Albumentations RandomResizedCrop cleanly across v1.x and v2.x."""
    sig = inspect.signature(A.RandomResizedCrop.__init__)
    if "size" in sig.parameters:
        return A.RandomResizedCrop(
            size=(height, width),
            scale=(0.55, 1.0),
            ratio=(0.85, 1.25),
            interpolation=cv2.INTER_LINEAR,
            mask_interpolation=cv2.INTER_NEAREST,
            p=1.0,
        )
    return A.RandomResizedCrop(
        height=height,
        width=width,
        scale=(0.55, 1.0),
        ratio=(0.85, 1.25),
        interpolation=cv2.INTER_LINEAR,
        p=1.0,
    )


def _make_resize(height: int, width: int) -> A.BasicTransform:
    sig = inspect.signature(A.Resize.__init__)
    kwargs = dict(height=height, width=width, interpolation=cv2.INTER_LINEAR)
    if "mask_interpolation" in sig.parameters:
        kwargs["mask_interpolation"] = cv2.INTER_NEAREST
    return A.Resize(**kwargs)


def _make_random_shadow() -> A.BasicTransform:
    sig = inspect.signature(A.RandomShadow.__init__)
    if "shadow_dimension" in sig.parameters:
        return A.RandomShadow(
            shadow_roi=(0.0, 0.35, 1.0, 1.0),
            num_shadows_limit=(1, 2) if "num_shadows_limit" in sig.parameters else None,
            shadow_dimension=5,
            p=0.35,
        ) if "num_shadows_limit" in sig.parameters else A.RandomShadow(
            shadow_roi=(0.0, 0.35, 1.0, 1.0),
            num_shadows_lower=1,
            num_shadows_upper=2,
            shadow_dimension=5,
            p=0.35,
        )
    return A.RandomShadow(p=0.35)


def build_train_transforms(
    image_size: Tuple[int, int] = (512, 512),
    *,
    normalize: bool = True,
) -> A.Compose:
    """Outdoor off-road training augmentations via Albumentations."""
    h, w = int(image_size[0]), int(image_size[1])
    ops: List[A.BasicTransform] = [
        _make_random_resized_crop(h, w),
        A.HorizontalFlip(p=0.5),
        A.RandomBrightnessContrast(brightness_limit=0.25, contrast_limit=0.25, p=0.6),
        A.HueSaturationValue(hue_shift_limit=12, sat_shift_limit=25, val_shift_limit=20, p=0.5),
        _make_random_shadow(),
        A.OneOf(
            [
                A.MotionBlur(blur_limit=(3, 7), p=1.0),
                A.GaussianBlur(blur_limit=(3, 5), p=1.0),
            ],
            p=0.25,
        ),
    ]
    if normalize:
        ops.append(A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD))
    return A.Compose(ops)


def build_eval_transforms(
    image_size: Tuple[int, int] = (512, 512),
    *,
    normalize: bool = True,
) -> A.Compose:
    """Deterministic validation/test resize + normalization pipeline."""
    h, w = int(image_size[0]), int(image_size[1])
    ops: List[A.BasicTransform] = [_make_resize(h, w)]
    if normalize:
        ops.append(A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD))
    return A.Compose(ops)


def discover_rugd_samples(rugd_root: Path, split: str) -> List[SegmentationSample]:
    """Discover matched RUGD (RGB, RGB-annotation) pairs for ``split``."""
    if split not in RUGD_OFFICIAL_SPLITS:
        raise ValueError(f"Invalid RUGD split '{split}'. Expected one of {sorted(RUGD_OFFICIAL_SPLITS)}")
    frames_root = rugd_root / "RUGD_frames-with-annotations"
    ann_root = rugd_root / "RUGD_annotations"
    if not frames_root.is_dir() or not ann_root.is_dir():
        raise FileNotFoundError(
            f"RUGD directories not found under {rugd_root} "
            "(expected RUGD_frames-with-annotations/ and RUGD_annotations/)."
        )

    samples: List[SegmentationSample] = []
    for seq in RUGD_OFFICIAL_SPLITS[split]:
        ann_seq_dir = ann_root / seq
        img_seq_dir = frames_root / seq
        if not ann_seq_dir.is_dir() or not img_seq_dir.is_dir():
            continue
        for mask_path in sorted(ann_seq_dir.glob("*.png")):
            img_path = img_seq_dir / mask_path.name
            if not img_path.is_file():
                continue
            samples.append(
                SegmentationSample(
                    image_path=img_path,
                    mask_path=mask_path,
                    source="rugd",
                    sequence=seq,
                    sample_id=f"rugd/{seq}/{mask_path.stem}",
                )
            )
    return samples


def discover_rellis3d_samples(
    rellis_root: Path,
    split: str,
    *,
    split_mode: str = "official",
) -> List[SegmentationSample]:
    """Discover matched RELLIS-3D 2D RGB + label-ID pairs for ``split``."""
    if split not in ("train", "val", "test"):
        raise ValueError(f"Invalid RELLIS-3D split '{split}'. Expected train/val/test.")
    data_dir = rellis_root / "Rellis-3D" if (rellis_root / "Rellis-3D").is_dir() else rellis_root

    samples: List[SegmentationSample] = []
    if split_mode == "official":
        lst_path = rellis_root / f"{split}.lst"
        if not lst_path.is_file():
            lst_path = data_dir / f"{split}.lst"
        if not lst_path.is_file():
            raise FileNotFoundError(
                f"RELLIS-3D split list '{split}.lst' not found under {rellis_root}"
            )
        for line in lst_path.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split()
            if len(parts) < 2:
                continue
            img_path = data_dir / parts[0]
            mask_path = data_dir / parts[1]
            if not img_path.is_file() or not mask_path.is_file():
                continue
            seq = parts[0].split("/")[0]
            samples.append(
                SegmentationSample(
                    image_path=img_path,
                    mask_path=mask_path,
                    source="rellis3d",
                    sequence=seq,
                    sample_id=f"rellis3d/{seq}/{img_path.stem}",
                )
            )
        return samples

    if split_mode == "sequence_disjoint":
        for seq in RELLIS3D_SEQUENCE_SPLITS[split]:
            img_dir = data_dir / seq / "pylon_camera_node"
            lbl_dir = data_dir / seq / "pylon_camera_node_label_id"
            if not img_dir.is_dir() or not lbl_dir.is_dir():
                continue
            for lbl_path in sorted(lbl_dir.glob("*.png")):
                img_path = img_dir / f"{lbl_path.stem}.jpg"
                if not img_path.is_file():
                    continue
                samples.append(
                    SegmentationSample(
                        image_path=img_path,
                        mask_path=lbl_path,
                        source="rellis3d",
                        sequence=seq,
                        sample_id=f"rellis3d/{seq}/{lbl_path.stem}",
                    )
                )
        return samples

    raise ValueError(f"Unknown RELLIS-3D split_mode '{split_mode}'. Expected 'official' or 'sequence_disjoint'.")


def discover_gazebo_sim_samples(
    gazebo_root: Path,
    split: str,
    *,
    worlds: Optional[Sequence[str]] = None,
) -> List[SegmentationSample]:
    """Discover paired synthetic Gazebo (RGB, unified-mask) samples for ``split``."""
    if split not in ("train", "val", "test"):
        raise ValueError(f"Invalid gazebo_sim split '{split}'. Expected train/val/test.")
    if not gazebo_root.is_dir():
        raise FileNotFoundError(f"gazebo_sim directory not found at {gazebo_root}")

    world_dirs = (
        [gazebo_root / w for w in worlds]
        if worlds is not None
        else sorted(p for p in gazebo_root.iterdir() if p.is_dir())
    )
    samples: List[SegmentationSample] = []
    for wdir in world_dirs:
        splits_file = wdir / "splits.json"
        rgb_dir = wdir / "rgb"
        mask_dir = wdir / "mask"
        if not (splits_file.is_file() and rgb_dir.is_dir() and mask_dir.is_dir()):
            continue
        split_map = json.loads(splits_file.read_text(encoding="utf-8"))
        for fname in sorted(split_map.get(split, [])):
            img_p = rgb_dir / fname
            msk_p = mask_dir / fname
            if not (img_p.is_file() and msk_p.is_file()):
                continue
            samples.append(
                SegmentationSample(
                    image_path=img_p,
                    mask_path=msk_p,
                    source="gazebo_sim",
                    sequence=wdir.name,
                    sample_id=f"gazebo_sim/{wdir.name}/{Path(fname).stem}",
                )
            )
    return samples


class OffroadSegmentationDataset(Dataset):
    """Unified 7-class PyTorch Dataset for RUGD, RELLIS-3D, Gazebo Sim, or combined."""

    def __init__(
        self,
        data_root: Union[str, Path],
        *,
        dataset_name: str = "combined",
        split: str = "train",
        image_size: Tuple[int, int] = (512, 512),
        transforms: Optional[A.Compose] = None,
        sources: Sequence[str] = ("rugd", "rellis3d", "gazebo_sim"),
        source_repeats: Optional[Mapping[str, int]] = None,
        rellis_split_mode: str = "official",
        gazebo_worlds: Optional[Sequence[str]] = None,
        allow_missing_sources: bool = True,
        cache_rugd_unified_masks: bool = False,
        return_meta: bool = False,
    ) -> None:
        super().__init__()
        self.data_root = Path(data_root)
        self.dataset_name = dataset_name.lower()
        self.split = split.lower()
        self.image_size = (int(image_size[0]), int(image_size[1]))
        self.cache_rugd_unified_masks = cache_rugd_unified_masks
        self.return_meta = return_meta
        self.transforms = (
            transforms
            if transforms is not None
            else (
                build_train_transforms(self.image_size)
                if self.split == "train"
                else build_eval_transforms(self.image_size)
            )
        )

        if self.dataset_name in ("rugd", "rellis3d", "gazebo_sim"):
            active_sources = (self.dataset_name,)
            allow_missing = False
        elif self.dataset_name == "combined":
            active_sources = tuple(s.lower() for s in sources)
            allow_missing = allow_missing_sources
        else:
            raise ValueError(
                f"Unknown dataset_name '{dataset_name}'. Expected rugd, rellis3d, gazebo_sim, or combined."
            )

        repeats = dict(source_repeats or {})
        self.samples: List[SegmentationSample] = []
        self.source_counts: Dict[str, int] = {}

        for src in active_sources:
            try:
                if src == "rugd":
                    found = discover_rugd_samples(self.data_root / "rugd", self.split)
                elif src == "rellis3d":
                    found = discover_rellis3d_samples(
                        self.data_root / "rellis3d", self.split, split_mode=rellis_split_mode
                    )
                elif src == "gazebo_sim":
                    found = discover_gazebo_sim_samples(
                        self.data_root / "gazebo_sim", self.split, worlds=gazebo_worlds
                    )
                else:
                    raise ValueError(f"Unsupported source '{src}'")
            except FileNotFoundError:
                if allow_missing:
                    self.source_counts[src] = 0
                    continue
                raise

            rep = max(1, int(repeats.get(src, 1))) if self.split == "train" else 1
            self.source_counts[src] = len(found) * rep
            for _ in range(rep):
                self.samples.extend(found)

    def __len__(self) -> int:
        return len(self.samples)

    def sample_ids(self) -> List[str]:
        """Return unique canonical sample IDs (useful for asserting zero split leakage)."""
        return [s.sample_id for s in self.samples]

    def load_raw_mask(self, sample: SegmentationSample) -> np.ndarray:
        """Load and map a sample's ground-truth mask to unified uint8 IDs ``[0..6]``."""
        if sample.source == "rugd":
            if self.cache_rugd_unified_masks:
                cache_path = (
                    self.data_root
                    / "rugd"
                    / ".unified_masks_7cls"
                    / sample.sequence
                    / sample.mask_path.name
                )
                if cache_path.is_file():
                    return np.asarray(Image.open(cache_path), dtype=np.uint8)
                rgb_mask = np.asarray(Image.open(sample.mask_path).convert("RGB"), dtype=np.uint8)
                unified = rugd_rgb_to_unified(rgb_mask)
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(unified, mode="L").save(cache_path)
                return unified
            rgb_mask = np.asarray(Image.open(sample.mask_path).convert("RGB"), dtype=np.uint8)
            return rugd_rgb_to_unified(rgb_mask)

        if sample.source == "rellis3d":
            raw_id = np.asarray(Image.open(sample.mask_path), dtype=np.uint8)
            return rellis3d_id_to_unified(raw_id)

        if sample.source == "gazebo_sim":
            mask = np.asarray(Image.open(sample.mask_path), dtype=np.uint8)
            if mask.ndim == 3:
                mask = mask[..., 0]
            return np.clip(mask, 0, NUM_CLASSES - 1).astype(np.uint8, copy=False)

        raise ValueError(f"Unknown sample source: {sample.source}")

    def __getitem__(
        self, index: int
    ) -> Union[Tuple[torch.Tensor, torch.Tensor], Dict[str, object]]:
        sample = self.samples[index]
        image = np.asarray(Image.open(sample.image_path).convert("RGB"), dtype=np.uint8)
        mask = self.load_raw_mask(sample)

        if self.transforms is not None:
            augmented = self.transforms(image=image, mask=mask)
            image = augmented["image"]
            mask = augmented["mask"]

        if image.dtype == np.uint8:
            image_t = torch.from_numpy(image).permute(2, 0, 1).float().div(255.0)
        else:
            image_t = torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1).float()
        mask_t = torch.from_numpy(np.ascontiguousarray(mask)).long()

        if self.return_meta:
            return {
                "image": image_t,
                "mask": mask_t,
                "source": sample.source,
                "sequence": sample.sequence,
                "sample_id": sample.sample_id,
            }
        return image_t, mask_t


def compute_class_pixel_frequencies(
    dataset: OffroadSegmentationDataset,
    *,
    num_classes: int = NUM_CLASSES,
    ignore_index: Optional[int] = IGNORE_INDEX,
    max_samples: Optional[int] = None,
    enet_c: float = 1.02,
) -> Dict[str, np.ndarray]:
    """Compute exact per-class pixel counts and balanced loss weights across ``dataset``.

    Reads raw native-resolution masks directly via ``dataset.load_raw_mask()`` so
    frequencies are exact (unaffected by random crops or resizing).
    """
    counts = np.zeros(num_classes, dtype=np.int64)
    samples = dataset.samples if max_samples is None else dataset.samples[:max_samples]
    for sample in samples:
        mask = dataset.load_raw_mask(sample)
        bc = np.bincount(mask.ravel(), minlength=num_classes)[:num_classes]
        counts += bc

    total_pixels = int(counts.sum())
    fractions = counts.astype(np.float64) / max(total_pixels, 1)

    # ENet bounded inverse-log weighting: w_c = 1 / ln(c + p_c)
    valid_mask = np.ones(num_classes, dtype=bool)
    if ignore_index is not None and 0 <= ignore_index < num_classes:
        valid_mask[ignore_index] = False

    valid_total = int(counts[valid_mask].sum())
    valid_freqs = np.zeros(num_classes, dtype=np.float64)
    if valid_total > 0:
        valid_freqs[valid_mask] = counts[valid_mask].astype(np.float64) / float(valid_total)

    enet_weights = np.zeros(num_classes, dtype=np.float32)
    nonzero_valid = valid_mask & (counts > 0)
    enet_weights[nonzero_valid] = (1.0 / np.log(enet_c + valid_freqs[nonzero_valid])).astype(np.float32)
    if np.any(nonzero_valid):
        # Normalize mean weight over active classes to 1.0
        enet_weights[nonzero_valid] /= float(enet_weights[nonzero_valid].mean())

    median_weights = np.zeros(num_classes, dtype=np.float32)
    if np.any(nonzero_valid):
        med = float(np.median(valid_freqs[nonzero_valid]))
        median_weights[nonzero_valid] = (med / valid_freqs[nonzero_valid]).astype(np.float32)

    return {
        "pixel_counts": counts,
        "pixel_fractions": fractions,
        "enet_weights": enet_weights,
        "median_freq_weights": median_weights,
    }
