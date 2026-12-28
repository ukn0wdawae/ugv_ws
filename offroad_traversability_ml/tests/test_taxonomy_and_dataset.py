"""Unit tests for the unified 7-class taxonomy, dataset loaders, splits, and Gazebo collector."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from offroad_ml.datasets.offroad_dataset import (
    RELLIS3D_SEQUENCE_SPLITS,
    RUGD_OFFICIAL_SPLITS,
    OffroadSegmentationDataset,
    build_eval_transforms,
    build_train_transforms,
    compute_class_pixel_frequencies,
)
from offroad_ml.sim_data.collect_gazebo_pairs import (
    WORLD_CONFIGS,
    assign_spatial_split,
    build_patched_world_xml,
    collect_world_pairs,
    generate_camera_poses,
    resolve_world_files,
)
from offroad_ml.taxonomy import (
    GAZEBO_CUSTOM_SKY_RGB,
    GAZEBO_DEFAULT_SKY_RGB,
    GAZEBO_EMISSIVE_SPECS,
    NUM_CLASSES,
    RELLIS3D_ID_TO_UNIFIED,
    RUGD_CLASS_ENTRIES,
    RUGD_RGB_TO_UNIFIED,
    TRAVERSABILITY_COSTS,
    TraversabilityClass,
    colorize_mask,
    gazebo_rgb_to_unified,
    mask_to_traversability_cost,
    rellis3d_id_to_unified,
    rugd_rgb_to_unified,
)


# ---------------------------------------------------------------------------
# 1. Taxonomy & Label Mapping Tests
# ---------------------------------------------------------------------------


def test_unified_taxonomy_costs_and_count() -> None:
    assert NUM_CLASSES == 7
    assert TRAVERSABILITY_COSTS.tolist() == [-1, 0, 12, 38, 74, 100, 100]
    mask = np.arange(NUM_CLASSES, dtype=np.uint8).reshape(1, NUM_CLASSES)
    costs = mask_to_traversability_cost(mask)
    assert costs.tolist() == [[-1, 0, 12, 38, 74, 100, 100]]
    vis = colorize_mask(mask)
    assert vis.shape == (1, NUM_CLASSES, 3)
    assert vis.dtype == np.uint8


def test_rugd_rgb_to_unified_all_25_classes_and_unknown() -> None:
    assert len(RUGD_CLASS_ENTRIES) == 25
    assert len(RUGD_RGB_TO_UNIFIED) == 25  # all RUGD RGB triplets are unique

    # Build a synthetic (1, 26, 3) RGB strip: all 25 official colors + 1 unknown color
    rgb_strip = np.zeros((1, 26, 3), dtype=np.uint8)
    expected = np.zeros((1, 26), dtype=np.uint8)
    for i, entry in enumerate(RUGD_CLASS_ENTRIES):
        rgb_strip[0, i] = entry.rgb
        expected[0, i] = entry.unified_id
    rgb_strip[0, 25] = (12, 34, 56)  # unrecognized RGB -> sky_void (0)
    expected[0, 25] = int(TraversabilityClass.SKY_VOID)

    out = rugd_rgb_to_unified(rgb_strip)
    assert out.dtype == np.uint8
    assert np.array_equal(out, expected)

    # Spot-check critical safety mappings
    assert RUGD_RGB_TO_UNIFIED[(0, 128, 255)] == TraversabilityClass.WATER_HAZARD
    assert RUGD_RGB_TO_UNIFIED[(64, 64, 64)] == TraversabilityClass.SMOOTH_TRAIL  # asphalt
    assert RUGD_RGB_TO_UNIFIED[(101, 101, 11)] == TraversabilityClass.SMOOTH_TRAIL  # concrete
    assert RUGD_RGB_TO_UNIFIED[(0, 102, 0)] == TraversabilityClass.TRAVERSABLE_GROUND  # grass
    assert RUGD_RGB_TO_UNIFIED[(255, 128, 0)] == TraversabilityClass.HIGH_RESISTANCE  # gravel
    assert RUGD_RGB_TO_UNIFIED[(0, 255, 0)] == TraversabilityClass.RIGID_OBSTACLE  # tree
    assert RUGD_RGB_TO_UNIFIED[(255, 153, 204)] == TraversabilityClass.RIGID_OBSTACLE  # bush
    assert RUGD_RGB_TO_UNIFIED[(153, 204, 255)] == TraversabilityClass.RIGID_OBSTACLE  # rock


def test_rellis3d_id_to_unified_all_ontology_ids() -> None:
    raw = np.arange(40, dtype=np.uint8).reshape(5, 8)
    out = rellis3d_id_to_unified(raw)
    assert out.shape == (5, 8)
    assert out.dtype == np.uint8
    for raw_id in range(40):
        expected = RELLIS3D_ID_TO_UNIFIED.get(raw_id, int(TraversabilityClass.SKY_VOID))
        assert int(out.ravel()[raw_id]) == expected

    # Spot-check critical RELLIS-3D distinctions (puddle/mud/rubble vs deep water)
    assert RELLIS3D_ID_TO_UNIFIED[6] == TraversabilityClass.WATER_HAZARD
    assert RELLIS3D_ID_TO_UNIFIED[31] == TraversabilityClass.HIGH_RESISTANCE  # puddle
    assert RELLIS3D_ID_TO_UNIFIED[33] == TraversabilityClass.HIGH_RESISTANCE  # mud
    assert RELLIS3D_ID_TO_UNIFIED[34] == TraversabilityClass.HIGH_RESISTANCE  # rubble
    assert RELLIS3D_ID_TO_UNIFIED[10] == TraversabilityClass.SMOOTH_TRAIL     # asphalt
    assert RELLIS3D_ID_TO_UNIFIED[23] == TraversabilityClass.SMOOTH_TRAIL     # concrete
    assert RELLIS3D_ID_TO_UNIFIED[27] == TraversabilityClass.RIGID_OBSTACLE   # barrier


def test_gazebo_emissive_to_unified_and_park_lamp_disambiguation() -> None:
    # Build RGB strip of all Gazebo emissive colors + quantization jitter (+/- 2)
    specs = GAZEBO_EMISSIVE_SPECS
    rgb = np.zeros((2, len(specs), 3), dtype=np.uint8)
    for i, spec in enumerate(specs):
        rgb[0, i] = spec.rgb_u8
        rgb[1, i] = np.clip(np.array(spec.rgb_u8, dtype=np.int32) + np.array([1, -1, 2]), 0, 255)

    # With custom cyan sky (used by collect_gazebo_pairs.py) and black_is_obstacle=True (park)
    out_park = gazebo_rgb_to_unified(
        rgb, sky_rgb=GAZEBO_CUSTOM_SKY_RGB, black_is_obstacle=True
    )
    for i, spec in enumerate(specs):
        assert int(out_park[0, i]) == spec.unified_id, f"Mismatch for {spec.name}"
        assert int(out_park[1, i]) == spec.unified_id, f"Quantization mismatch for {spec.name}"

    # With stock grey sky (178, 178, 178) and NO depth_m, grey -> sky_void;
    # WITH depth_m, finite-depth grey stays park lamp (6) while inf/far depth -> sky_void (0)!
    out_stock = gazebo_rgb_to_unified(
        rgb, sky_rgb=GAZEBO_DEFAULT_SKY_RGB, black_is_obstacle=False
    )
    grey_idx = next(i for i, s in enumerate(specs) if s.name == "park_lamp_grey")
    black_idx = next(i for i, s in enumerate(specs) if s.name == "park_garden_table_black")
    mud_idx = next(i for i, s in enumerate(specs) if s.name == "shoreline_mud")
    cable_idx = next(i for i, s in enumerate(specs) if s.name == "powerline_cables")
    assert int(out_stock[0, grey_idx]) == TraversabilityClass.SKY_VOID
    assert int(out_stock[0, black_idx]) == TraversabilityClass.SKY_VOID
    assert int(out_stock[0, mud_idx]) == TraversabilityClass.HIGH_RESISTANCE
    assert int(out_stock[0, cable_idx]) == TraversabilityClass.SKY_VOID

    # Depth-based sky disambiguation test on unmodified park_tagged.world grey pixels
    park_rgb = np.array([[[178, 178, 178], [178, 178, 178], [178, 178, 178]]], dtype=np.uint8)
    park_depth = np.array([[5.2, np.inf, 29.9]], dtype=np.float32)
    out_depth = gazebo_rgb_to_unified(
        park_rgb, depth_m=park_depth, sky_rgb=GAZEBO_DEFAULT_SKY_RGB, black_is_obstacle=True
    )
    assert out_depth.tolist() == [[int(TraversabilityClass.RIGID_OBSTACLE), 0, 0]]

    # Anti-aliased bleed pixel far from all palette colors maps safely to sky_void (0)
    bleed = np.array([[[140, 200, 140]]], dtype=np.uint8)
    assert int(gazebo_rgb_to_unified(bleed, sky_rgb=GAZEBO_CUSTOM_SKY_RGB)[0, 0]) == 0


# ---------------------------------------------------------------------------
# 2. Synthetic Fixture Dataset Loader & No-Leakage Split Tests
# ---------------------------------------------------------------------------


def _build_synthetic_datasets_root(tmp_path: Path) -> Path:
    """Create minimal valid RUGD, RELLIS-3D, and gazebo_sim fixtures for fast testing."""
    # --- RUGD fixture ---
    rugd_frames = tmp_path / "rugd" / "RUGD_frames-with-annotations"
    rugd_ann = tmp_path / "rugd" / "RUGD_annotations"
    for seq, count in (("park-2", 3), ("park-8", 2), ("creek", 2)):
        (rugd_frames / seq).mkdir(parents=True, exist_ok=True)
        (rugd_ann / seq).mkdir(parents=True, exist_ok=True)
        for idx in range(count):
            img = np.full((64, 80, 3), 120 + idx * 10, dtype=np.uint8)
            msk = np.zeros((64, 80, 3), dtype=np.uint8)
            msk[:20, :] = (0, 0, 255)      # sky -> 0
            msk[20:40, :] = (64, 64, 64)   # asphalt -> 1
            msk[40:55, :] = (0, 102, 0)    # grass -> 2
            msk[55:, :] = (0, 255, 0)      # tree -> 6
            Image.fromarray(img).save(rugd_frames / seq / f"f{idx:03d}.png")
            Image.fromarray(msk).save(rugd_ann / seq / f"f{idx:03d}.png")

    # --- RELLIS-3D fixture ---
    rellis_dir = tmp_path / "rellis3d"
    r_data = rellis_dir / "Rellis-3D"
    split_lines = {"train": [], "val": [], "test": []}
    for split_name, seq, count in (("train", "00000", 3), ("val", "00001", 2), ("test", "00002", 2)):
        img_d = r_data / seq / "pylon_camera_node"
        lbl_d = r_data / seq / "pylon_camera_node_label_id"
        img_d.mkdir(parents=True, exist_ok=True)
        lbl_d.mkdir(parents=True, exist_ok=True)
        for idx in range(count):
            stem = f"frame{idx:06d}"
            img = np.full((64, 80, 3), 80 + idx * 15, dtype=np.uint8)
            lbl = np.zeros((64, 80), dtype=np.uint8)
            lbl[:16, :] = 7   # sky -> 0
            lbl[16:32, :] = 3  # grass -> 2
            lbl[32:48, :] = 33  # mud -> 4
            lbl[48:, :] = 6   # water -> 5
            Image.fromarray(img).save(img_d / f"{stem}.jpg")
            Image.fromarray(lbl, mode="L").save(lbl_d / f"{stem}.png")
            split_lines[split_name].append(
                f"{seq}/pylon_camera_node/{stem}.jpg {seq}/pylon_camera_node_label_id/{stem}.png"
            )
    for split_name, lines in split_lines.items():
        (rellis_dir / f"{split_name}.lst").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # --- gazebo_sim fixture ---
    gz_world = tmp_path / "gazebo_sim" / "forest"
    (gz_world / "rgb").mkdir(parents=True, exist_ok=True)
    (gz_world / "mask").mkdir(parents=True, exist_ok=True)
    gz_splits = {"train": [], "val": [], "test": []}
    for idx, sp in enumerate(("train", "train", "val", "test")):
        fname = f"pose_{idx:04d}.png"
        img = np.full((64, 80, 3), 90 + idx * 10, dtype=np.uint8)
        msk = np.full((64, 80), int(TraversabilityClass.COMPLIANT_VEGETATION), dtype=np.uint8)
        msk[:16, :] = int(TraversabilityClass.SKY_VOID)
        msk[48:, :] = int(TraversabilityClass.SMOOTH_TRAIL)
        Image.fromarray(img).save(gz_world / "rgb" / fname)
        Image.fromarray(msk, mode="L").save(gz_world / "mask" / fname)
        gz_splits[sp].append(fname)
    (gz_world / "splits.json").write_text(json.dumps(gz_splits), encoding="utf-8")

    return tmp_path


def test_official_sequence_splits_are_strictly_disjoint() -> None:
    rugd_tr, rugd_va, rugd_te = (set(RUGD_OFFICIAL_SPLITS[k]) for k in ("train", "val", "test"))
    assert len(rugd_tr & rugd_va) == 0
    assert len(rugd_tr & rugd_te) == 0
    assert len(rugd_va & rugd_te) == 0
    assert len(rugd_tr | rugd_va | rugd_te) == 18

    rel_tr, rel_va, rel_te = (set(RELLIS3D_SEQUENCE_SPLITS[k]) for k in ("train", "val", "test"))
    assert len(rel_tr & rel_va) == 0
    assert len(rel_tr & rel_te) == 0
    assert len(rel_va & rel_te) == 0


def test_dataset_loading_shapes_dtypes_and_zero_leakage(tmp_path: Path) -> None:
    root = _build_synthetic_datasets_root(tmp_path)

    for ds_name in ("rugd", "rellis3d", "gazebo_sim", "combined"):
        train_ds = OffroadSegmentationDataset(
            root,
            dataset_name=ds_name,
            split="train",
            image_size=(96, 128),
            transforms=build_train_transforms((96, 128)),
        )
        val_ds = OffroadSegmentationDataset(
            root,
            dataset_name=ds_name,
            split="val",
            image_size=(96, 128),
            transforms=build_eval_transforms((96, 128)),
        )
        test_ds = OffroadSegmentationDataset(
            root,
            dataset_name=ds_name,
            split="test",
            image_size=(96, 128),
            transforms=build_eval_transforms((96, 128)),
        )

        assert len(train_ds) > 0 and len(val_ds) > 0 and len(test_ds) > 0

        # Zero sample leakage across splits
        tr_ids, va_ids, te_ids = set(train_ds.sample_ids()), set(val_ds.sample_ids()), set(test_ds.sample_ids())
        assert tr_ids.isdisjoint(va_ids)
        assert tr_ids.isdisjoint(te_ids)
        assert va_ids.isdisjoint(te_ids)

        img, mask = train_ds[0]
        assert isinstance(img, torch.Tensor) and img.dtype == torch.float32
        assert isinstance(mask, torch.Tensor) and mask.dtype == torch.int64
        assert tuple(img.shape) == (3, 96, 128)
        assert tuple(mask.shape) == (96, 128)
        assert int(mask.min()) >= 0 and int(mask.max()) < NUM_CLASSES


def test_compute_class_pixel_frequencies(tmp_path: Path) -> None:
    root = _build_synthetic_datasets_root(tmp_path)
    ds = OffroadSegmentationDataset(root, dataset_name="combined", split="train")
    stats = compute_class_pixel_frequencies(ds)
    assert stats["pixel_counts"].shape == (NUM_CLASSES,)
    assert stats["pixel_counts"].sum() == len(ds) * 64 * 80
    assert np.isclose(stats["pixel_fractions"].sum(), 1.0)
    # All 7 classes appear across our synthetic RUGD + RELLIS-3D + gazebo_sim fixtures
    assert np.all(stats["pixel_counts"] > 0)
    assert stats["enet_weights"][0] == 0.0  # ignore_index=0 zeroed
    assert np.all(stats["enet_weights"][1:] > 0.0)


# ---------------------------------------------------------------------------
# 3. Gazebo Pair Collector Offline Dry-Run Tests
# ---------------------------------------------------------------------------


def test_gazebo_collector_dry_run_and_xml_patching(tmp_path: Path) -> None:
    ws_root = Path(__file__).resolve().parents[2]
    worlds_dir = ws_root / "src" / "ugv_main" / "ugv_gazebo" / "worlds"
    if not worlds_dir.is_dir():
        pytest.skip("Gazebo worlds directory not present in workspace")

    for world in ("forest", "hill", "park", "lake"):
        rgb_w, tag_w = resolve_world_files(ws_root, world)
        assert rgb_w.is_file() and tag_w.is_file()
        if world == "lake":
            assert rgb_w.name == "lake_coqui_survey.world"
            assert tag_w.name == "lake_tagged_survey.world"

        poses = generate_camera_poses(ws_root, world, num_poses=20, seed=123)
        assert len(poses) == 20
        # Verify spatial split assignment matches pose X coordinates
        cfg = WORLD_CONFIGS[world]
        for p in poses:
            assert p.split == assign_spatial_split(p.x, p.y, cfg.bounds_xy)

        tagged_xml = build_patched_world_xml(tag_w, is_tagged=True, width=320, height=240)
        assert "libgazebo_ros_state.so" in tagged_xml
        assert "semantic_cam_rig" in tagged_xml
        assert "<min_depth>0.05</min_depth>" in tagged_xml
        if world == "hill":
            assert "<name>vrc/camino</name>" in rgb_w.read_text()
            assert "<emissive>0.298 0.2235 0.188 1</emissive>" in tagged_xml
        assert "<background>0.0000 1.0000 1.0000 1</background>" in tagged_xml

    res = collect_world_pairs(ws_root, tmp_path / "gazebo_sim", "forest", num_poses=12, dry_run=True)
    assert res["num_poses"] == 12
    assert (tmp_path / "gazebo_sim" / "forest" / "poses.json").is_file()
    assert (tmp_path / "gazebo_sim" / "forest" / "splits.json").is_file()


# ---------------------------------------------------------------------------
# 4. Real Downloaded Datasets Verification (runs when datasets/ is populated)
# ---------------------------------------------------------------------------


def test_real_downloaded_rugd_and_rellis3d_if_present() -> None:
    ws_root = Path(__file__).resolve().parents[2]
    data_root = ws_root / "datasets"

    rugd_ann = data_root / "rugd" / "RUGD_annotations"
    rugd_frm = data_root / "rugd" / "RUGD_frames-with-annotations"
    if rugd_ann.is_dir() and rugd_frm.is_dir():
        tr = OffroadSegmentationDataset(data_root, dataset_name="rugd", split="train", image_size=(256, 256))
        va = OffroadSegmentationDataset(data_root, dataset_name="rugd", split="val", image_size=(256, 256))
        te = OffroadSegmentationDataset(data_root, dataset_name="rugd", split="test", image_size=(256, 256))
        assert len(tr) > 4000 and len(va) == 733 and len(te) > 1500
        assert set(tr.sample_ids()).isdisjoint(set(va.sample_ids()))
        assert set(tr.sample_ids()).isdisjoint(set(te.sample_ids()))
        img, mask = va[0]
        assert tuple(img.shape) == (3, 256, 256)
        assert tuple(mask.shape) == (256, 256)

    rellis_dir = data_root / "rellis3d"
    if (rellis_dir / "train.lst").is_file() and (rellis_dir / "Rellis-3D" / "00000" / "pylon_camera_node").is_dir():
        tr = OffroadSegmentationDataset(data_root, dataset_name="rellis3d", split="train", image_size=(256, 256))
        va = OffroadSegmentationDataset(data_root, dataset_name="rellis3d", split="val", image_size=(256, 256))
        te = OffroadSegmentationDataset(data_root, dataset_name="rellis3d", split="test", image_size=(256, 256))
        assert len(tr) == 3302 and len(va) == 983 and len(te) == 1672
        assert set(tr.sample_ids()).isdisjoint(set(va.sample_ids()))
        assert set(tr.sample_ids()).isdisjoint(set(te.sample_ids()))
        img, mask = va[0]
        assert tuple(img.shape) == (3, 256, 256)
        assert tuple(mask.shape) == (256, 256)


def test_capture_decodes_only_classes_present_in_the_world(tmp_path: Path) -> None:
    from offroad_ml.sim_data.collect_gazebo_pairs import write_masks

    # Emissive color blending can produce an orange edge on a Hill obstacle.
    # Lake uses that same orange as an actual mud label.
    rgb = np.array([[(255, 127, 0), (0, 255, 0), (76, 57, 48), (0, 255, 255)]], dtype=np.uint8)
    path = tmp_path / "frame.png"
    Image.fromarray(rgb).save(path)
    vis = tmp_path / "vis"
    vis.mkdir()
    for world, expected in (("hill", [0, 2, 1, 0]), ("lake", [4, 2, 0, 0])):
        masks = tmp_path / world
        masks.mkdir()
        write_masks(world, [path], masks, vis)
        assert np.asarray(Image.open(masks / path.name)).tolist() == [expected]
