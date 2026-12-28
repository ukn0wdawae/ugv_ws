"""Unified 7-class off-road traversability taxonomy and dataset label mappings.

This module maps pixel-level semantic annotations from three heterogeneous
off-road perception domains into a single 7-class traversability ontology:

  0: sky_void              (cost = -1,  non-ground / ignore index)
  1: smooth_trail          (cost =  0,  asphalt, concrete, packed dirt road, bridge)
  2: traversable_ground    (cost = 12,  dirt, short grass, mulch, lawn)
  3: compliant_vegetation  (cost = 38,  tall grass / pliable weeds; relaxes step_lethal)
  4: high_resistance       (cost = 74,  mud, puddle, gravel, sand, rubble, rock-bed)
  5: water_hazard          (cost = 100, deep water, lake — lethal)
  6: rigid_obstacle        (cost = 100, tree, bush, rock, log, fence, bench, pole — lethal)

Verified against primary dataset artifacts:
- RUGD: ``RUGD_annotations/RUGD_annotation-colormap.txt`` (25 entries, IDs 0..24)
- RELLIS-3D: ``Rellis_3D_ontology/ontology.yaml`` & ``ontology.csv`` (IDs 0..34)
- Gazebo NEGS-UGV worlds: ``forest_tagged.world``, ``hill_tagged.world``,
  ``park_tagged.world``, and ``lake_tagged.world`` emissive RGB materials.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from typing import Dict, Mapping, Sequence, Tuple

import numpy as np

RGB = Tuple[int, int, int]


class TraversabilityClass(IntEnum):
    """Unified 7-class off-road traversability ontology."""

    SKY_VOID = 0
    SMOOTH_TRAIL = 1
    TRAVERSABLE_GROUND = 2
    COMPLIANT_VEGETATION = 3
    HIGH_RESISTANCE = 4
    WATER_HAZARD = 5
    RIGID_OBSTACLE = 6


@dataclass(frozen=True)
class ClassSpec:
    """Metadata for a single unified traversability class."""

    id: int
    name: str
    cost: int
    rgb: RGB
    is_lethal: bool = False
    relaxes_step_lethal: bool = False
    description: str = ""


UNIFIED_CLASS_SPECS: Tuple[ClassSpec, ...] = (
    ClassSpec(
        id=int(TraversabilityClass.SKY_VOID),
        name="sky_void",
        cost=-1,
        rgb=(70, 130, 180),
        is_lethal=False,
        relaxes_step_lethal=False,
        description="Sky, void, or unlabeled non-ground pixels (ignore in costmap projection).",
    ),
    ClassSpec(
        id=int(TraversabilityClass.SMOOTH_TRAIL),
        name="smooth_trail",
        cost=0,
        rgb=(210, 180, 140),
        is_lethal=False,
        relaxes_step_lethal=False,
        description="Asphalt, concrete, footbridge, packed dirt road (camino), park walkways.",
    ),
    ClassSpec(
        id=int(TraversabilityClass.TRAVERSABLE_GROUND),
        name="traversable_ground",
        cost=12,
        rgb=(102, 187, 106),
        is_lethal=False,
        relaxes_step_lethal=False,
        description="Dirt, short grass, mulch, lawn, open ground.",
    ),
    ClassSpec(
        id=int(TraversabilityClass.COMPLIANT_VEGETATION),
        name="compliant_vegetation",
        cost=38,
        rgb=(174, 213, 129),
        is_lethal=False,
        relaxes_step_lethal=True,
        description="Tall grass (altaniv) and pliable weeds; relaxes LiDAR step_lethal threshold.",
    ),
    ClassSpec(
        id=int(TraversabilityClass.HIGH_RESISTANCE),
        name="high_resistance",
        cost=74,
        rgb=(255, 167, 38),
        is_lethal=False,
        relaxes_step_lethal=False,
        description="Mud, puddle, gravel, sand, rubble, rock-bed, loose scree.",
    ),
    ClassSpec(
        id=int(TraversabilityClass.WATER_HAZARD),
        name="water_hazard",
        cost=100,
        rgb=(30, 136, 229),
        is_lethal=True,
        relaxes_step_lethal=False,
        description="Deep water, river, creek, lake (lago) — lethal hazard.",
    ),
    ClassSpec(
        id=int(TraversabilityClass.RIGID_OBSTACLE),
        name="rigid_obstacle",
        cost=100,
        rgb=(229, 57, 53),
        is_lethal=True,
        relaxes_step_lethal=False,
        description="Tree, bush, rock, log, fence, bench, building, pole, barrier, vehicle, person.",
    ),
)

NUM_CLASSES: int = len(UNIFIED_CLASS_SPECS)
IGNORE_INDEX: int = int(TraversabilityClass.SKY_VOID)
CLASS_NAMES: Tuple[str, ...] = tuple(spec.name for spec in UNIFIED_CLASS_SPECS)
TRAVERSABILITY_COSTS: np.ndarray = np.array([spec.cost for spec in UNIFIED_CLASS_SPECS], dtype=np.int32)
LETHAL_CLASS_MASK: np.ndarray = np.array([spec.is_lethal for spec in UNIFIED_CLASS_SPECS], dtype=bool)
RELAXES_STEP_LETHAL_MASK: np.ndarray = np.array(
    [spec.relaxes_step_lethal for spec in UNIFIED_CLASS_SPECS], dtype=bool
)
UNIFIED_PALETTE_RGB: np.ndarray = np.array([spec.rgb for spec in UNIFIED_CLASS_SPECS], dtype=np.uint8)


# =============================================================================
# 1. RUGD Mapping (verified against RUGD_annotations/RUGD_annotation-colormap.txt)
# =============================================================================

@dataclass(frozen=True)
class RUGDClassEntry:
    rugd_id: int
    name: str
    rgb: RGB
    unified_id: int


RUGD_CLASS_ENTRIES: Tuple[RUGDClassEntry, ...] = (
    RUGDClassEntry(0, "void", (0, 0, 0), int(TraversabilityClass.SKY_VOID)),
    RUGDClassEntry(1, "dirt", (108, 64, 20), int(TraversabilityClass.TRAVERSABLE_GROUND)),
    RUGDClassEntry(2, "sand", (255, 229, 204), int(TraversabilityClass.HIGH_RESISTANCE)),
    RUGDClassEntry(3, "grass", (0, 102, 0), int(TraversabilityClass.TRAVERSABLE_GROUND)),
    RUGDClassEntry(4, "tree", (0, 255, 0), int(TraversabilityClass.RIGID_OBSTACLE)),
    RUGDClassEntry(5, "pole", (0, 153, 153), int(TraversabilityClass.RIGID_OBSTACLE)),
    RUGDClassEntry(6, "water", (0, 128, 255), int(TraversabilityClass.WATER_HAZARD)),
    RUGDClassEntry(7, "sky", (0, 0, 255), int(TraversabilityClass.SKY_VOID)),
    RUGDClassEntry(8, "vehicle", (255, 255, 0), int(TraversabilityClass.RIGID_OBSTACLE)),
    RUGDClassEntry(9, "container/generic-object", (255, 0, 127), int(TraversabilityClass.RIGID_OBSTACLE)),
    RUGDClassEntry(10, "asphalt", (64, 64, 64), int(TraversabilityClass.SMOOTH_TRAIL)),
    RUGDClassEntry(11, "gravel", (255, 128, 0), int(TraversabilityClass.HIGH_RESISTANCE)),
    RUGDClassEntry(12, "building", (255, 0, 0), int(TraversabilityClass.RIGID_OBSTACLE)),
    RUGDClassEntry(13, "mulch", (153, 76, 0), int(TraversabilityClass.TRAVERSABLE_GROUND)),
    RUGDClassEntry(14, "rock-bed", (102, 102, 0), int(TraversabilityClass.HIGH_RESISTANCE)),
    RUGDClassEntry(15, "log", (102, 0, 0), int(TraversabilityClass.RIGID_OBSTACLE)),
    RUGDClassEntry(16, "bicycle", (0, 255, 128), int(TraversabilityClass.RIGID_OBSTACLE)),
    RUGDClassEntry(17, "person", (204, 153, 255), int(TraversabilityClass.RIGID_OBSTACLE)),
    RUGDClassEntry(18, "fence", (102, 0, 204), int(TraversabilityClass.RIGID_OBSTACLE)),
    RUGDClassEntry(19, "bush", (255, 153, 204), int(TraversabilityClass.RIGID_OBSTACLE)),
    RUGDClassEntry(20, "sign", (0, 102, 102), int(TraversabilityClass.RIGID_OBSTACLE)),
    RUGDClassEntry(21, "rock", (153, 204, 255), int(TraversabilityClass.RIGID_OBSTACLE)),
    RUGDClassEntry(22, "bridge", (102, 255, 255), int(TraversabilityClass.SMOOTH_TRAIL)),
    RUGDClassEntry(23, "concrete", (101, 101, 11), int(TraversabilityClass.SMOOTH_TRAIL)),
    RUGDClassEntry(24, "picnic-table", (114, 85, 47), int(TraversabilityClass.RIGID_OBSTACLE)),
)

RUGD_RGB_TO_UNIFIED: Dict[RGB, int] = {e.rgb: e.unified_id for e in RUGD_CLASS_ENTRIES}
RUGD_ID_TO_UNIFIED: Dict[int, int] = {e.rugd_id: e.unified_id for e in RUGD_CLASS_ENTRIES}


def _pack_rgb(rgb: RGB) -> int:
    return (int(rgb[0]) << 16) | (int(rgb[1]) << 8) | int(rgb[2])


_RUGD_PACKED_PAIRS = sorted((_pack_rgb(e.rgb), e.unified_id) for e in RUGD_CLASS_ENTRIES)
_RUGD_SORTED_KEYS = np.array([k for k, _ in _RUGD_PACKED_PAIRS], dtype=np.int32)
_RUGD_SORTED_VALS = np.array([v for _, v in _RUGD_PACKED_PAIRS], dtype=np.uint8)


def rugd_rgb_to_unified(rgb_mask: np.ndarray) -> np.ndarray:
    """Convert a RUGD RGB annotation mask ``(H, W, 3)`` uint8 to unified 7-class IDs.

    Any unrecognized RGB triplet safely maps to ``0`` (``sky_void``).
    """
    if rgb_mask.ndim != 3 or rgb_mask.shape[2] != 3:
        raise ValueError(f"Expected (H, W, 3) RGB mask, got shape {rgb_mask.shape}")
    packed = (
        (rgb_mask[..., 0].astype(np.int32) << 16)
        | (rgb_mask[..., 1].astype(np.int32) << 8)
        | rgb_mask[..., 2].astype(np.int32)
    )
    flat = packed.ravel()
    idx = np.searchsorted(_RUGD_SORTED_KEYS, flat)
    in_bounds = idx < _RUGD_SORTED_KEYS.size
    safe_idx = np.where(in_bounds, idx, 0)
    matched = in_bounds & (_RUGD_SORTED_KEYS[safe_idx] == flat)
    out = np.where(matched, _RUGD_SORTED_VALS[safe_idx], np.uint8(TraversabilityClass.SKY_VOID))
    return out.reshape(rgb_mask.shape[:2]).astype(np.uint8, copy=False)


# =============================================================================
# 2. RELLIS-3D Mapping (verified against Rellis_3D_ontology/ontology.yaml & .csv)
# =============================================================================

RELLIS3D_ONTOLOGY_NAMES: Dict[int, str] = {
    0: "void",
    1: "dirt",
    3: "grass",
    4: "tree",
    5: "pole",
    6: "water",
    7: "sky",
    8: "vehicle",
    9: "object",
    10: "asphalt",
    12: "building",
    15: "log",
    17: "person",
    18: "fence",
    19: "bush",
    23: "concrete",
    27: "barrier",
    29: "uphill",    # present in ontology.csv
    30: "downhill",  # present in ontology.csv
    31: "puddle",
    33: "mud",
    34: "rubble",
}

RELLIS3D_ID_TO_UNIFIED: Dict[int, int] = {
    0: int(TraversabilityClass.SKY_VOID),             # void
    1: int(TraversabilityClass.TRAVERSABLE_GROUND),   # dirt
    3: int(TraversabilityClass.TRAVERSABLE_GROUND),   # grass
    4: int(TraversabilityClass.RIGID_OBSTACLE),       # tree
    5: int(TraversabilityClass.RIGID_OBSTACLE),       # pole
    6: int(TraversabilityClass.WATER_HAZARD),         # water
    7: int(TraversabilityClass.SKY_VOID),             # sky
    8: int(TraversabilityClass.RIGID_OBSTACLE),       # vehicle
    9: int(TraversabilityClass.RIGID_OBSTACLE),       # object
    10: int(TraversabilityClass.SMOOTH_TRAIL),        # asphalt
    12: int(TraversabilityClass.RIGID_OBSTACLE),      # building
    15: int(TraversabilityClass.RIGID_OBSTACLE),      # log
    17: int(TraversabilityClass.RIGID_OBSTACLE),      # person
    18: int(TraversabilityClass.RIGID_OBSTACLE),      # fence
    19: int(TraversabilityClass.RIGID_OBSTACLE),      # bush
    23: int(TraversabilityClass.SMOOTH_TRAIL),        # concrete
    27: int(TraversabilityClass.RIGID_OBSTACLE),      # barrier
    29: int(TraversabilityClass.TRAVERSABLE_GROUND),  # uphill
    30: int(TraversabilityClass.TRAVERSABLE_GROUND),  # downhill
    31: int(TraversabilityClass.HIGH_RESISTANCE),     # puddle
    33: int(TraversabilityClass.HIGH_RESISTANCE),     # mud
    34: int(TraversabilityClass.HIGH_RESISTANCE),     # rubble
}

RELLIS3D_LUT: np.ndarray = np.full(256, int(TraversabilityClass.SKY_VOID), dtype=np.uint8)
for _raw_id, _unified_id in RELLIS3D_ID_TO_UNIFIED.items():
    RELLIS3D_LUT[_raw_id] = np.uint8(_unified_id)


def rellis3d_id_to_unified(id_mask: np.ndarray) -> np.ndarray:
    """Convert a RELLIS-3D ``pylon_camera_node_label_id`` mask ``(H, W)`` to unified IDs."""
    if id_mask.ndim == 3:
        if id_mask.shape[2] == 1:
            id_mask = id_mask[..., 0]
        else:
            raise ValueError(f"Expected 2D label-ID mask, got shape {id_mask.shape}")
    if id_mask.dtype != np.uint8:
        clipped = np.clip(id_mask, 0, 255).astype(np.uint8)
        return RELLIS3D_LUT[clipped]
    return RELLIS3D_LUT[id_mask]


# =============================================================================
# 3. Gazebo NEGS-UGV *_tagged.world Emissive Mapping
#    Verified directly from:
#      src/ugv_main/ugv_gazebo/worlds/legacy_code/forest_tagged.world
#      src/ugv_main/ugv_gazebo/worlds/legacy_code/hill_tagged.world
#      src/ugv_main/ugv_gazebo/worlds/legacy_code/park_tagged.world
#      src/ugv_main/ugv_gazebo/worlds/legacy_code/lake_tagged.world
# =============================================================================

@dataclass(frozen=True)
class GazeboEmissiveSpec:
    name: str
    sdf_rgb: Tuple[float, float, float]
    rgb_u8: RGB
    unified_id: int
    worlds: Tuple[str, ...]
    models: Tuple[str, ...]


# Unique sky background color injected by collect_gazebo_pairs.py into tagged worlds so
# that park_tagged.world's lamp (0.7, 0.7, 0.7) never collides with Gazebo's default grey sky.
GAZEBO_DEFAULT_SKY_RGB: RGB = (178, 178, 178)
GAZEBO_CUSTOM_SKY_RGB: RGB = (0, 255, 255)


def _float_rgb_to_u8(r: float, g: float, b: float) -> RGB:
    return (int(round(r * 255.0)), int(round(g * 255.0)), int(round(b * 255.0)))


GAZEBO_EMISSIVE_SPECS: Tuple[GazeboEmissiveSpec, ...] = (
    GazeboEmissiveSpec(
        name="custom_sky",
        sdf_rgb=(0.0, 1.0, 1.0),
        rgb_u8=GAZEBO_CUSTOM_SKY_RGB,
        unified_id=int(TraversabilityClass.SKY_VOID),
        worlds=("forest", "hill", "park", "lake"),
        models=("scene_background_override",),
    ),
    GazeboEmissiveSpec(
        name="camino_packed_trail",
        sdf_rgb=(0.298, 0.2235, 0.188),
        rgb_u8=_float_rgb_to_u8(0.298, 0.2235, 0.188),  # (76, 57, 48) — also matches camino_parque 0.1882
        unified_id=int(TraversabilityClass.SMOOTH_TRAIL),
        worlds=("forest", "hill", "park"),
        models=("camino", "path", "camino_parque"),
    ),
    GazeboEmissiveSpec(
        name="terrain_ground",
        sdf_rgb=(0.0, 1.0, 0.0),
        rgb_u8=(0, 255, 0),
        unified_id=int(TraversabilityClass.TRAVERSABLE_GROUND),
        worlds=("forest", "hill", "park", "lake"),
        models=("terrain", "hill", "parque", "terreno_lago"),
    ),
    GazeboEmissiveSpec(
        name="tall_grass_forest_lake",
        sdf_rgb=(0.38, 0.5, 0.219),
        rgb_u8=_float_rgb_to_u8(0.38, 0.5, 0.219),  # (97, 128, 56)
        unified_id=int(TraversabilityClass.COMPLIANT_VEGETATION),
        worlds=("forest", "lake"),
        models=("altaniv_seca_d",),
    ),
    GazeboEmissiveSpec(
        name="tall_grass_hill",
        sdf_rgb=(0.38, 0.5, 0.129),
        rgb_u8=_float_rgb_to_u8(0.38, 0.5, 0.129),  # (97, 128, 33)
        unified_id=int(TraversabilityClass.COMPLIANT_VEGETATION),
        worlds=("hill",),
        models=("altaniv_seca",),
    ),
    GazeboEmissiveSpec(
        name="shoreline_mud",
        sdf_rgb=(1.0, 0.5, 0.0),
        rgb_u8=(255, 128, 0),
        unified_id=int(TraversabilityClass.HIGH_RESISTANCE),
        worlds=("lake",),
        models=("mud_patch_1", "mud_patch_2", "mud_patch_3", "mud_patch_4", "mud_patch_5"),
    ),
    GazeboEmissiveSpec(
        name="lake_water",
        sdf_rgb=(0.129, 0.435, 0.698),
        rgb_u8=_float_rgb_to_u8(0.129, 0.435, 0.698),  # (33, 111, 178)
        unified_id=int(TraversabilityClass.WATER_HAZARD),
        worlds=("lake",),
        models=("lago",),
    ),
    GazeboEmissiveSpec(
        name="tree_part_magenta",
        sdf_rgb=(1.0, 0.0, 1.0),
        rgb_u8=(255, 0, 255),
        unified_id=int(TraversabilityClass.RIGID_OBSTACLE),
        worlds=("forest", "hill", "park", "lake"),
        models=("pine_1", "trunk", "tree_8", "arbolpartes4"),
    ),
    GazeboEmissiveSpec(
        name="tree_part_yellow",
        sdf_rgb=(1.0, 1.0, 0.0),
        rgb_u8=(255, 255, 0),
        unified_id=int(TraversabilityClass.RIGID_OBSTACLE),
        worlds=("forest", "hill", "park", "lake"),
        models=("pine_1", "tree_8", "arbolpartes4"),
    ),
    GazeboEmissiveSpec(
        name="bush",
        sdf_rgb=(0.0, 0.0, 1.0),
        rgb_u8=(0, 0, 255),
        unified_id=int(TraversabilityClass.RIGID_OBSTACLE),
        worlds=("forest", "hill", "lake"),
        models=("bush_pine", "dry_bush", "bush"),
    ),
    GazeboEmissiveSpec(
        name="rock",
        sdf_rgb=(1.0, 0.0, 0.0),
        rgb_u8=(255, 0, 0),
        unified_id=int(TraversabilityClass.RIGID_OBSTACLE),
        worlds=("hill",),
        models=("roca3mg", "roca3"),
    ),
    GazeboEmissiveSpec(
        name="power_pole_dark",
        sdf_rgb=(0.24, 0.23, 0.439),
        rgb_u8=_float_rgb_to_u8(0.24, 0.23, 0.439),  # (61, 59, 112)
        unified_id=int(TraversabilityClass.RIGID_OBSTACLE),
        worlds=("lake",),
        models=("postescable",),
    ),
    GazeboEmissiveSpec(
        name="powerline_cables",
        sdf_rgb=(1.0, 0.6, 0.6),
        rgb_u8=_float_rgb_to_u8(1.0, 0.6, 0.6),  # (255, 153, 153) — overhead wires in sky
        unified_id=int(TraversabilityClass.SKY_VOID),
        worlds=("lake",),
        models=("postescable",),
    ),
    GazeboEmissiveSpec(
        name="park_bench",
        sdf_rgb=(1.0, 1.0, 1.0),
        rgb_u8=(255, 255, 255),
        unified_id=int(TraversabilityClass.RIGID_OBSTACLE),
        worlds=("park",),
        models=("bench",),
    ),
    GazeboEmissiveSpec(
        name="park_trash_bin",
        sdf_rgb=(0.4, 0.0, 0.4),
        rgb_u8=_float_rgb_to_u8(0.4, 0.0, 0.4),  # (102, 0, 102)
        unified_id=int(TraversabilityClass.RIGID_OBSTACLE),
        worlds=("park",),
        models=("trash_bin_1",),
    ),
    GazeboEmissiveSpec(
        name="park_lamp_grey",
        sdf_rgb=(0.7, 0.7, 0.7),
        rgb_u8=GAZEBO_DEFAULT_SKY_RGB,  # (178, 178, 178) — disambiguated from sky via depth_m or custom sky
        unified_id=int(TraversabilityClass.RIGID_OBSTACLE),
        worlds=("park",),
        models=("lamp",),
    ),
    GazeboEmissiveSpec(
        name="park_garden_table_black",
        sdf_rgb=(0.0, 0.0, 0.0),
        rgb_u8=(0, 0, 0),
        unified_id=int(TraversabilityClass.RIGID_OBSTACLE),
        worlds=("park",),
        models=("garden_table",),
    ),
)


def gazebo_rgb_to_unified(
    rgb_mask: np.ndarray,
    *,
    depth_m: np.ndarray | None = None,
    sky_depth_m: float = 29.5,
    sky_rgb: RGB | None = GAZEBO_DEFAULT_SKY_RGB,
    max_rgb_dist: float = 24.0,
    black_is_obstacle: bool = False,
) -> np.ndarray:
    """Convert an RGB render from a Gazebo ``*_tagged*.world`` into unified 7-class IDs.

    Parameters
    ----------
    rgb_mask:
        ``(H, W, 3)`` uint8 RGB image rendered from a tagged Gazebo world.
    depth_m:
        Optional ``(H, W)`` float32 metric depth image from the aligned depth camera.
        When supplied, every pixel with ``~np.isfinite(depth_m)`` or
        ``depth_m >= sky_depth_m`` is unambiguously forced to ``0`` (``sky_void``),
        which completely eliminates the ``park_tagged.world`` street lamp
        ``(178, 178, 178)`` vs default Gazebo sky background collision even on
        unmodified worlds! When ``depth_m`` is supplied and ``sky_rgb`` is left at
        ``GAZEBO_DEFAULT_SKY_RGB``, finite-depth ``(178, 178, 178)`` pixels are
        preserved as ``6`` (``rigid_obstacle`` = street lamp).
    sky_depth_m:
        Far-clip threshold in meters above which pixels are treated as sky when
        ``depth_m`` is provided (matches ``ugv_pro_audio`` 30 m far clip).
    sky_rgb:
        RGB color rendered for the sky background when ``depth_m`` is ``None``.
        Use ``GAZEBO_DEFAULT_SKY_RGB`` ``(178, 178, 178)`` for unmodified worlds
        without depth, or ``GAZEBO_CUSTOM_SKY_RGB`` ``(0, 255, 255)`` for worlds
        patched by ``collect_gazebo_pairs.py``.
    max_rgb_dist:
        Maximum Euclidean RGB distance for matching a pixel to a known emissive class.
        The minimum inter-class distance across all NEGS-UGV worlds is 65.8, so 24.0
        absorbs OGRE float-to-uint8 rounding while safely mapping anti-aliased edge
        bleed pixels to ``0`` (``sky_void``).
    black_is_obstacle:
        If ``True`` (e.g., for ``park_tagged.world`` where ``garden_table`` uses
        emissive ``0 0 0 1``), pure black pixels map to ``6`` (``rigid_obstacle``).
        Otherwise pure black maps to ``0`` (``sky_void``).
    """
    if rgb_mask.ndim != 3 or rgb_mask.shape[2] != 3:
        raise ValueError(f"Expected (H, W, 3) RGB image, got shape {rgb_mask.shape}")
    if depth_m is not None and depth_m.shape != rgb_mask.shape[:2]:
        raise ValueError(
            f"depth_m shape {depth_m.shape} does not match rgb_mask spatial shape {rgb_mask.shape[:2]}"
        )

    # When depth_m is available, depth handles sky separation so grey (178, 178, 178) stays lamp (6).
    effective_sky_rgb = (
        None if (depth_m is not None and sky_rgb == GAZEBO_DEFAULT_SKY_RGB) else sky_rgb
    )

    palette_colors = []
    palette_ids = []
    for spec in GAZEBO_EMISSIVE_SPECS:
        if effective_sky_rgb is not None and spec.rgb_u8 == effective_sky_rgb:
            palette_colors.append(spec.rgb_u8)
            palette_ids.append(int(TraversabilityClass.SKY_VOID))
        elif spec.name == "park_garden_table_black" and not black_is_obstacle:
            palette_colors.append(spec.rgb_u8)
            palette_ids.append(int(TraversabilityClass.SKY_VOID))
        else:
            palette_colors.append(spec.rgb_u8)
            palette_ids.append(spec.unified_id)

    if effective_sky_rgb is not None and effective_sky_rgb not in palette_colors:
        palette_colors.append(effective_sky_rgb)
        palette_ids.append(int(TraversabilityClass.SKY_VOID))

    centers = np.asarray(palette_colors, dtype=np.float32)  # (K, 3)
    ids = np.asarray(palette_ids, dtype=np.uint8)  # (K,)

    pixels = rgb_mask.reshape(-1, 3).astype(np.float32)  # (N, 3)
    diff = pixels[:, None, :] - centers[None, :, :]
    dist_sq = np.einsum("nkc,nkc->nk", diff, diff)
    nearest = np.argmin(dist_sq, axis=1)
    min_dist_sq = dist_sq[np.arange(pixels.shape[0]), nearest]

    out = np.where(
        min_dist_sq <= float(max_rgb_dist) ** 2,
        ids[nearest],
        np.uint8(TraversabilityClass.SKY_VOID),
    ).reshape(rgb_mask.shape[:2])

    if depth_m is not None:
        is_sky = (~np.isfinite(depth_m)) | (depth_m <= 0.0) | (depth_m >= float(sky_depth_m))
        out = np.where(is_sky, np.uint8(TraversabilityClass.SKY_VOID), out)

    return out.astype(np.uint8, copy=False)


def colorize_mask(mask: np.ndarray, palette: np.ndarray = UNIFIED_PALETTE_RGB) -> np.ndarray:
    """Convert a 2D ``(H, W)`` unified class-ID mask into an ``(H, W, 3)`` RGB visualization."""
    if mask.ndim != 2:
        raise ValueError(f"Expected 2D mask (H, W), got shape {mask.shape}")
    clipped = np.clip(mask, 0, len(palette) - 1).astype(np.intp)
    return palette[clipped]


def mask_to_traversability_cost(mask: np.ndarray) -> np.ndarray:
    """Map a 2D unified class-ID mask to integer traversability costs ``[-1, 0..100]``."""
    if mask.ndim != 2:
        raise ValueError(f"Expected 2D mask (H, W), got shape {mask.shape}")
    clipped = np.clip(mask, 0, NUM_CLASSES - 1).astype(np.intp)
    return TRAVERSABILITY_COSTS[clipped]


def get_class_summary() -> Mapping[int, Dict[str, object]]:
    """Return a JSON-serializable summary of the unified 7-class taxonomy."""
    return {
        spec.id: {
            "name": spec.name,
            "cost": spec.cost,
            "rgb": list(spec.rgb),
            "is_lethal": spec.is_lethal,
            "relaxes_step_lethal": spec.relaxes_step_lethal,
            "description": spec.description,
        }
        for spec in UNIFIED_CLASS_SPECS
    }
