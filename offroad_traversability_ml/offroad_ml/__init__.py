"""Off-road semantic traversability ML package."""

from offroad_ml.taxonomy import (
    CLASS_NAMES,
    GAZEBO_CUSTOM_SKY_RGB,
    GAZEBO_EMISSIVE_SPECS,
    NUM_CLASSES,
    RELLIS3D_ID_TO_UNIFIED,
    RELLIS3D_LUT,
    RUGD_RGB_TO_UNIFIED,
    TRAVERSABILITY_COSTS,
    UNIFIED_PALETTE_RGB,
    TraversabilityClass,
    colorize_mask,
    gazebo_rgb_to_unified,
    rellis3d_id_to_unified,
    rugd_rgb_to_unified,
)

__all__ = [
    "CLASS_NAMES",
    "GAZEBO_CUSTOM_SKY_RGB",
    "GAZEBO_EMISSIVE_SPECS",
    "NUM_CLASSES",
    "RELLIS3D_ID_TO_UNIFIED",
    "RELLIS3D_LUT",
    "RUGD_RGB_TO_UNIFIED",
    "TRAVERSABILITY_COSTS",
    "UNIFIED_PALETTE_RGB",
    "TraversabilityClass",
    "colorize_mask",
    "gazebo_rgb_to_unified",
    "rellis3d_id_to_unified",
    "rugd_rgb_to_unified",
]

__version__ = "0.1.0"
