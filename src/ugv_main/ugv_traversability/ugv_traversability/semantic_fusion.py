"""Pure-NumPy semantic-geometric projection, rolling semantic grid, and traversability fusion.

Everything here is ROS-free (NumPy only) so it is fast (~1-2 ms on a 160x160 grid) and
unit-testable on any CPU machine without rclpy, PyTorch, or a GPU.

Unified 7-class taxonomy (exact match with ``offroad_ml.taxonomy.TraversabilityClass``):
  0: sky_void              (ignore)
  1: smooth_trail          (base cost 0, +2 deg road critical-slope hysteresis)
  2: traversable_ground    (base cost +10 <= slope_max_cost)
  3: compliant_vegetation  (tall grass; relaxes step_lethal when <= max_compliant_height_m -> cost 38)
  4: high_resistance       (mud/puddle/loose scree -> cost 74, -1 deg stricter critical slope)
  5: water_hazard          (lake/deep water -> lethal 100, semantic_lethal=True)
  6: rigid_obstacle        (tree/bush/rock/pole -> reinforces step_lethal, step >= 3 cm -> lethal 100)

Grid convention matches ``RollingElevationMap`` and ``features.py``:
arrays are indexed ``[iy, ix]`` (row = y, col = x).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np

from .features import TraversabilityParams, _shift, robust_gradient
from .rocking import drive_ahead

# =============================================================================
# Unified 7-class taxonomy constants (mirrors offroad_ml/taxonomy.py)
# =============================================================================

SEM_UNKNOWN: int = -1
SEM_SKY_VOID: int = 0
SEM_SMOOTH_TRAIL: int = 1
SEM_TRAVERSABLE_GROUND: int = 2
SEM_COMPLIANT_VEGETATION: int = 3
SEM_HIGH_RESISTANCE: int = 4
SEM_WATER_HAZARD: int = 5
SEM_RIGID_OBSTACLE: int = 6
SEM_NUM_CLASSES: int = 7

SEM_CLASS_NAMES: Tuple[str, ...] = (
    'sky_void',
    'smooth_trail',
    'traversable_ground',
    'compliant_vegetation',
    'high_resistance',
    'water_hazard',
    'rigid_obstacle',
)

SEM_PALETTE_RGB: np.ndarray = np.array([
    [70, 130, 180],   # 0: sky_void
    [210, 180, 140],  # 1: smooth_trail
    [102, 187, 106],  # 2: traversable_ground
    [174, 213, 129],  # 3: compliant_vegetation
    [255, 167, 38],   # 4: high_resistance
    [30, 136, 229],   # 5: water_hazard
    [229, 57, 53],    # 6: rigid_obstacle
], dtype=np.uint8)

# Rotation mapping robotics convention (+X forward, +Y left, +Z up) ->
# ROS optical convention (+Z forward, +X right, +Y down).
# Matches the transpose of URDF 3d_camera_link_joint rpy=(-pi/2, 0, -pi/2).
R_OPTICAL_FROM_ROBOTICS: np.ndarray = np.array([
    [0.0, -1.0,  0.0],
    [0.0,  0.0, -1.0],
    [1.0,  0.0,  0.0],
], dtype=np.float64)


@dataclass
class SemanticFusionParams:
    """Parameters governing 3D-to-2D projection, rolling semantic memory, and cost fusion."""

    # Camera projection & Z-buffer occlusion check
    min_range: float = 0.25                # m, minimum camera optical depth
    max_range: float = 5.5                 # m, maximum camera optical depth
    z_buffer_tol: float = 0.25             # m, depth tolerance behind nearest cell in pixel bin
    z_buffer_bin_px: int = 2               # coarse 2x2 pixel bin size for occlusion Z-buffer
    camera_frame_is_optical: bool = True   # True: +Z fwd/+X right/+Y down (ugv_pro_audio 3d_camera_link)
    #                                        False: +X fwd/+Y left/+Z up (robotics body axes)

    # Flat-plane raycast fallback for NaN elevation cells (e.g. specular water / mud dropouts)
    plane_fallback_min_range: float = 0.35
    plane_fallback_max_range: float = 4.5
    plane_fallback_min_conf: float = 0.65
    plane_fallback_stride: int = 2         # pixel stride for ground-plane fallback raycast

    # Rolling semantic grid temporal fusion
    max_age: float = 30.0                  # s on MotionClock
    temporal_decay: float = 0.88           # per-observation decay on prior accumulated weight
    max_weight: float = 8.0                # cap accumulated weight so scene changes adapt cleanly

    # Semantic-geometric fusion rules (analytical hard safety limits stay supreme!)
    water_min_conf: float = 0.55           # class 5 -> lethal 100 + semantic_lethal=True
    compliant_min_conf: float = 0.55       # class 3 -> relax step_lethal up to max_compliant_height_m
    max_compliant_height_m: float = 0.40   # m above local ground; taller objects stay lethal 100
    compliant_veg_cost: int = 38           # cost floor on relaxed compliant vegetation
    compliant_veg_max_speed: float = 0.30  # m/s speed governor cap on tall grass / high_resistance
    high_resistance_min_conf: float = 0.50 # class 4 -> mud/puddle/loose scree
    high_resistance_cost: int = 74         # > 55 goal cap, < 87 path_max_cost
    high_resistance_slope_penalty_deg: float = 1.0  # stricter critical slope on mud/loose banks
    smooth_trail_min_conf: float = 0.55    # class 1 -> road/walkway
    smooth_trail_slope_bonus_deg: float = 2.0  # +2.0 deg hysteresis on packed switchback road
    traversable_ground_min_conf: float = 0.50  # class 2 -> off-trail soil/lawn
    traversable_ground_cost_bonus: int = 10    # +10 base cost so Dijkstra prefers smooth_trail
    rigid_obstacle_min_conf: float = 0.65  # class 6 -> reinforces step_lethal
    rigid_obstacle_min_step_m: float = 0.03    # m, elevated visual rigid obstacle -> lethal 100


# =============================================================================
# 8UC2 Mask Serialization Helpers (ROS-free, shared by inference & fusion nodes)
# =============================================================================


def pack_semantic_mask_8uc2(class_ids: np.ndarray, confidence: np.ndarray) -> np.ndarray:
    """Pack ``(H, W)`` uint8 class IDs and ``(H, W)`` float32 confidence [0, 1] into ``(H, W, 2)`` uint8."""
    cls = np.asarray(class_ids, dtype=np.uint8)
    conf = np.asarray(confidence, dtype=np.float32)
    if cls.ndim != 2 or conf.shape != cls.shape:
        raise ValueError(f'Expected matching 2D (H, W) arrays, got {cls.shape} and {conf.shape}')
    conf_u8 = np.clip(np.rint(conf * 255.0), 0.0, 255.0).astype(np.uint8)
    return np.ascontiguousarray(np.stack([cls, conf_u8], axis=-1), dtype=np.uint8)


def unpack_semantic_mask_8uc2(
    data,
    height: int,
    width: int,
    step: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Unpack an ``8UC2`` image buffer into ``(class_ids uint8 [H, W], confidence float32 [H, W])``."""
    h, w = int(height), int(width)
    row_step = int(step) if step is not None and int(step) > 0 else w * 2
    if h <= 0 or w <= 0:
        return np.empty((0, 0), dtype=np.uint8), np.empty((0, 0), dtype=np.float32)
    if isinstance(data, np.ndarray) and data.ndim == 3 and data.shape == (h, w, 2) and data.dtype == np.uint8:
        arr = data
    else:
        raw = bytes(data) if not isinstance(data, (bytes, bytearray, memoryview, np.ndarray)) else data
        buf = np.frombuffer(raw, dtype=np.uint8)
        need = h * row_step
        if buf.size < need:
            raise ValueError(f'8UC2 buffer too small: got {buf.size} B, need {need} B for {h}x{w} (step {row_step})')
        rows = buf[:need].reshape(h, row_step)
        arr = rows[:, :w * 2].reshape(h, w, 2)
    class_ids = np.ascontiguousarray(arr[..., 0], dtype=np.uint8)
    confidence = (arr[..., 1].astype(np.float32) * (1.0 / 255.0)).astype(np.float32, copy=False)
    return class_ids, confidence


def scale_intrinsics(
    intrinsics: Tuple[float, float, float, float],
    src_size: Optional[Tuple[int, int]],
    dst_size: Tuple[int, int],
) -> Tuple[float, float, float, float]:
    """Scale pinhole intrinsics ``(fx, fy, cx, cy)`` from ``(src_w, src_h)`` to ``(dst_w, dst_h)``."""
    fx, fy, cx, cy = (float(v) for v in intrinsics)
    if src_size is None:
        return (fx, fy, cx, cy)
    sw, sh = int(src_size[0]), int(src_size[1])
    dw, dh = int(dst_size[0]), int(dst_size[1])
    if sw <= 0 or sh <= 0 or (sw == dw and sh == dh):
        return (fx, fy, cx, cy)
    sx = float(dw) / float(sw)
    sy = float(dh) / float(sh)
    return (fx * sx, fy * sy, cx * sx, cy * sy)


# =============================================================================
# 3D-to-2D Projection with Z-buffer Occlusion & Flat-Plane Water/Mud Fallback
# =============================================================================


def to_optical_transform(T_cam_fixed: np.ndarray, camera_frame_is_optical: bool = True) -> np.ndarray:
    """Return 4x4 ``T_opt_fixed`` mapping points in ``fixed_frame`` to ROS optical frame (+Z fwd, +X right, +Y down).

    When ``camera_frame_is_optical=True`` (e.g. ``3d_camera_link`` on ``ugv_pro_audio``, whose URDF
    joint applies ``rpy="-1.5708 0 -1.5708"``, or any ``*_optical_frame``), ``T_cam_fixed`` is already
    in optical axes. When ``camera_frame_is_optical=False`` (robotics ``+X`` forward, ``+Y`` left,
    ``+Z`` up), applies ``R_OPTICAL_FROM_ROBOTICS`` on the left.
    """
    T = np.asarray(T_cam_fixed, dtype=np.float64)
    if camera_frame_is_optical:
        return T
    T_opt_rob = np.eye(4, dtype=np.float64)
    T_opt_rob[:3, :3] = R_OPTICAL_FROM_ROBOTICS
    return T_opt_rob @ T


def _local_min_height(h: np.ndarray, k: int = 1) -> np.ndarray:
    """Minimum finite height in a square neighborhood using separable 1D passes."""
    source = np.asarray(h)
    out = np.where(np.isfinite(source), source, np.inf)
    if k <= 0:
        return np.where(np.isfinite(out), out, np.nan)
    # A square min filter is separable: 2*(2k) shifts instead of (2k+1)^2.
    # Out-of-grid and non-finite samples are ignored, matching the former implementation.
    horizontal = out.copy()
    for dx in range(1, k + 1):
        for offset in (-dx, dx):
            shifted = _shift(out, 0, offset, fill=np.inf)
            np.minimum(horizontal, shifted, out=horizontal)
    vertical = horizontal.copy()
    for dy in range(1, k + 1):
        for offset in (-dy, dy):
            shifted = _shift(horizontal, offset, 0, fill=np.inf)
            np.minimum(vertical, shifted, out=vertical)
    return np.where(np.isfinite(vertical), vertical, np.nan)


def _dilate_bool_square(mask: np.ndarray, radius: int) -> np.ndarray:
    """Boolean square dilation using separable OR passes; preserve outside fill semantics."""
    source = np.asarray(mask, dtype=bool)
    if radius <= 0:
        return source.copy()
    horizontal = source.copy()
    for dx in range(1, radius + 1):
        for offset in (-dx, dx):
            horizontal |= _shift(source, 0, offset, fill=1).astype(bool, copy=False)
    out = horizontal.copy()
    for dy in range(1, radius + 1):
        for offset in (-dy, dy):
            out |= _shift(horizontal, offset, 0, fill=1).astype(bool, copy=False)
    return out


def project_elevation_to_mask(
    h: np.ndarray,
    X: np.ndarray,
    Y: np.ndarray,
    T_cam_fixed: np.ndarray,
    intrinsics: Tuple[float, float, float, float],
    class_mask: np.ndarray,
    conf_mask: np.ndarray,
    params: Optional[SemanticFusionParams] = None,
    *,
    camera_frame_is_optical: Optional[bool] = None,
    z_ground: Optional[float] = None,
    ground_normal: Optional[np.ndarray] = None,
    robot_xy: Optional[Tuple[float, float]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project elevation-map cells into a 2D semantic segmentation mask with occlusion checking.

    Parameters
    ----------
    h, X, Y:
        ``(ny, nx)`` elevation grid (``NaN`` where unknown) and cell-center coordinates in ``fixed_frame``.
    T_cam_fixed:
        ``(4, 4)`` rigid transform mapping points from ``fixed_frame`` into the camera frame.
    intrinsics:
        Pinhole intrinsics ``(fx, fy, cx, cy)`` matching ``class_mask`` dimensions.
    class_mask:
        ``(H, W)`` uint8 class IDs in ``0..6``.
    conf_mask:
        ``(H, W)`` float32 confidences in ``[0.0, 1.0]``.
    params:
        Optional :class:`SemanticFusionParams`.
    camera_frame_is_optical:
        Explicit override for optical (``True``: ``+Z`` forward, ``+X`` right, ``+Y`` down) vs
        robotics (``False``: ``+X`` forward, ``+Y`` left, ``+Z`` up) camera axes. Defaults to
        ``params.camera_frame_is_optical``.
    z_ground:
        Optional robot ground elevation in ``fixed_frame`` enabling flat-plane raycast fallback on
        ``NaN`` elevation cells for high-confidence ``water_hazard (5)`` and ``high_resistance (4)``.
    ground_normal:
        Optional 3-vector unit up-normal of the robot's local ground plane in ``fixed_frame``
        (defaults to ``[0, 0, 1]``).
    robot_xy:
        Optional ``(rx, ry)`` point on the local ground plane in ``fixed_frame`` (used together with
        ``z_ground`` and tilted ``ground_normal``).

    Returns
    -------
    obs_class : np.ndarray
        ``(ny, nx)`` int8 projected class IDs (``-1`` where unobserved or occluded).
    obs_conf : np.ndarray
        ``(ny, nx)`` float32 projected confidence (``0.0`` where unobserved).
    obs_fallback : np.ndarray
        ``(ny, nx)`` bool mask indicating ``NaN`` cells labeled via flat-plane raycast fallback.
    """
    sp = params if params is not None else SemanticFusionParams()
    is_opt = sp.camera_frame_is_optical if camera_frame_is_optical is None else bool(camera_frame_is_optical)
    ny, nx = h.shape
    H_img, W_img = class_mask.shape[:2]
    fx, fy, cx, cy = (float(v) for v in intrinsics)

    obs_class = np.full((ny, nx), SEM_UNKNOWN, dtype=np.int8)
    obs_conf = np.zeros((ny, nx), dtype=np.float32)
    obs_fallback = np.zeros((ny, nx), dtype=bool)
    if H_img <= 0 or W_img <= 0 or fx <= 0.0 or fy <= 0.0:
        return obs_class, obs_conf, obs_fallback

    T_opt_fixed = to_optical_transform(T_cam_fixed, camera_frame_is_optical=is_opt)
    R_of = T_opt_fixed[:3, :3]
    t_of = T_opt_fixed[:3, 3]

    bin_px = max(1, int(sp.z_buffer_bin_px))
    bin_w = (W_img + bin_px - 1) // bin_px
    bin_h = (H_img + bin_px - 1) // bin_px
    z_min = np.full(bin_h * bin_w, np.inf, dtype=np.float64)

    # -----------------------------------------------------------------
    # Stage A: Project known elevation cells + Z-buffer occlusion check
    # -----------------------------------------------------------------
    finite = np.isfinite(h)
    iy, ix = np.nonzero(finite)
    if iy.size > 0:
        pts = np.stack([X[iy, ix], Y[iy, ix], h[iy, ix]], axis=1).astype(np.float64, copy=False)
        p_opt = pts @ R_of.T + t_of
        xc, yc, zc = p_opt[:, 0], p_opt[:, 1], p_opt[:, 2]

        in_depth = (zc >= float(sp.min_range)) & (zc <= float(sp.max_range))
        if in_depth.any():
            iy = iy[in_depth]
            ix = ix[in_depth]
            xc = xc[in_depth]
            yc = yc[in_depth]
            zc = zc[in_depth]
            inv_z = 1.0 / zc
            u = np.rint(fx * (xc * inv_z) + cx).astype(np.int32)
            v = np.rint(fy * (yc * inv_z) + cy).astype(np.int32)
            in_img = (u >= 0) & (u < W_img) & (v >= 0) & (v < H_img)
            if in_img.any():
                iy = iy[in_img]
                ix = ix[in_img]
                u = u[in_img]
                v = v[in_img]
                zc = zc[in_img]
                bin_idx = (v // bin_px) * bin_w + (u // bin_px)
                np.minimum.at(z_min, bin_idx, zc)

                # 2.5D vertical-column Z-buffer footprint splatting for protruding trunks/walls:
                # An elevation cell only stores its top height h and has physical width `res`.
                # At depth 1.5 m, adjacent 5 cm cell centers project ~9 px apart, and the top
                # projects above the ground behind it. Splatting each protruding cell's solid
                # angular footprint [bu - bu_half .. bu + bu_half] x [bv_top .. bv_base] into
                # z_min makes foreground trunks/boulders watertight occluders with zero leaks.
                h_loc_min = _local_min_height(h, k=2)
                h_cell = h[iy, ix]
                h_base = h_loc_min[iy, ix]
                if z_ground is not None and np.isfinite(z_ground):
                    h_base = np.minimum(h_base, float(z_ground))
                dh = h_cell - h_base
                tall = np.isfinite(dh) & (dh >= 0.05)
                if tall.any():
                    cell_res = float(abs(X[0, 1] - X[0, 0])) if nx >= 2 else 0.05
                    iy_t, ix_t = iy[tall], ix[tall]
                    ht_top = h_cell[tall]
                    ht_base = np.maximum(h_base[tall], ht_top - 0.65)
                    p_base = np.stack([X[iy_t, ix_t], Y[iy_t, ix_t], ht_base], axis=1) @ R_of.T + t_of
                    zc_t = zc[tall]
                    ut_top = u[tall]
                    vt_top = v[tall]
                    zb_ok = p_base[:, 2] >= float(sp.min_range)
                    inv_zb = 1.0 / np.where(zb_ok, p_base[:, 2], 1.0)
                    ub_base = np.where(zb_ok, np.rint(fx * (p_base[:, 0] * inv_zb) + cx).astype(np.int32), ut_top)
                    vb_base = np.where(zb_ok, np.rint(fy * (p_base[:, 1] * inv_zb) + cy).astype(np.int32), vt_top)
                    # Half-width in bin units covering the physical cell width `cell_res`
                    half_px = np.ceil(0.65 * fx * cell_res / np.maximum(zc_t, float(sp.min_range))).astype(np.int32)
                    half_bu = np.maximum(1, (half_px + bin_px - 1) // bin_px)

                    z_min_2d = z_min.reshape(bin_h, bin_w)
                    # Process protruding cells (typically 50..400 cells) directly in bin grid
                    bu_lo = np.clip(np.minimum(ut_top, ub_base) // bin_px - half_bu, 0, bin_w - 1)
                    bu_hi = np.clip(np.maximum(ut_top, ub_base) // bin_px + half_bu, 0, bin_w - 1)
                    bv_lo = np.clip(np.minimum(vt_top, vb_base) // bin_px, 0, bin_h - 1)
                    bv_hi = np.clip(np.maximum(vt_top, vb_base) // bin_px, 0, bin_h - 1)
                    for k_t in range(len(zc_t)):
                        z_val = zc_t[k_t]
                        patch = z_min_2d[bv_lo[k_t]:bv_hi[k_t] + 1, bu_lo[k_t]:bu_hi[k_t] + 1]
                        np.minimum(patch, z_val, out=patch)

                visible = zc <= (z_min[bin_idx] + float(sp.z_buffer_tol))
                if visible.any():
                    iy_v = iy[visible]
                    ix_v = ix[visible]
                    u_v = u[visible]
                    v_v = v[visible]
                    cls_v = class_mask[v_v, u_v]
                    conf_v = conf_mask[v_v, u_v]
                    keep = (cls_v >= 1) & (cls_v < SEM_NUM_CLASSES) & (conf_v > 0.0)
                    if keep.any():
                        obs_class[iy_v[keep], ix_v[keep]] = cls_v[keep].astype(np.int8)
                        obs_conf[iy_v[keep], ix_v[keep]] = conf_v[keep].astype(np.float32)

    # -----------------------------------------------------------------
    # Stage B: Flat-plane raycast fallback for NaN water/mud cells
    # -----------------------------------------------------------------
    # Evaluated by backward-projecting every NaN grid cell on the robot's local ground plane
    # z_plane(X, Y) into the camera image. This is mathematically identical to ray-plane
    # intersection while guaranteeing 100% dense, gap-free coverage at grazing camera angles
    # (where 1 pixel row spans 4-6 radial grid cells).
    if z_ground is not None and np.isfinite(z_ground) and (~finite).any():
        has_fb_pixels = (
            ((class_mask == SEM_WATER_HAZARD) | (class_mask == SEM_HIGH_RESISTANCE))
            & (conf_mask >= float(sp.plane_fallback_min_conf))
        ).any()
        if has_fb_pixels:
            if ground_normal is None:
                n_g = np.array([0.0, 0.0, 1.0], dtype=np.float64)
            else:
                n_g = np.asarray(ground_normal, dtype=np.float64).reshape(3)
                n_norm = float(np.linalg.norm(n_g))
                n_g = n_g / n_norm if n_norm > 1e-6 else np.array([0.0, 0.0, 1.0], dtype=np.float64)

            if n_g[2] > 0.5:
                px_g = float(robot_xy[0]) if robot_xy is not None else 0.0
                py_g = float(robot_xy[1]) if robot_xy is not None else 0.0
                T_fixed_opt = np.linalg.inv(T_opt_fixed)
                cam_O = T_fixed_opt[:3, 3]
                d_plane = float(n_g[0] * px_g + n_g[1] * py_g + n_g[2] * float(z_ground))
                # Only intersect when camera sits above the local ground plane
                if float(np.dot(n_g, cam_O)) > d_plane + 1e-3:
                    iy_n, ix_n = np.nonzero(~finite)
                    xn = X[iy_n, ix_n]
                    yn = Y[iy_n, ix_n]
                    zn = float(z_ground) - (n_g[0] * (xn - px_g) + n_g[1] * (yn - py_g)) / n_g[2]
                    pts_n = np.stack([xn, yn, zn], axis=1).astype(np.float64, copy=False)
                    p_opt_n = pts_n @ R_of.T + t_of
                    xc_n, yc_n, zc_n = p_opt_n[:, 0], p_opt_n[:, 1], p_opt_n[:, 2]
                    in_r = (
                        (zc_n >= float(sp.plane_fallback_min_range))
                        & (zc_n <= float(sp.plane_fallback_max_range))
                    )
                    if in_r.any():
                        iy_n = iy_n[in_r]
                        ix_n = ix_n[in_r]
                        xc_n = xc_n[in_r]
                        yc_n = yc_n[in_r]
                        zc_n = zc_n[in_r]
                        inv_zn = 1.0 / zc_n
                        un = np.rint(fx * (xc_n * inv_zn) + cx).astype(np.int32)
                        vn = np.rint(fy * (yc_n * inv_zn) + cy).astype(np.int32)
                        in_im = (un >= 0) & (un < W_img) & (vn >= 0) & (vn < H_img)
                        if in_im.any():
                            iy_n = iy_n[in_im]
                            ix_n = ix_n[in_im]
                            un = un[in_im]
                            vn = vn[in_im]
                            zc_n = zc_n[in_im]
                            # Respect foreground Z-buffer so water never paints through a closer trunk
                            bn = (vn // bin_px) * bin_w + (un // bin_px)
                            unocc = zc_n <= (z_min[bn] + float(sp.z_buffer_tol))
                            if unocc.any():
                                iy_n = iy_n[unocc]
                                ix_n = ix_n[unocc]
                                cls_n = class_mask[vn[unocc], un[unocc]]
                                conf_n = conf_mask[vn[unocc], un[unocc]]
                                hit = (
                                    ((cls_n == SEM_WATER_HAZARD) | (cls_n == SEM_HIGH_RESISTANCE))
                                    & (conf_n >= float(sp.plane_fallback_min_conf))
                                )
                                if hit.any():
                                    obs_class[iy_n[hit], ix_n[hit]] = cls_n[hit].astype(np.int8)
                                    obs_conf[iy_n[hit], ix_n[hit]] = conf_n[hit].astype(np.float32)
                                    obs_fallback[iy_n[hit], ix_n[hit]] = True

    return obs_class, obs_conf, obs_fallback


# =============================================================================
# RollingSemanticGrid (synchronized geometry with RollingElevationMap)
# =============================================================================


class RollingSemanticGrid:
    """Robot-centric rolling 7-class probability grid matching ``RollingElevationMap`` geometry."""

    def __init__(
        self,
        length: float = 8.0,
        resolution: float = 0.05,
        max_age: float = 30.0,
        recenter_dist: float = 0.5,
        num_classes: int = SEM_NUM_CLASSES,
    ) -> None:
        self.res = float(resolution)
        self.n = int(round(length / resolution))
        if self.n % 2:
            self.n += 1
        self.max_age = float(max_age)
        self.recenter_dist = float(recenter_dist)
        self.num_classes = int(num_classes)
        self.probs = np.zeros((self.n, self.n, self.num_classes), dtype=np.float32)
        self.weight = np.zeros((self.n, self.n), dtype=np.float32)
        self.stamp = np.full((self.n, self.n), -np.inf, dtype=np.float64)
        self.origin: Optional[np.ndarray] = None

    @property
    def length(self) -> float:
        return self.n * self.res

    def center(self) -> np.ndarray:
        return self.origin + self.length / 2.0

    def reset(self) -> None:
        self.probs.fill(0.0)
        self.weight.fill(0.0)
        self.stamp.fill(-np.inf)
        self.origin = None

    def cell_centers(self) -> Tuple[np.ndarray, np.ndarray]:
        ix = np.arange(self.n)
        xs = self.origin[0] + (ix + 0.5) * self.res
        ys = self.origin[1] + (ix + 0.5) * self.res
        return np.meshgrid(xs, ys)

    def world_to_index(self, x, y) -> Tuple[np.ndarray, np.ndarray]:
        ix = np.floor((x - self.origin[0]) / self.res).astype(np.int64)
        iy = np.floor((y - self.origin[1]) / self.res).astype(np.int64)
        return ix, iy

    def _shift_2d(self, a: np.ndarray, d: np.ndarray, fill) -> np.ndarray:
        dx, dy = int(d[0]), int(d[1])
        out = np.full_like(a, fill)
        n = self.n
        if abs(dx) >= n or abs(dy) >= n:
            return out
        out[max(0, -dy):n - max(0, dy), max(0, -dx):n - max(0, dx)] = \
            a[max(0, dy):n - max(0, -dy), max(0, dx):n - max(0, -dx)]
        return out

    def _shift_3d(self, a: np.ndarray, d: np.ndarray, fill: float = 0.0) -> np.ndarray:
        dx, dy = int(d[0]), int(d[1])
        out = np.full_like(a, fill)
        n = self.n
        if abs(dx) >= n or abs(dy) >= n:
            return out
        out[max(0, -dy):n - max(0, dy), max(0, -dx):n - max(0, dx), :] = \
            a[max(0, dy):n - max(0, -dy), max(0, dx):n - max(0, -dx), :]
        return out

    def move_to(self, x: float, y: float) -> None:
        """Re-centre on (x, y) if robot moved more than ``recenter_dist`` (matches RollingElevationMap)."""
        snap = lambda v: np.floor(v / self.res) * self.res  # noqa: E731
        new_origin = np.array([snap(x) - self.length / 2.0, snap(y) - self.length / 2.0], dtype=np.float64)
        if self.origin is None:
            self.origin = new_origin
            return
        if np.hypot(*(self.center() - (x, y))) < self.recenter_dist:
            return
        d = np.round((new_origin - self.origin) / self.res).astype(int)
        self.probs = self._shift_3d(self.probs, d, 0.0)
        self.weight = self._shift_2d(self.weight, d, 0.0)
        self.stamp = self._shift_2d(self.stamp, d, -np.inf)
        self.origin = self.origin + d * self.res

    def sync_to_origin(self, target_origin: Optional[np.ndarray]) -> None:
        """Keep cell lattice strictly aligned with a companion ``RollingElevationMap.origin``."""
        if target_origin is None:
            return
        target = np.asarray(target_origin, dtype=np.float64).copy()
        if self.origin is None:
            self.origin = target
            return
        delta = (target - self.origin) / self.res
        d = np.round(delta).astype(int)
        if d[0] != 0 or d[1] != 0:
            self.probs = self._shift_3d(self.probs, d, 0.0)
            self.weight = self._shift_2d(self.weight, d, 0.0)
            self.stamp = self._shift_2d(self.stamp, d, -np.inf)
        self.origin = target

    def apply_frame_delta(
        self,
        T_new_from_old: Optional[np.ndarray],
        rot_thresh_rad: float = 0.015,
    ) -> Tuple[str, float, float]:
        """Apply rigid 2D slip compensation matching ``RollingElevationMap.apply_frame_delta``."""
        if self.origin is None or T_new_from_old is None:
            return 'none', 0.0, 0.0
        c00, c01, tx = float(T_new_from_old[0, 0]), float(T_new_from_old[0, 1]), float(T_new_from_old[0, 3])
        c10, c11, ty = float(T_new_from_old[1, 0]), float(T_new_from_old[1, 1]), float(T_new_from_old[1, 3])
        dyaw = float(np.arctan2(c10, c00))
        cx, cy = self.center()
        cx_new = c00 * float(cx) + c01 * float(cy) + tx
        cy_new = c10 * float(cx) + c11 * float(cy) + ty
        dx = cx_new - float(cx)
        dy = cy_new - float(cy)
        if abs(dyaw) < float(rot_thresh_rad):
            if abs(dx) < 1e-6 and abs(dy) < 1e-6:
                return 'none', 0.0, 0.0
            self.origin = self.origin + np.array([dx, dy], dtype=np.float64)
            return 'translated', dx, dy

        old_origin = self.origin.copy()
        self.origin = self.origin + np.array([dx, dy], dtype=np.float64)
        X_dst, Y_dst = self.cell_centers()
        c = float(np.cos(dyaw))
        s = float(np.sin(dyaw))
        ux = X_dst - cx_new
        uy = Y_dst - cy_new
        X_old = float(cx) + c * ux + s * uy
        Y_old = float(cy) - s * ux + c * uy
        ix_src = np.floor((X_old - old_origin[0]) / self.res).astype(np.int64)
        iy_src = np.floor((Y_old - old_origin[1]) / self.res).astype(np.int64)
        inb = (ix_src >= 0) & (iy_src >= 0) & (ix_src < self.n) & (iy_src < self.n)

        new_probs = np.zeros_like(self.probs)
        new_weight = np.zeros_like(self.weight)
        new_stamp = np.full_like(self.stamp, -np.inf)
        if inb.any():
            sy = iy_src[inb]
            sx = ix_src[inb]
            new_probs[inb] = self.probs[sy, sx]
            new_weight[inb] = self.weight[sy, sx]
            new_stamp[inb] = self.stamp[sy, sx]
        self.probs = new_probs
        self.weight = new_weight
        self.stamp = new_stamp
        return 'warped', dx, dy

    def expire(self, now: float, max_age: Optional[float] = None) -> None:
        """Forget semantic cells older than ``max_age`` seconds on the motion clock."""
        age_lim = float(self.max_age if max_age is None else max_age)
        old = (float(now) - self.stamp) > age_lim
        if old.any():
            self.probs[old] = 0.0
            self.weight[old] = 0.0
            self.stamp[old] = -np.inf

    def update_from_observations(
        self,
        obs_class: np.ndarray,
        obs_conf: np.ndarray,
        stamp: float,
        *,
        temporal_decay: float = 0.88,
        max_weight: float = 8.0,
    ) -> int:
        """Fuse per-cell semantic observations ``(obs_class, obs_conf)`` into ``(probs, weight, stamp)``."""
        valid = (obs_class >= 1) & (obs_class < self.num_classes) & (obs_conf > 0.0)
        if not valid.any():
            return 0
        iy, ix = np.nonzero(valid)
        cls_v = obs_class[iy, ix].astype(np.intp)
        conf_v = np.clip(obs_conf[iy, ix].astype(np.float32), 0.0, 1.0)

        # Construct per-observation probability vector over classes 1..C-1 (sky=0 stays 0)
        n_obs = iy.size
        n_other = max(1, self.num_classes - 2)
        q = np.zeros((n_obs, self.num_classes), dtype=np.float32)
        bg = (1.0 - conf_v) / float(n_other)
        q[:, 1:] = bg[:, None]
        q[np.arange(n_obs), cls_v] = conf_v

        w_old = np.minimum(self.weight[iy, ix] * float(temporal_decay), float(max_weight))
        w_obs = np.ones(n_obs, dtype=np.float32)
        w_new = w_old + w_obs
        inv_w = 1.0 / np.maximum(w_new, 1e-6)

        self.probs[iy, ix] = (self.probs[iy, ix] * w_old[:, None] + q * w_obs[:, None]) * inv_w[:, None]
        self.weight[iy, ix] = np.minimum(w_new, float(max_weight))
        self.stamp[iy, ix] = float(stamp)
        return int(n_obs)

    def update_from_mask(
        self,
        h: np.ndarray,
        T_cam_fixed: np.ndarray,
        intrinsics: Tuple[float, float, float, float],
        class_mask: np.ndarray,
        conf_mask: np.ndarray,
        stamp: float,
        params: Optional[SemanticFusionParams] = None,
        *,
        camera_frame_is_optical: Optional[bool] = None,
        z_ground: Optional[float] = None,
        ground_normal: Optional[np.ndarray] = None,
        robot_xy: Optional[Tuple[float, float]] = None,
    ) -> int:
        """Project a 2D semantic mask onto the elevation grid and fuse into rolling probabilities."""
        if self.origin is None:
            return 0
        sp = params if params is not None else SemanticFusionParams()
        X, Y = self.cell_centers()
        obs_class, obs_conf, _ = project_elevation_to_mask(
            h, X, Y, T_cam_fixed, intrinsics, class_mask, conf_mask, sp,
            camera_frame_is_optical=camera_frame_is_optical,
            z_ground=z_ground,
            ground_normal=ground_normal,
            robot_xy=robot_xy,
        )
        return self.update_from_observations(
            obs_class, obs_conf, stamp,
            temporal_decay=sp.temporal_decay,
            max_weight=sp.max_weight,
        )

    def argmax_and_conf(self) -> Tuple[np.ndarray, np.ndarray]:
        """Return ``(sem_class int8 [n, n] with -1 unknown, sem_conf float32 [n, n])``."""
        sem_class = np.full((self.n, self.n), SEM_UNKNOWN, dtype=np.int8)
        sem_conf = np.zeros((self.n, self.n), dtype=np.float32)
        valid = self.weight > 0.0
        if valid.any():
            p_v = self.probs[valid]
            max_p = np.max(p_v, axis=-1)
            cls_v = np.argmax(p_v, axis=-1).astype(np.int8)
            good = max_p > 0.0
            if good.any():
                iy, ix = np.nonzero(valid)
                sem_class[iy[good], ix[good]] = cls_v[good]
                sem_conf[iy[good], ix[good]] = max_p[good].astype(np.float32)
        return sem_class, sem_conf


# =============================================================================
# Semantic-Geometric Traversability Fusion
# =============================================================================


def _slope_ramp(deg: np.ndarray, safe_deg: float, crit_deg: float, slope_cap: float) -> np.ndarray:
    norm = np.clip((deg - float(safe_deg)) / max(float(crit_deg) - float(safe_deg), 1e-9), 0.0, 1.0)
    return float(slope_cap) * np.where(np.isfinite(deg), norm, 0.0)


def fuse_semantic_traversability(
    layers: Dict[str, np.ndarray],
    h: np.ndarray,
    sem_class: np.ndarray,
    sem_conf: np.ndarray,
    params: TraversabilityParams,
    sem_params: Optional[SemanticFusionParams] = None,
) -> Dict[str, np.ndarray]:
    """Fuse rolling 7-class semantics with analytical geometric traversability layers.

    Analytical safety limits remain supreme: ``dropoff_lethal``, ``cliff_lethal``, and sheer
    walls (``>= 50 deg``) ALWAYS remain lethal ``100`` regardless of semantic prediction.

    Returns a new layers dict containing all keys of ``compute_traversability`` plus:
    ``'semantic_lethal'``, ``'compliant_veg_mask'``, ``'sem_class'``, and ``'sem_conf'``.
    """
    sp = sem_params if sem_params is not None else SemanticFusionParams()

    cost = layers['cost'].astype(np.int16).copy()
    obst_cost = layers['obstacle_cost'].astype(np.int16).copy()
    terr_cost = layers['terrain_cost'].astype(np.int16).copy()
    slope = layers['slope_deg']
    step = layers['step']
    dropoff_lethal = np.asarray(layers['dropoff_lethal'], dtype=bool)
    cliff_lethal = np.asarray(layers.get('cliff_lethal', np.zeros(h.shape, dtype=bool)), dtype=bool)
    plane_ok = np.asarray(layers['plane_ok'], dtype=bool)

    sem_c = np.asarray(sem_class, dtype=np.int8)
    sem_p = np.asarray(sem_conf, dtype=np.float32)

    step_lethal = np.nan_to_num(step, nan=0.0) >= float(params.step_critical)
    wall_deg = max(50.0, 2.0 * float(params.slope_critical_deg))
    slope_cap = float(np.clip(params.slope_max_cost, 0, 98))

    # Underlying terrain slope via robust median gradient (immune to sharp grass step edges,
    # while accurately reporting true steep hillsides and sheer >= 50 deg cliffs/walls).
    robust_slope = layers.get('robust_slope_deg')
    if robust_slope is None:
        gx, gy = robust_gradient(h, params.resolution, params.plane_radius)
        robust_slope = np.degrees(np.arctan(np.hypot(gx, gy)))
    else:
        robust_slope = np.asarray(robust_slope)
    underlying_slope = np.where(
        np.isfinite(robust_slope),
        np.where(np.isfinite(slope), np.minimum(slope, robust_slope), robust_slope),
        slope,
    )

    # Rule 1: Hard geometric safety shield (NEVER relaxed by any semantic class)
    # - dropoff_lethal / cliff_lethal are always lethal, EXCEPT on a continuous fully-observed
    #   smooth_trail road whose downhill slope lies inside the +2 deg road hysteresis band
    #   (where detect_dropoffs' polar ray check fires solely because tan(24 deg) >= tan(23 deg)
    #   with zero occlusion gap, zero step, and cliff_lethal=False).
    sheer_wall = np.nan_to_num(underlying_slope, nan=0.0) >= wall_deg
    non_compliant_wall = np.nan_to_num(slope, nan=0.0) >= wall_deg

    crit_trail = float(params.slope_critical_deg) + float(sp.smooth_trail_slope_bonus_deg)
    has_trail = np.any((sem_c == SEM_SMOOTH_TRAIL) & (sem_p >= float(sp.smooth_trail_min_conf)))
    if has_trail:
        nan_h = ~np.isfinite(h)
        near_nan = _dilate_bool_square(nan_h, 2) if nan_h.any() else nan_h
    else:
        near_nan = np.zeros(h.shape, dtype=bool)
    continuous_trail_hysteresis = (
        (sem_c == SEM_SMOOTH_TRAIL)
        & (sem_p >= float(sp.smooth_trail_min_conf))
        & plane_ok
        & (~cliff_lethal)
        & (~step_lethal)
        & (~near_nan)
        # A polar lip can be flagged even on a flat approach. Only exempt
        # a continuous ramp confirmed independently by the local gradient.
        & (robust_slope >= params.slope_critical_deg)
        & (robust_slope < crit_trail)
        & (slope >= params.slope_critical_deg)
        & np.isfinite(slope)
        & (slope < crit_trail)
    )
    effective_dropoff = dropoff_lethal & (~continuous_trail_hysteresis)
    geo_shield = effective_dropoff | cliff_lethal | sheer_wall

    semantic_lethal = np.zeros(h.shape, dtype=bool)
    compliant_veg_mask = np.zeros(h.shape, dtype=bool)

    # Rule 5: smooth_trail (1) — base cost 0 + road critical-slope hysteresis (+2.0 deg)
    is_trail = (
        (sem_c == SEM_SMOOTH_TRAIL)
        & (sem_p >= float(sp.smooth_trail_min_conf))
        & (~geo_shield)
        & (~non_compliant_wall)
        & (~step_lethal)
    )
    if is_trail.any():
        trail_ok = is_trail & plane_ok & np.isfinite(slope) & (slope < crit_trail)
        if trail_ok.any():
            c_trail = np.round(_slope_ramp(slope, params.slope_safe_deg, crit_trail, slope_cap)).astype(np.int16)
            cost[trail_ok] = c_trail[trail_ok]
            terr_cost[trail_ok] = c_trail[trail_ok]

    # Rule 6: traversable_ground (2) — small +10 base cost (clamped <= slope_max_cost)
    is_ground = (
        (sem_c == SEM_TRAVERSABLE_GROUND)
        & (sem_p >= float(sp.traversable_ground_min_conf))
        & (~geo_shield)
        & (~non_compliant_wall)
    )
    if is_ground.any():
        bonus = int(sp.traversable_ground_cost_bonus)
        cap_i = int(round(slope_cap))
        g_cost = is_ground & (cost >= 0) & (cost < 100)
        if g_cost.any():
            cost[g_cost] = np.minimum(cost[g_cost] + bonus, cap_i)
        g_terr = is_ground & (terr_cost >= 0) & (terr_cost < 90)
        if g_terr.any():
            terr_cost[g_terr] = np.minimum(terr_cost[g_terr] + bonus, cap_i)

    # Rule 3: compliant_vegetation (3) — relax step_lethal on pliable tall grass <= 0.40 m
    is_comp = (
        (sem_c == SEM_COMPLIANT_VEGETATION)
        & (sem_p >= float(sp.compliant_min_conf))
        & (~geo_shield)
    )
    if is_comp.any():
        # Local ground reference height is only needed for compliant vegetation.
        k_gnd = max(2, int(round(max(float(params.plane_radius), 0.25) / float(params.resolution))))
        local_gnd = _local_min_height(h, k=k_gnd)
        h_above_gnd = np.where(np.isfinite(h) & np.isfinite(local_gnd), h - local_gnd, 0.0)
        # Include step height itself so a ground cell at a wall base cannot look like short grass.
        protrusion_h = np.maximum(np.nan_to_num(step, nan=0.0), np.maximum(h_above_gnd, 0.0))
        veg_cost = int(np.clip(sp.compliant_veg_cost, 0, 98))
        u_slope_safe = np.isfinite(underlying_slope) & (underlying_slope < params.slope_critical_deg)
        height_ok = protrusion_h <= float(sp.max_compliant_height_m)

        # Relax step_lethal on compliant tall grass while preserving hard safety limits
        relax = is_comp & step_lethal & u_slope_safe & height_ok
        if relax.any():
            u_slope_cost = np.round(
                _slope_ramp(underlying_slope, params.slope_safe_deg, params.slope_critical_deg, slope_cap)
            ).astype(np.int16)
            new_c = np.maximum(u_slope_cost, veg_cost)
            cost[relax] = new_c[relax]
            obst_cost[relax] = 0
            terr_cost[relax] = new_c[relax]
            compliant_veg_mask[relax] = True

        # Non-lethal compliant vegetation (e.g. grass interior): apply floor cost 38 & speed-cap mask
        comp_non_lethal = is_comp & (~step_lethal) & (~non_compliant_wall) & (cost >= 0) & (cost < 100)
        if comp_non_lethal.any():
            cost[comp_non_lethal] = np.maximum(cost[comp_non_lethal], veg_cost)
            terr_m = comp_non_lethal & (terr_cost >= 0) & (terr_cost < 90)
            terr_cost[terr_m] = np.maximum(terr_cost[terr_m], veg_cost)
            compliant_veg_mask[comp_non_lethal] = True

    # Rule 4: high_resistance (4) — mud/puddle/loose scree -> cost >= 74, -1.0 deg stricter slope
    is_mud = (
        (sem_c == SEM_HIGH_RESISTANCE)
        & (sem_p >= float(sp.high_resistance_min_conf))
        & (~geo_shield)
    )
    if is_mud.any():
        mud_cost = int(np.clip(sp.high_resistance_cost, 0, 98))
        crit_mud = max(float(params.slope_safe_deg) + 1.0,
                       float(params.slope_critical_deg) - float(sp.high_resistance_slope_penalty_deg))
        mud_steep = is_mud & plane_ok & np.isfinite(slope) & (slope >= crit_mud)
        if mud_steep.any():
            cost[mud_steep] = 100
            terr_cost[mud_steep] = np.maximum(terr_cost[mud_steep], 90)

        mud_passable = is_mud & (~mud_steep) & (cost < 100)
        if mud_passable.any():
            # Also promote NaN-elevation mud cells filled via flat-plane raycast (-1 -> 74)
            was_unk = mud_passable & (cost < 0)
            cost[mud_passable] = np.maximum(cost[mud_passable], mud_cost)
            terr_cost[mud_passable] = np.maximum(terr_cost[mud_passable], mud_cost)
            if was_unk.any():
                obst_cost[was_unk] = 0

    # Rule 7: rigid_obstacle (6) — reinforces step_lethal; elevated step >= 0.03 m -> lethal 100
    is_rigid = (sem_c == SEM_RIGID_OBSTACLE) & (sem_p >= float(sp.rigid_obstacle_min_conf))
    if is_rigid.any():
        elev_rigid = is_rigid & (np.nan_to_num(step, nan=0.0) >= float(sp.rigid_obstacle_min_step_m))
        if elev_rigid.any():
            cost[elev_rigid] = 100
            obst_cost[elev_rigid] = 100

    # Rule 2: water_hazard (5) — lethal 100 everywhere (even flat water or NaN-elevation raycast!)
    is_water = (sem_c == SEM_WATER_HAZARD) & (sem_p >= float(sp.water_min_conf))
    if is_water.any():
        cost[is_water] = 100
        obst_cost[is_water] = 100
        terr_cost[is_water] = 100
        semantic_lethal[is_water] = True
        compliant_veg_mask[is_water] = False

    # Final hard geometric safety shield re-assertion
    if geo_shield.any():
        cost[geo_shield] = 100
        obst_cost[geo_shield] = 100
        terr_cost[geo_shield] = np.maximum(terr_cost[geo_shield], 90)
        compliant_veg_mask[geo_shield] = False

    out = dict(layers)
    out['cost'] = cost.astype(np.int8)
    out['obstacle_cost'] = obst_cost.astype(np.int8)
    out['terrain_cost'] = terr_cost.astype(np.int8)
    out['semantic_lethal'] = semantic_lethal
    out['compliant_veg_mask'] = compliant_veg_mask
    out['sem_class'] = sem_c
    out['sem_conf'] = sem_p
    return out


def semantic_speed_limit(
    compliant_veg_mask: np.ndarray,
    sem_class: np.ndarray,
    sem_conf: np.ndarray,
    origin: np.ndarray,
    res: float,
    pose: Tuple[float, float, float],
    vx: float,
    wz: float,
    *,
    lookahead: float = 1.0,
    max_speed: float = 0.65,
    compliant_veg_max_speed: float = 0.30,
    high_resistance_min_conf: float = 0.50,
    track: float = 0.175,
) -> float:
    """Cap forward driving speed when the lookahead arc crosses compliant tall grass or mud."""
    if vx <= 0.0 or origin is None:
        return float(max_speed)
    slow_mask = np.asarray(compliant_veg_mask, dtype=bool) | (
        (np.asarray(sem_class, dtype=np.int8) == SEM_HIGH_RESISTANCE)
        & (np.asarray(sem_conf, dtype=np.float32) >= float(high_resistance_min_conf))
    )
    if not slow_mask.any():
        return float(max_speed)

    ny, nx = slow_mask.shape
    half = 0.5 * float(track)
    x0, y0 = float(origin[0]), float(origin[1])
    inv_res = 1.0 / float(res)
    for share in (1.0, 0.5, 0.0):
        s, xy, heading = drive_ahead(pose, share * float(wz) / max(float(vx), 0.05), float(lookahead), behind=0.15)
        keep = (s >= -0.15) & (s <= float(lookahead))
        if not keep.any():
            continue
        xy_k = xy[keep]
        hd_k = heading[keep]
        normal = np.stack([-np.sin(hd_k), np.cos(hd_k)], axis=1)
        for offset in (-half, 0.0, half):
            pts = xy_k + offset * normal
            ix = np.floor((pts[:, 0] - x0) * inv_res).astype(np.int64)
            iy = np.floor((pts[:, 1] - y0) * inv_res).astype(np.int64)
            inb = (ix >= 0) & (iy >= 0) & (ix < nx) & (iy < ny)
            if inb.any() and slow_mask[iy[inb], ix[inb]].any():
                return float(min(max_speed, compliant_veg_max_speed))
    return float(max_speed)
