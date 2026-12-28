"""Unit tests for pure-NumPy semantic-geometric projection, rolling grid, fusion, and CPU mock inference.

Run (strictly CPU-only, zero GPU / PyTorch):
  python3 -m pytest -q src/ugv_main/ugv_traversability/test/test_semantic_fusion.py
"""

import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from ugv_traversability.cloud_utils import rpy_to_rot  # noqa: E402
from ugv_traversability.elevation_map import RollingCostGrid, RollingElevationMap  # noqa: E402
from ugv_traversability.features import TraversabilityParams, compute_traversability  # noqa: E402
from ugv_traversability.semantic_fusion import (  # noqa: E402
    SEM_COMPLIANT_VEGETATION,
    SEM_HIGH_RESISTANCE,
    SEM_RIGID_OBSTACLE,
    SEM_SKY_VOID,
    SEM_SMOOTH_TRAIL,
    SEM_TRAVERSABLE_GROUND,
    SEM_UNKNOWN,
    SEM_WATER_HAZARD,
    RollingSemanticGrid,
    SemanticFusionParams,
    fuse_semantic_traversability,
    pack_semantic_mask_8uc2,
    project_elevation_to_mask,
    scale_intrinsics,
    semantic_speed_limit,
    unpack_semantic_mask_8uc2,
)
from ugv_traversability.semantic_fusion import _dilate_bool_square, _local_min_height  # noqa: E402
import ugv_traversability.semantic_fusion as semantic_fusion_module  # noqa: E402
from ugv_traversability.semantic_segmentation_node import (  # noqa: E402
    MockSegmenter,
    build_runtime_segmenter,
    render_semantic_overlay,
    ros_image_to_numpy,
    run_segmenter_on_frame,
)

RES = 0.05


def _make_grid(n=100, res=RES):
    c = (np.arange(n) - n / 2.0 + 0.5) * res
    return np.meshgrid(c, c)  # X[iy, ix], Y[iy, ix]


def _ugv_pro_audio_T_base_cam_optical():
    """Exact URDF transform base_footprint -> 3d_camera_link (rpy=(-pi/2, 0, -pi/2), optical axes)."""
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = rpy_to_rot(-0.5 * math.pi, 0.0, -0.5 * math.pi)
    T[:3, 3] = (0.06577, 0.0, 0.101953)
    return T


def _ugv_pro_audio_T_base_cam_robotics():
    """Exact SDF transform base_footprint -> 3d_camera_link (rpy=(0, 0, 0), +X forward robotics axes)."""
    T = np.eye(4, dtype=np.float64)
    T[:3, 3] = (0.06577, 0.0, 0.101953)
    return T


def _default_intrinsics(w=320, h=240, hfov=1.02974):
    fx = (0.5 * w) / math.tan(0.5 * hfov)
    fy = fx
    cx = 0.5 * w
    cy = 0.5 * h
    return (fx, fy, cx, cy)


def test_separable_neighborhood_helpers_match_square_reference():
    rng = np.random.default_rng(41)
    h = rng.normal(size=(17, 23))
    h[rng.random(h.shape) < 0.28] = np.nan
    k = 4
    ref_min = np.full(h.shape, np.inf)
    for dy in range(-k, k + 1):
        for dx in range(-k, k + 1):
            shifted = np.full(h.shape, np.nan)
            ys = slice(max(0, dy), min(h.shape[0], h.shape[0] + dy))
            xs = slice(max(0, dx), min(h.shape[1], h.shape[1] + dx))
            sy = slice(max(0, -dy), min(h.shape[0], h.shape[0] - dy))
            sx = slice(max(0, -dx), min(h.shape[1], h.shape[1] - dx))
            shifted[ys, xs] = h[sy, sx]
            ref_min = np.minimum(ref_min, np.where(np.isfinite(shifted), shifted, np.inf))
    ref_min[~np.isfinite(ref_min)] = np.nan
    np.testing.assert_allclose(_local_min_height(h, k), ref_min, equal_nan=True)

    nan_mask = ~np.isfinite(h)
    ref_dilated = nan_mask.copy()
    for dy in range(-2, 3):
        for dx in range(-2, 3):
            shifted = np.ones(h.shape, dtype=bool)
            ys = slice(max(0, dy), min(h.shape[0], h.shape[0] + dy))
            xs = slice(max(0, dx), min(h.shape[1], h.shape[1] + dx))
            sy = slice(max(0, -dy), min(h.shape[0], h.shape[0] - dy))
            sx = slice(max(0, -dx), min(h.shape[1], h.shape[1] - dx))
            shifted[ys, xs] = nan_mask[sy, sx]
            ref_dilated |= shifted
    np.testing.assert_array_equal(_dilate_bool_square(nan_mask, 2), ref_dilated)


def test_fusion_reuses_precomputed_robust_slope(monkeypatch):
    h = np.zeros((32, 32), dtype=np.float32)
    X, Y = _make_grid(n=32)
    params = TraversabilityParams()
    layers = compute_traversability(h, params, X=X, Y=Y)
    layers['robust_slope_deg'] = np.zeros_like(h)

    def unexpected_gradient(*_args, **_kwargs):
        raise AssertionError('fusion recomputed robust slope despite a supplied layer')

    monkeypatch.setattr(semantic_fusion_module, 'robust_gradient', unexpected_gradient)
    cls = np.full(h.shape, SEM_TRAVERSABLE_GROUND, dtype=np.int8)
    conf = np.full(h.shape, 0.9, dtype=np.float32)
    result = fuse_semantic_traversability(layers, h, cls, conf, params)
    assert result['cost'].shape == h.shape


# -----------------------------------------------------------------------------
# 1. 3D-to-2D projection accuracy (optical & robotics conventions) + Z-buffer
# -----------------------------------------------------------------------------


def test_projection_accuracy_optical_and_robotics_conventions():
    """Known 3D elevation cells project to exact (u, v) pixels under both URDF optical and SDF robotics axes."""
    X, Y = _make_grid(n=120)
    h = np.zeros_like(X)  # flat ground z=0
    H_img, W_img = 240, 320
    intr = _default_intrinsics(W_img, H_img)
    fx, fy, cx, cy = intr

    # Camera at robot pose (0, 0, 0) in fixed_frame
    T_fixed_cam_opt = _ugv_pro_audio_T_base_cam_optical()
    T_cam_fixed_opt = np.linalg.inv(T_fixed_cam_opt)

    T_fixed_cam_rob = _ugv_pro_audio_T_base_cam_robotics()
    T_cam_fixed_rob = np.linalg.inv(T_fixed_cam_rob)

    # Pick 3 ground test cells ahead: center-ahead, right-ahead (y < 0), left-ahead (y > 0)
    targets = [
        (2.025, 0.025, SEM_SMOOTH_TRAIL, 0.92),
        (2.025, -0.525, SEM_HIGH_RESISTANCE, 0.84),
        (2.025, 0.525, SEM_COMPLIANT_VEGETATION, 0.88),
    ]
    cls_mask = np.zeros((H_img, W_img), dtype=np.uint8)
    conf_mask = np.zeros((H_img, W_img), dtype=np.float32)

    expected_uv = []
    for wx, wy, cid, conf in targets:
        p_opt = T_cam_fixed_opt[:3, :3] @ np.array([wx, wy, 0.0]) + T_cam_fixed_opt[:3, 3]
        # Verify optical axis semantics: +Z forward, +X right (-Y base), +Y down (-Z base)
        assert p_opt[2] == pytest.approx(wx - 0.06577, abs=1e-6)
        assert p_opt[0] == pytest.approx(-wy, abs=1e-6)
        assert p_opt[1] == pytest.approx(0.101953, abs=1e-6)
        u = int(round(fx * p_opt[0] / p_opt[2] + cx))
        v = int(round(fy * p_opt[1] / p_opt[2] + cy))
        assert 0 <= u < W_img and 0 <= v < H_img
        expected_uv.append((u, v))
        # Paint a 3x3 pixel patch at exact projected (u, v)
        cls_mask[v - 1:v + 2, u - 1:u + 2] = cid
        conf_mask[v - 1:v + 2, u - 1:u + 2] = conf

    # Verify right-ahead projects to u > cx and left-ahead projects to u < cx, ground below horizon v > cy
    assert expected_uv[1][0] > cx and expected_uv[2][0] < cx
    assert all(v > cy for _, v in expected_uv)

    sp = SemanticFusionParams(camera_frame_is_optical=True)
    obs_c_opt, obs_p_opt, _ = project_elevation_to_mask(
        h, X, Y, T_cam_fixed_opt, intr, cls_mask, conf_mask, sp, camera_frame_is_optical=True,
    )
    obs_c_rob, obs_p_rob, _ = project_elevation_to_mask(
        h, X, Y, T_cam_fixed_rob, intr, cls_mask, conf_mask, sp, camera_frame_is_optical=False,
    )
    # Optical URDF and robotics SDF projections must be bit-identical
    assert np.array_equal(obs_c_opt, obs_c_rob)
    np.testing.assert_allclose(obs_p_opt, obs_p_rob, atol=1e-6)

    for wx, wy, cid, conf in targets:
        ix = int(np.argmin(np.abs(X[0] - wx)))
        iy = int(np.argmin(np.abs(Y[:, 0] - wy)))
        assert obs_c_opt[iy, ix] == cid
        assert obs_p_opt[iy, ix] == pytest.approx(conf, abs=1e-5)

    # Cells behind the camera (X < 0) stay unknown (-1)
    assert (obs_c_opt[:, X[0] < 0.0] == SEM_UNKNOWN).all()


def test_z_buffer_occlusion_prevents_trunk_painting_ground_behind():
    """A foreground tree trunk at x=1.5 m must NOT paint rigid_obstacle onto flat ground behind it at x=3.0 m."""
    X, Y = _make_grid(n=160)  # [-4, 4] m
    h = np.zeros_like(X)
    # Place a 0.35 m tall, 0.25 m wide tree trunk at x in [1.4, 1.65], y in [-0.15, 0.15]
    trunk = (X >= 1.40) & (X <= 1.65) & (np.abs(Y) <= 0.15)
    h[trunk] = 0.35

    H_img, W_img = 240, 320
    intr = _default_intrinsics(W_img, H_img)
    fx, fy, cx, cy = intr
    T_cam_fixed = np.linalg.inv(_ugv_pro_audio_T_base_cam_optical())

    # Paint the trunk's silhouette in the RGB mask as rigid_obstacle (6), rest of ground as smooth_trail (1)
    cls_mask = np.full((H_img, W_img), SEM_SMOOTH_TRAIL, dtype=np.uint8)
    cls_mask[: H_img // 2, :] = SEM_SKY_VOID
    conf_mask = np.full((H_img, W_img), 0.90, dtype=np.float32)

    # Compute trunk pixel bounds [u_min..u_max, v_top..v_base]
    u_min, u_max = W_img, 0
    v_min, v_max = H_img, 0
    for wx in (1.40, 1.65):
        for wy in (-0.15, 0.15):
            for wz in (0.0, 0.35):
                p = T_cam_fixed[:3, :3] @ np.array([wx, wy, wz]) + T_cam_fixed[:3, 3]
                u = int(round(fx * p[0] / p[2] + cx))
                v = int(round(fy * p[1] / p[2] + cy))
                u_min, u_max = min(u_min, u), max(u_max, u)
                v_min, v_max = min(v_min, v), max(v_max, v)
    cls_mask[max(0, v_min):min(H_img, v_max + 1), max(0, u_min):min(W_img, u_max + 1)] = SEM_RIGID_OBSTACLE
    conf_mask[max(0, v_min):min(H_img, v_max + 1), max(0, u_min):min(W_img, u_max + 1)] = 0.95

    obs_c, _, _ = project_elevation_to_mask(
        h, X, Y, T_cam_fixed, intr, cls_mask, conf_mask,
        SemanticFusionParams(z_buffer_tol=0.25, z_buffer_bin_px=2),
        z_ground=0.0,
    )

    # Foreground trunk front cells receive rigid_obstacle (6)
    front_trunk = (X >= 1.40) & (X <= 1.50) & (np.abs(Y) <= 0.10)
    assert (obs_c[front_trunk] == SEM_RIGID_OBSTACLE).mean() > 0.8

    # Flat ground directly behind the trunk at x=2.6..3.4, |y| <= 0.10 MUST NOT be painted rigid_obstacle!
    behind_trunk = (X >= 2.60) & (X <= 3.40) & (np.abs(Y) <= 0.10)
    assert not (obs_c[behind_trunk] == SEM_RIGID_OBSTACLE).any(), (
        f'Z-buffer failed: {(obs_c[behind_trunk] == SEM_RIGID_OBSTACLE).sum()} background cells painted rigid_obstacle!'
    )

    # Unoccluded flat ground beside the trunk (y = 0.6..1.0 m) STILL gets smooth_trail (1)
    beside = (X >= 2.0) & (X <= 2.8) & (Y >= 0.5) & (Y <= 0.9)
    assert (obs_c[beside] == SEM_SMOOTH_TRAIL).mean() > 0.9


# -----------------------------------------------------------------------------
# 2. Flat-plane raycast fallback for NaN-elevation specular water / mud
# -----------------------------------------------------------------------------


def test_flat_plane_fallback_marks_nan_lake_water_and_promotes_lethal():
    """Specular lake cells with NaN elevation are still marked water_hazard via flat-plane raycast -> lethal 100."""
    X, Y = _make_grid(n=160)  # [-4, 4] m
    h = np.zeros_like(X)
    # Shore ends at x = 1.5 m; beyond x > 1.5 m lidar returns drop out (NaN lake surface)
    h[X > 1.5] = np.nan

    H_img, W_img = 240, 320
    intr = _default_intrinsics(W_img, H_img)
    fx, fy, cx, cy = intr
    T_cam_fixed = np.linalg.inv(_ugv_pro_audio_T_base_cam_optical())

    # Paint continuous lake & low-conf water regions in the RGB mask via inverse ground-plane projection
    cls_mask = np.zeros((H_img, W_img), dtype=np.uint8)
    conf_mask = np.zeros((H_img, W_img), dtype=np.float32)
    T_fixed_cam = _ugv_pro_audio_T_base_cam_optical()
    cam_O = T_fixed_cam[:3, 3]
    R_fc = T_fixed_cam[:3, :3]
    uu, vv = np.meshgrid(np.arange(W_img, dtype=np.float64), np.arange(H_img, dtype=np.float64))
    d_opt = np.stack([(uu - cx) / fx, (vv - cy) / fy, np.ones_like(uu)], axis=-1)
    d_fix = d_opt @ R_fc.T
    valid_ray = d_fix[..., 2] < -1e-4
    t_hit = np.where(valid_ray, -cam_O[2] / np.where(valid_ray, d_fix[..., 2], -1.0), -1.0)
    hx = cam_O[0] + t_hit * d_fix[..., 0]
    hy = cam_O[1] + t_hit * d_fix[..., 1]

    lake_px = valid_ray & (t_hit > 0.0) & (hx >= 1.75) & (hx <= 3.65) & (np.abs(hy) <= 0.85)
    cls_mask[lake_px] = SEM_WATER_HAZARD
    conf_mask[lake_px] = 0.85

    low_px = valid_ray & (t_hit > 0.0) & (hx >= 1.8) & (hx <= 3.0) & (hy >= 1.0) & (hy <= 1.5)
    cls_mask[low_px] = SEM_WATER_HAZARD
    conf_mask[low_px] = 0.40  # below plane_fallback_min_conf (0.65)

    sp = SemanticFusionParams()
    obs_c, obs_p, obs_fb = project_elevation_to_mask(
        h, X, Y, T_cam_fixed, intr, cls_mask, conf_mask, sp, z_ground=0.0, robot_xy=(0.0, 0.0),
    )

    lake_core = (X >= 2.0) & (X <= 3.4) & (np.abs(Y) <= 0.6)
    assert np.isnan(h[lake_core]).all()
    assert (obs_c[lake_core] == SEM_WATER_HAZARD).mean() > 0.90
    assert obs_fb[lake_core].mean() > 0.90

    # Low-confidence patch must NOT trigger flat-plane fallback
    low_conf_zone = (X >= 2.0) & (X <= 2.8) & (Y >= 1.1) & (Y <= 1.4)
    assert not (obs_c[low_conf_zone] == SEM_WATER_HAZARD).any()

    # Fuse into geometric layers: NaN lake cells become lethal 100 + semantic_lethal=True!
    p_geo = TraversabilityParams(slope_critical_deg=23.0, step_outlier_trim=1)
    geo = compute_traversability(h, p_geo, sensor_xy=(0.0, 0.0), X=X, Y=Y)
    assert (geo['cost'][lake_core] == -1).all()  # pure geometry is completely blind!

    fused = fuse_semantic_traversability(geo, h, obs_c, obs_p, p_geo, sp)
    marked = lake_core & (obs_c == SEM_WATER_HAZARD)
    assert (fused['cost'][marked] == 100).all()
    assert (fused['obstacle_cost'][marked] == 100).all()
    assert (fused['terrain_cost'][marked] == 100).all()
    assert fused['semantic_lethal'][marked].all()


# -----------------------------------------------------------------------------
# 3. Tall grass relaxation vs Hard Geometric Safety Shield
# -----------------------------------------------------------------------------


def test_compliant_tall_grass_relaxation_and_safety_shield_invariants():
    """20 cm tall grass relaxes step_lethal -> cost 38 / obstacle_cost 0 / compliant_veg_mask=True,
    while 60 cm wall, drop-off, steep cliff, and 30 deg hillside stay strictly lethal 100!"""
    p_geo = TraversabilityParams(slope_critical_deg=23.0, step_outlier_trim=1)
    sp = SemanticFusionParams()

    # A) 20 cm tall grass patch on flat ground -> RELAXED (front entry border has step_lethal & ~dropoff_lethal)
    X, Y = _make_grid(n=100)
    h_grass = np.zeros_like(X)
    grass_patch = (X >= 0.5) & (X <= 1.5) & (np.abs(Y) <= 0.8)
    h_grass[grass_patch] = 0.20

    geo = compute_traversability(h_grass, p_geo, sensor_xy=(0.0, 0.0), X=X, Y=Y)
    border = (X >= 0.40) & (X <= 0.60) & (np.abs(Y) <= 0.35)
    assert not geo['dropoff_lethal'][border].any()
    assert (geo['cost'][border] == 100).mean() > 0.8
    assert (geo['obstacle_cost'][border] == 100).mean() > 0.8

    sem_c = np.full(h_grass.shape, SEM_TRAVERSABLE_GROUND, dtype=np.int8)
    sem_p = np.full(h_grass.shape, 0.85, dtype=np.float32)
    grass_sem = (X >= 0.35) & (X <= 1.65) & (np.abs(Y) <= 0.90)
    sem_c[grass_sem] = SEM_COMPLIANT_VEGETATION

    fused = fuse_semantic_traversability(geo, h_grass, sem_c, sem_p, p_geo, sp)
    assert (fused['cost'][border] == 38).all(), np.unique(fused['cost'][border])
    assert (fused['obstacle_cost'][border] == 0).all()
    assert (fused['terrain_cost'][border] == 38).all()
    assert fused['compliant_veg_mask'][border].all()

    # B) 60 cm tall rigid wall MISLABELED as compliant_vegetation (conf 0.99) -> MUST STAY LETHAL 100!
    h_wall = np.zeros_like(X)
    h_wall[X >= 0.5] = 0.60
    geo_w = compute_traversability(h_wall, p_geo, sensor_xy=(0.0, 0.0), X=X, Y=Y)
    sem_all_veg = np.full(h_wall.shape, SEM_COMPLIANT_VEGETATION, dtype=np.int8)
    sem_hi_conf = np.full(h_wall.shape, 0.99, dtype=np.float32)
    fused_w = fuse_semantic_traversability(geo_w, h_wall, sem_all_veg, sem_hi_conf, p_geo, sp)
    wall_edge = (X >= 0.44) & (X <= 0.56) & (np.abs(Y) <= 0.5)
    assert (fused_w['cost'][wall_edge] == 100).all()
    assert (fused_w['obstacle_cost'][wall_edge] == 100).all()
    assert not fused_w['compliant_veg_mask'][wall_edge].any()

    # C) Occluded cliff drop-off MISLABELED as compliant_vegetation -> MUST STAY LETHAL 100!
    h_cliff = np.zeros_like(X)
    h_cliff[(X > 0.80) & (X < 1.60)] = np.nan
    h_cliff[X >= 1.60] = -1.00
    geo_c = compute_traversability(h_cliff, p_geo, sensor_xy=(0.0, 0.0), X=X, Y=Y)
    assert geo_c['dropoff_lethal'].any()
    fused_c = fuse_semantic_traversability(geo_c, h_cliff, sem_all_veg, sem_hi_conf, p_geo, sp)
    drop_cells = geo_c['dropoff_lethal']
    assert (fused_c['cost'][drop_cells] == 100).all()
    assert (fused_c['obstacle_cost'][drop_cells] == 100).all()
    assert not fused_c['compliant_veg_mask'][drop_cells].any()

    # D) Steep 55 deg wall & 30 deg hillside MISLABELED as compliant_vegetation -> MUST STAY LETHAL 100!
    for deg in (30.0, 55.0):
        h_steep = np.tan(np.radians(deg)) * X
        h_steep[grass_patch] += 0.15  # grass sitting on steep hillside
        geo_s = compute_traversability(h_steep, p_geo, sensor_xy=(0.0, 0.0), X=X, Y=Y)
        fused_s = fuse_semantic_traversability(geo_s, h_steep, sem_all_veg, sem_hi_conf, p_geo, sp)
        core = (np.abs(X) <= 1.2) & (np.abs(Y) <= 1.2)
        assert (fused_s['cost'][core] == 100).all()
        if deg >= 50.0:
            assert (fused_s['obstacle_cost'][core] == 100).all()


# -----------------------------------------------------------------------------
# 4. Water hazard, mud (high_resistance), smooth_trail, traversable_ground, rigid_obstacle
# -----------------------------------------------------------------------------


def test_flat_water_hazard_and_driven_ok_override_in_global_cost_grid():
    """Flat water (slope=0, step=0) becomes lethal 100 + semantic_lethal=True and overrides driven_ok."""
    X, Y = _make_grid(n=80)
    h = np.zeros_like(X)
    p_geo = TraversabilityParams(slope_critical_deg=23.0, step_outlier_trim=1)
    geo = compute_traversability(h, p_geo)
    assert (geo['cost'][10:-10, 10:-10] == 0).all()

    sem_c = np.full(h.shape, SEM_SMOOTH_TRAIL, dtype=np.int8)
    sem_p = np.full(h.shape, 0.80, dtype=np.float32)
    water_zone = (X >= 0.4) & (X <= 1.2) & (np.abs(Y) <= 0.6)
    sem_c[water_zone] = SEM_WATER_HAZARD

    fused = fuse_semantic_traversability(geo, h, sem_c, sem_p, p_geo, SemanticFusionParams())
    assert (fused['cost'][water_zone] == 100).all()
    assert (fused['obstacle_cost'][water_zone] == 100).all()
    assert (fused['terrain_cost'][water_zone] == 100).all()
    assert fused['semantic_lethal'][water_zone].all()

    # RollingCostGrid: driven_ok protects dry road from noisy slope scans, NOT confirmed water_hazard!
    g = RollingCostGrid(length=20.0, resolution=0.20, recenter_dist=5.0, max_cost=90,
                        lethal_confirm_hits=4, driven_max_cost=78)
    g.move_to(0.0, 0.0)
    # Mark both dry road (x=-0.8, y=0) and water zone (x=0.8, y=0) as driven_ok
    g.mark_driven(-0.8, 0.0, radius=0.30)
    g.mark_driven(0.8, 0.0, radius=0.30)

    # Dry road gets 6 noisy lethal slope scans (hard_lethal_mask=False) -> stays protected <= 78!
    noisy_slope_cost = np.full_like(X, 90, dtype=np.int8)
    noisy_lethal = np.ones_like(X, dtype=bool)
    dry_mask = np.zeros_like(X, dtype=bool)
    for _ in range(6):
        g.update_from_local(X, Y, noisy_slope_cost, lethal_mask=noisy_lethal, hard_lethal_mask=dry_mask)
    ix_dry = int(np.floor((-0.8 - g.origin[0]) / g.res))
    iy_mid = int(np.floor((0.0 - g.origin[1]) / g.res))
    assert g.driven_ok[iy_mid, ix_dry] and g.data[iy_mid, ix_dry] <= 78

    # Water zone gets 4 confirmed water_hazard scans (hard_lethal_mask=semantic_lethal) -> graduates to 100!
    for _ in range(4):
        g.update_from_local(
            X, Y, fused['terrain_cost'],
            lethal_mask=fused['semantic_lethal'],
            hard_lethal_mask=fused['semantic_lethal'],
        )
    ix_w = int(np.floor((0.8 - g.origin[0]) / g.res))
    assert g.data[iy_mid, ix_w] == 100
    assert not g.driven_ok[iy_mid, ix_w]


def test_mud_high_resistance_cost_and_stricter_slope():
    """Mud/high_resistance raises non-lethal cost to 74 (>55 goal cap, <87 path cap) and tightens slope by -1 deg."""
    X, Y = _make_grid(n=80)
    p_geo = TraversabilityParams(slope_safe_deg=8.0, slope_critical_deg=23.0, slope_max_cost=82)
    sp = SemanticFusionParams()

    # Flat mud -> cost 74, terrain_cost 74, obstacle_cost 0
    h_flat = np.zeros_like(X)
    geo = compute_traversability(h_flat, p_geo)
    sem_c = np.full(h_flat.shape, SEM_HIGH_RESISTANCE, dtype=np.int8)
    sem_p = np.full(h_flat.shape, 0.75, dtype=np.float32)
    fused = fuse_semantic_traversability(geo, h_flat, sem_c, sem_p, p_geo, sp)
    inner = np.s_[10:-10, 10:-10]
    assert (fused['cost'][inner] == 74).all()
    assert (fused['terrain_cost'][inner] == 74).all()
    assert 55 < int(fused['cost'][inner].min()) < 87
    assert (fused['obstacle_cost'][inner] == 0).all()

    # 22.5 deg muddy bank (< 23.0 dry critical, >= 22.0 mud critical) -> lethal 100!
    h_bank = np.tan(np.radians(22.5)) * X
    geo_b = compute_traversability(h_bank, p_geo)
    assert (geo_b['cost'][inner] < 100).all()
    fused_b = fuse_semantic_traversability(geo_b, h_bank, sem_c, sem_p, p_geo, sp)
    assert (fused_b['cost'][inner] == 100).all()


def test_smooth_trail_hysteresis_vs_traversable_ground_bonus_and_rigid_obstacle():
    """24 deg smooth_trail stays non-lethal (+2 deg hysteresis), flat ground gets +10 vs trail 0, rigid>=3cm -> 100."""
    X, Y = _make_grid(n=80)
    p_geo = TraversabilityParams(slope_safe_deg=8.0, slope_critical_deg=23.0, slope_max_cost=82, step_critical=0.045)
    sp = SemanticFusionParams()
    inner = np.s_[10:-10, 10:-10]

    # 1) 24 deg switchback road: pure geometry is lethal (24 >= 23), smooth_trail hysteresis (+2 -> 25) keeps non-lethal
    h_road = np.tan(np.radians(24.0)) * X
    geo_r = compute_traversability(h_road, p_geo)
    assert (geo_r['cost'][inner] == 100).all()
    sem_trail = np.full(h_road.shape, SEM_SMOOTH_TRAIL, dtype=np.int8)
    sem_conf = np.full(h_road.shape, 0.85, dtype=np.float32)
    fused_r = fuse_semantic_traversability(geo_r, h_road, sem_trail, sem_conf, p_geo, sp)
    assert (fused_r['cost'][inner] < 100).all()
    assert int(fused_r['cost'][inner].max()) <= p_geo.slope_max_cost

    # 2) Flat ground: smooth_trail cost=0 vs traversable_ground cost=10
    h_flat = np.zeros_like(X)
    geo_f = compute_traversability(h_flat, p_geo)
    sem_split = np.where(X < 0.0, SEM_SMOOTH_TRAIL, SEM_TRAVERSABLE_GROUND).astype(np.int8)
    fused_f = fuse_semantic_traversability(geo_f, h_flat, sem_split, sem_conf, p_geo, sp)
    left = (X < -0.5) & (X > -1.5) & (np.abs(Y) < 1.0)
    right = (X > 0.5) & (X < 1.5) & (np.abs(Y) < 1.0)
    assert (fused_f['cost'][left] == 0).all()
    assert (fused_f['cost'][right] == 10).all()

    # A flat approach marked as a drop-off is not a continuous ramp.
    geo_f['dropoff_lethal'][40, 40] = True
    lip = fuse_semantic_traversability(geo_f, h_flat, sem_trail, sem_conf, p_geo, sp)
    assert lip['cost'][40, 40] == lip['obstacle_cost'][40, 40] == 100

    # 3) Rigid obstacle reinforcement: 3.5 cm curb (< 4.5 cm pure geometric threshold) + rigid_obstacle -> lethal 100
    h_curb = np.where(X > 0.0, 0.035, 0.0)
    geo_k = compute_traversability(h_curb, p_geo)
    col = int(np.argmin(np.abs(X[0])))
    assert (geo_k['cost'][10:-10, col - 1:col + 2] < 100).all()
    sem_rig = np.full(h_curb.shape, SEM_RIGID_OBSTACLE, dtype=np.int8)
    fused_k = fuse_semantic_traversability(geo_k, h_curb, sem_rig, sem_conf, p_geo, sp)
    assert (fused_k['cost'][10:-10, col - 1:col + 2].max(axis=1) == 100).all()
    assert (fused_k['obstacle_cost'][10:-10, col - 1:col + 2].max(axis=1) == 100).all()


# -----------------------------------------------------------------------------
# 5. RollingSemanticGrid shifting, slip warp, expiration & semantic speed limit
# -----------------------------------------------------------------------------


def test_rolling_semantic_grid_shift_warp_and_expire():
    """RollingSemanticGrid matches RollingElevationMap on move_to, apply_frame_delta (translate+rotate), & expire."""
    sg = RollingSemanticGrid(length=4.0, resolution=0.10, max_age=30.0, recenter_dist=0.5)
    em = RollingElevationMap(length=4.0, resolution=0.10, max_age=30.0, recenter_dist=0.5)
    sg.move_to(0.0, 0.0)
    em.move_to(0.0, 0.0)

    # Stamp a water marker at world (0.65, 0.35) at t=10.0 and mud at (-0.45, -0.25) at t=25.0
    ix1, iy1 = sg.world_to_index(0.65, 0.35)
    obs_c = np.full((sg.n, sg.n), SEM_UNKNOWN, dtype=np.int8)
    obs_p = np.zeros((sg.n, sg.n), dtype=np.float32)
    obs_c[iy1, ix1] = SEM_WATER_HAZARD
    obs_p[iy1, ix1] = 0.90
    assert sg.update_from_observations(obs_c, obs_p, stamp=10.0) == 1

    ix2, iy2 = sg.world_to_index(-0.45, -0.25)
    obs_c2 = np.full((sg.n, sg.n), SEM_UNKNOWN, dtype=np.int8)
    obs_p2 = np.zeros((sg.n, sg.n), dtype=np.float32)
    obs_c2[iy2, ix2] = SEM_HIGH_RESISTANCE
    obs_p2[iy2, ix2] = 0.80
    assert sg.update_from_observations(obs_c2, obs_p2, stamp=25.0) == 1

    # 1) Shift via move_to(1.0, 0.0) -> both labels remain at exact world coordinates
    sg.move_to(1.0, 0.0)
    em.move_to(1.0, 0.0)
    np.testing.assert_allclose(sg.origin, em.origin, atol=1e-9)
    sem_c, sem_p = sg.argmax_and_conf()
    ix1s, iy1s = sg.world_to_index(0.65, 0.35)
    ix2s, iy2s = sg.world_to_index(-0.45, -0.25)
    assert sem_c[iy1s, ix1s] == SEM_WATER_HAZARD and sem_p[iy1s, ix1s] == pytest.approx(0.90, abs=1e-5)
    assert sem_c[iy2s, ix2s] == SEM_HIGH_RESISTANCE and sem_p[iy2s, ix2s] == pytest.approx(0.80, abs=1e-5)

    # 2) Pure translation slip delta (dx=0.3, dy=-0.2)
    T_trans = np.eye(4)
    T_trans[0, 3], T_trans[1, 3] = 0.30, -0.20
    mode_s, dxs, dys = sg.apply_frame_delta(T_trans)
    mode_e, dxe, dye = em.apply_frame_delta(T_trans)
    assert mode_s == mode_e == 'translated'
    assert (dxs, dys) == pytest.approx((dxe, dye))
    ix1t, iy1t = sg.world_to_index(0.65 + 0.30, 0.35 - 0.20)
    assert sg.argmax_and_conf()[0][iy1t, ix1t] == SEM_WATER_HAZARD

    # 3) Rotational slip warp (10 deg yaw)
    dyaw = math.radians(10.0)
    T_rot = np.eye(4)
    T_rot[0, 0] = math.cos(dyaw)
    T_rot[0, 1] = -math.sin(dyaw)
    T_rot[1, 0] = math.sin(dyaw)
    T_rot[1, 1] = math.cos(dyaw)
    p_before = np.array([0.65 + 0.30, 0.35 - 0.20])
    p_after = T_rot[:2, :2] @ p_before
    mode_rs, _, _ = sg.apply_frame_delta(T_rot)
    mode_re, _, _ = em.apply_frame_delta(T_rot)
    assert mode_rs == mode_re == 'warped'
    np.testing.assert_allclose(sg.origin, em.origin, atol=1e-9)
    ix1r, iy1r = sg.world_to_index(p_after[0], p_after[1])
    # Check 3x3 neighborhood around nearest-cell warped coordinate
    patch = sg.argmax_and_conf()[0][iy1r - 1:iy1r + 2, ix1r - 1:ix1r + 2]
    assert (patch == SEM_WATER_HAZARD).any()

    # 4) Expiration at t=45.0 with max_age=30.0: t=10.0 cell expires, t=25.0 cell survives!
    sg.expire(45.0, max_age=30.0)
    sem_c_exp, _ = sg.argmax_and_conf()
    assert not (sem_c_exp == SEM_WATER_HAZARD).any()
    assert (sem_c_exp == SEM_HIGH_RESISTANCE).any()


def test_semantic_speed_limit_caps_on_compliant_veg_and_mud():
    """Driving lookahead across tall grass or mud caps speed to compliant_veg_max_speed (0.30 m/s)."""
    X, Y = _make_grid(n=80)
    origin = np.array([X[0, 0] - 0.5 * RES, Y[0, 0] - 0.5 * RES])
    veg_mask = (X >= 0.4) & (X <= 0.9) & (np.abs(Y) <= 0.3)
    sem_c = np.full(X.shape, SEM_SMOOTH_TRAIL, dtype=np.int8)
    sem_p = np.full(X.shape, 0.9, dtype=np.float32)

    # Driving forward (+X) into tall grass -> capped at 0.30 m/s
    lim_into = semantic_speed_limit(veg_mask, sem_c, sem_p, origin, RES, (0.0, 0.0, 0.0), 0.65, 0.0)
    assert lim_into == pytest.approx(0.30)

    # Driving away (-X) from tall grass -> uncapped 0.65 m/s
    lim_away = semantic_speed_limit(veg_mask, sem_c, sem_p, origin, RES, (0.0, 0.0, math.pi), 0.65, 0.0)
    assert lim_away == pytest.approx(0.65)

    # High-resistance mud ahead (even with veg_mask empty) -> capped at 0.30 m/s
    sem_c[veg_mask] = SEM_HIGH_RESISTANCE
    lim_mud = semantic_speed_limit(np.zeros_like(veg_mask), sem_c, sem_p, origin, RES, (0.0, 0.0, 0.0), 0.65, 0.0)
    assert lim_mud == pytest.approx(0.30)


# -----------------------------------------------------------------------------
# 6. 8UC2 roundtrip + CPU-only MockSegmenter + zero PyTorch import verification
# -----------------------------------------------------------------------------


def test_8uc2_pack_unpack_and_cpu_mock_segmenter_zero_torch():
    """Verify 8UC2 mask pack/unpack roundtrip, padded row steps, overlay blend, and MockSegmenter with zero torch."""
    rng = np.random.default_rng(42)
    h, w = 48, 64
    cls_in = rng.integers(0, 7, size=(h, w), dtype=np.uint8)
    conf_in = rng.uniform(0.0, 1.0, size=(h, w)).astype(np.float32)

    packed = pack_semantic_mask_8uc2(cls_in, conf_in)
    assert packed.shape == (h, w, 2) and packed.dtype == np.uint8

    cls_out, conf_out = unpack_semantic_mask_8uc2(packed.tobytes(), h, w, step=w * 2)
    assert np.array_equal(cls_out, cls_in)
    np.testing.assert_allclose(conf_out, conf_in, atol=1.0 / 255.0 + 1e-6)

    # Test padded row step (> w * 2)
    pad_bytes = 8
    padded = np.zeros((h, w * 2 + pad_bytes), dtype=np.uint8)
    padded[:, :w * 2] = packed.reshape(h, w * 2)
    cls_p, conf_p = unpack_semantic_mask_8uc2(padded.tobytes(), h, w, step=w * 2 + pad_bytes)
    assert np.array_equal(cls_p, cls_in)
    np.testing.assert_allclose(conf_p, conf_in, atol=1.0 / 255.0 + 1e-6)

    # Test intrinsics scaling helper
    assert scale_intrinsics((300.0, 300.0, 160.0, 120.0), (320, 240), (640, 480)) == (600.0, 600.0, 320.0, 240.0)

    # Test ros_image_to_numpy + CPU MockSegmenter + overlay
    rgb = rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)
    img_dec, fmt = ros_image_to_numpy(rgb.tobytes(), h, w, w * 3, 'rgb8')
    assert fmt == 'rgb' and np.array_equal(img_dec, rgb)

    seg = build_runtime_segmenter('mock')
    assert isinstance(seg, MockSegmenter)
    cls_m, conf_m, infer_ms = run_segmenter_on_frame(seg, img_dec, input_format=fmt, output_size=(h, w))
    assert cls_m.shape == (h, w) and cls_m.dtype == np.uint8
    assert conf_m.shape == (h, w) and conf_m.dtype == np.float32
    assert (cls_m[: h // 3, :] == SEM_SKY_VOID).all()
    assert (cls_m[(2 * h) // 3 :, :] == SEM_SMOOTH_TRAIL).all()
    assert infer_ms >= 0.0

    packed_m = pack_semantic_mask_8uc2(cls_m, conf_m)
    cls_rt, conf_rt = unpack_semantic_mask_8uc2(packed_m.tobytes(), h, w, w * 2)
    assert np.array_equal(cls_rt, cls_m)
    np.testing.assert_allclose(conf_rt, conf_m, atol=1.0 / 255.0 + 1e-6)

    ov = render_semantic_overlay(img_dec, cls_m, input_format='rgb', alpha=0.45)
    assert ov.shape == (h, w, 3) and ov.dtype == np.uint8

    # Critical invariant: semantic_segmentation_node + semantic_fusion must NEVER import PyTorch!
    assert 'torch' not in sys.modules
