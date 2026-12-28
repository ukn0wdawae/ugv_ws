"""Unit tests for the pure-numpy traversability core (no ROS needed).

Run:  python3 -m pytest -q src/ugv_main/ugv_traversability/test
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from ugv_traversability.cloud_utils import apply, quat_to_rot, rot_to_rpy, rpy_to_rot  # noqa: E402
from ugv_traversability.elevation_map import RollingElevationMap  # noqa: E402
from ugv_traversability.features import (TraversabilityParams, clamp_footprint_cost,  # noqa: E402
                                         compute_traversability, detect_dropoffs, fit_planes,
                                         robust_gradient, step_heights)

RES = 0.05
P = TraversabilityParams()


def grid(n=80):
    x = (np.arange(n) - n / 2) * RES
    X, Y = np.meshgrid(x, x)  # [iy, ix]
    return X, Y


def interior(a, m=6):
    return a[m:-m, m:-m]


# ----------------------------------------------------------------------------- features
def test_flat_ground_is_free():
    X, _ = grid()
    h = np.zeros_like(X)
    L = compute_traversability(h, P)
    c = interior(L['cost'])
    assert (c == 0).all()
    assert np.nanmax(interior(L['slope_deg'])) < 0.1


@pytest.mark.parametrize('deg,expect', [(5, 'free'), (10, 'free'), (18, 'graded'), (22, 'graded'), (30, 'lethal')])
def test_planar_slopes(deg, expect):
    X, Y = grid()
    th = np.radians(deg)
    # slope along a diagonal direction to exercise both gradient components
    h = np.tan(th) * (X * np.cos(0.6) + Y * np.sin(0.6))
    L = compute_traversability(h, P)
    s = interior(L['slope_deg'])
    assert np.allclose(s, deg, atol=0.2), (s.min(), s.max())
    assert np.nanmax(interior(L['step'])) < 0.005  # a smooth slope is not a step
    c = interior(L['cost'])
    if expect == 'free':
        assert (c == 0).all()
    elif expect == 'graded':       # a drivable foothill costs more the steeper it is, but is never lethal
        ramp = P.slope_max_cost * (deg - P.slope_safe_deg) / (P.slope_critical_deg - P.slope_safe_deg)
        assert np.allclose(c, ramp, atol=2.0) and c.max() <= P.slope_max_cost
    else:
        assert (c == 100).all()


@pytest.mark.parametrize('height,lethal', [(0.01, False), (0.03, False), (0.05, True), (0.08, True)])
def test_curb_step(height, lethal):
    X, _ = grid()
    h = np.where(X > 0.0, height, 0.0)
    L = compute_traversability(h, P)
    col = np.argmin(np.abs(X[0] - 0.0))
    band = L['cost'][10:-10, col - 1:col + 2]
    far = L['cost'][10:-10, :col - 8]
    assert (far == 0).all()
    st = np.nanmax(L['step'][10:-10, col - 1:col + 2])
    assert st == pytest.approx(height, abs=0.012)
    if lethal:
        assert (band.max(axis=1) == 100).all()
    else:
        assert (band < 100).all()


def test_curb_on_slope_detected():
    """A 5 cm curb on a 10 deg slope must still be lethal, the slope alone not."""
    X, _ = grid()
    h = np.tan(np.radians(10)) * X + np.where(X > 0, 0.05, 0.0)
    L = compute_traversability(h, P)
    col = np.argmin(np.abs(X[0]))
    assert (L['cost'][10:-10, col - 1:col + 2].max(axis=1) == 100).all()
    assert (L['cost'][10:-10, 5:col - 8] == 0).all()


def test_drivable_cost_comes_from_slope_only():
    """Roughness and sub-critical steps are never scored: a known cell is lethal or costs exactly its slope's ramp."""
    X, Y = grid()
    rng = np.random.default_rng(1)
    h = np.tan(np.radians(15)) * X + rng.normal(0, 0.004, X.shape)
    h[(np.abs(X - 0.5) < 0.1) & (np.abs(Y) < 0.1)] += 0.08
    L = compute_traversability(h, P)
    c = L['cost']
    ramp = P.slope_max_cost * np.clip(
        (L['slope_deg'] - P.slope_safe_deg) / (P.slope_critical_deg - P.slope_safe_deg), 0.0, 1.0)
    drivable = (c >= 0) & (c < 100)
    assert drivable.any() and (c == 100).any()
    assert np.allclose(c[drivable], ramp[drivable], atol=0.51) and c[drivable].max() <= P.slope_max_cost
    # the same texture on flat ground stays free
    flat = compute_traversability(rng.normal(0, 0.004, X.shape), P)['cost']
    assert (interior(flat) == 0).all()


@pytest.mark.parametrize('slope_deg', [0.0, 12.0, 18.0])
def test_small_dents_do_not_lock_the_costmap(slope_deg):
    """Dents and bumps of a few cm (wheel ruts, footprints, roots under leaf litter) on flat or sloped ground are
    drivable: cost 0 on flat ground and never above slope_max_cost (below the survey's path_max_cost) on a slope, so
    they never close the costmap around the robot."""
    X, Y = grid(n=100)
    h = np.tan(np.radians(slope_deg)) * X
    for cx, cy, depth, sig in [(-1.2, 0.5, 0.03, 0.08), (0.0, 0.0, 0.035, 0.10), (1.0, -0.8, 0.025, 0.06),
                               (0.6, 1.2, -0.02, 0.07)]:   # three dents, one bump
        h = h - depth * np.exp(-((X - cx) ** 2 + (Y - cy) ** 2) / (2 * sig * sig))
    h = h - 0.02 * np.clip(1.0 - np.abs(Y + 1.6) / 0.06, 0.0, 1.0)   # a 2 cm wheel rut across the map
    L = compute_traversability(h, P)
    c = interior(L['cost'])
    assert c.min() >= 0 and c.max() <= (0 if slope_deg == 0.0 else P.slope_max_cost), np.unique(c)


def test_sparse_far_rings_on_open_ground_are_bridged():
    """Regression (2026-12-10 merge): windows on one lidar ring have no proven step (NaN, see min_step_cells), but ring
    bridging needs the raw step along the ring. Fed the blanked layer it bridged nothing, so open ground beyond the
    depth camera (2 m) never cleared ghost marks."""
    X, Y = grid(n=160)
    R = np.hypot(X, Y)
    h = np.where(R < 1.6, 0.0, np.nan)
    for ring in (2.0, 2.6, 3.4):
        h[np.abs(R - ring) < 0.03] = 0.0
    L = compute_traversability(h, P, sensor_xy=(0.0, 0.0), X=X, Y=Y)
    far = np.isfinite(h) & (R > 1.8)
    assert (L['cost'][far] == 0).mean() > 0.85      # 0.65 without the raw step
    gaps = ~np.isfinite(h) & (R > 2.1) & (R < 3.3)
    assert (L['terrain_cost'][gaps] == 0).mean() > 0.5
    # a ring that is broken along itself (grass tuft on it) is not bridged over
    bump = np.abs(np.arctan2(Y, X)) < 0.06
    h2 = h.copy()
    h2[far & bump] += 0.10 * (np.random.default_rng(0).random(int((far & bump).sum())) > 0.5)
    L2 = compute_traversability(h2, P, sensor_xy=(0.0, 0.0), X=X, Y=Y)
    core = gaps & (np.abs(np.arctan2(Y, X)) < 0.04)
    assert (L2['terrain_cost'][core] == 0).mean() < 0.2


def test_single_lidar_ring_is_unknown_not_lethal():
    """One ring of a 16-ch lidar at 2-4 m measures the ground along a line only. Its noise along the arc must not be
    read as steps (lethal speckles on open ground); the cells stay unknown until more of the ground is seen."""
    X, Y = grid()
    rng = np.random.default_rng(2)
    h = np.full(X.shape, np.nan)
    rows = [20, 50]
    h[rows, :] = rng.normal(0, 0.012, (len(rows), X.shape[1]))
    L = compute_traversability(h, P)
    assert not (L['cost'] == 100).any()


def test_box_obstacle_and_rubble():
    X, Y = grid()
    rng = np.random.default_rng(0)
    h = rng.normal(0, 0.002, X.shape)  # sensor-noise level bumps -> free
    L = compute_traversability(h, P)
    assert (interior(L['cost']) == 0).all()
    # rubble: 3 cm std (elevation changes beyond the wheel radius)
    h2 = rng.normal(0, 0.03, X.shape)
    L2 = compute_traversability(h2, P)
    assert np.mean(interior(L2['cost']) == 100) > 0.9
    # 20 cm trunk 15x15 cm
    h3 = np.zeros_like(X)
    h3[(np.abs(X) < 0.075) & (np.abs(Y) < 0.075)] = 0.2
    L3 = compute_traversability(h3, P)
    c = L3['cost']
    n = X.shape[0] // 2
    assert c[n, n] == 100 and c[n, n + 3] == 100
    assert c[n, n + 12] == 0


def test_unknown_cells():
    X, _ = grid()
    h = np.zeros_like(X)
    h[:, :30] = np.nan
    L = compute_traversability(h, P)
    assert (L['cost'][:, :28] == -1).all()
    assert (interior(L['cost'][:, 36:]) == 0).all()


def test_sparse_rings_like_lidar():
    """Every 3rd row known (lidar ring pattern) still gives a valid slope estimate."""
    X, Y = grid()
    h = np.tan(np.radians(8)) * X
    h[np.arange(h.shape[0]) % 3 != 0, :] = np.nan
    a, b, zc, ok = fit_planes(h, RES, P.plane_radius, P.min_valid_ratio, P.min_support_spread_m)
    s = np.degrees(np.arctan(np.hypot(a, b)))[ok]
    assert ok.mean() > 0.2
    assert np.allclose(s, 8, atol=0.3)


# ----------------------------------------------------------------------------- elevation map
def test_map_insert_and_roll():
    m = RollingElevationMap(length=4.0, resolution=0.1, alpha=1.0, max_age=5.0)
    m.move_to(0.0, 0.0)
    pts = np.array([[0.55, 0.55, 1.0], [0.56, 0.54, 1.2], [1.05, -0.95, 0.3], [50, 50, 9]])
    assert m.insert(pts, 0.0) == 2
    ix, iy = m.world_to_index(np.array([0.55]), np.array([0.55]))
    assert m.h[iy[0], ix[0]] == pytest.approx(1.2)  # max of the two points
    m.move_to(1.0, 0.0)  # shift by 10 cells in x
    ix, iy = m.world_to_index(np.array([0.55]), np.array([0.55]))
    assert m.h[iy[0], ix[0]] == pytest.approx(1.2)
    ix, iy = m.world_to_index(np.array([1.05]), np.array([-0.95]))
    assert m.h[iy[0], ix[0]] == pytest.approx(0.3)
    assert np.isfinite(m.h).sum() == 2
    m.expire(10.0)
    assert np.isfinite(m.h).sum() == 0


def test_map_fusion_filters_noise():
    m = RollingElevationMap(length=2.0, resolution=0.1, alpha=0.4)
    m.move_to(0, 0)
    rng = np.random.default_rng(1)
    for k in range(40):
        z = 0.5 + rng.normal(0, 0.01)
        m.insert(np.array([[0.05, 0.05, z]]), float(k))
    ix, iy = m.world_to_index(np.array([0.05]), np.array([0.05]))
    assert abs(m.h[iy[0], ix[0]] - 0.5) < 0.012


def test_footprint_marks_ground():
    m = RollingElevationMap(length=2.0, resolution=0.05)
    m.move_to(0, 0)
    m.set_footprint(0.0, 0.0, 0.3, 0.12, 0.0)
    assert np.nanmax(m.h) == pytest.approx(0.3)
    assert np.isfinite(m.h).sum() >= 15


# ----------------------------------------------------------------------------- transforms
def test_rotations_roundtrip():
    for r, p, y in [(0.1, -0.2, 2.5), (0, 0, 0), (-0.3, 0.25, -1.0)]:
        R = rpy_to_rot(r, p, y)
        assert np.allclose(rot_to_rpy(R), (r, p, y))
        # quaternion of the same rotation
        qw = np.sqrt(max(0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
        qx = (R[2, 1] - R[1, 2]) / (4 * qw)
        qy = (R[0, 2] - R[2, 0]) / (4 * qw)
        qz = (R[1, 0] - R[0, 1]) / (4 * qw)
        assert np.allclose(quat_to_rot(qx, qy, qz, qw), R)
    T = np.eye(4)
    T[:3, :3] = rpy_to_rot(0, 0, np.pi / 2)
    T[:3, 3] = (1, 2, 3)
    assert np.allclose(apply(T, np.array([[1.0, 0, 0]])), [[1, 3, 3]])


def test_decimated_robust_gradient_matches_full():
    # 12 deg ramp with a 6 cm curb and some noise: decimating the median must not change
    # the recovered slope or which cells become lethal
    rng = np.random.default_rng(3)
    n, res = 120, 0.05
    x = np.arange(n) * res
    h = np.tile(np.tan(np.radians(12.0)) * x, (n, 1)) + rng.normal(0, 0.002, (n, n))
    h[:, 70:] += 0.06
    h[rng.random((n, n)) < 0.15] = np.nan
    full = robust_gradient(h, res, 0.15, decimate=1)
    dec = robust_gradient(h, res, 0.15, decimate=2)
    inner = np.s_[10:-10, 10:60]
    assert np.nanmedian(dec[0][inner]) == pytest.approx(np.tan(np.radians(12.0)), abs=0.01)
    assert np.nanmedian(np.abs(dec[0] - full[0])) < 0.01
    st_full = step_heights(h, res, 0.10, *full)
    st_dec = step_heights(h, res, 0.10, *dec)
    lethal_full = np.nan_to_num(st_full) >= 0.045
    lethal_dec = np.nan_to_num(st_dec) >= 0.045
    assert (lethal_full != lethal_dec).mean() < 0.005
    assert lethal_dec[:, 69:71].mean() > 0.8  # the curb is still found


def test_footprint_on_side_slope_follows_the_slope():
    """Robot on a 10 deg side slope, cells under it unseen (lidar is blind within ~0.85 m, camera looks
    ahead): the footprint fill must lie on the robot's plane, not on a flat disc that is ~2 cm off at the
    rim and makes a step ring against the measured ground around it."""
    slope = np.tan(np.radians(10.0))
    normal = np.array([0.0, -np.sin(np.radians(10.0)), np.cos(np.radians(10.0))])
    errs = {}
    for name, nrm in (('plane', normal), ('flat', None)):
        m = RollingElevationMap(length=2.0, resolution=0.02, alpha=1.0)
        m.move_to(0.0, 0.0)
        X, Y = m.cell_centers()
        m.set_footprint(0.0, 0.0, 1.0, 0.12, 0.0, normal=nrm)
        disc = X ** 2 + Y ** 2 <= 0.12 ** 2
        errs[name] = np.max(np.abs(m.h[disc] - (1.0 + slope * Y[disc])))
    assert errs['plane'] < 1e-6
    assert errs['flat'] > 0.015


def test_clamp_footprint_cost_prevents_adjacent_obstacle_bleed():
    """An obstacle right outside the chassis bleeds lethal cost onto the robot's standing cell
    via the +/-0.15 m feature window. Clamping the footprint disc prevents Nav2 deadlock at t=0
    while keeping all obstacle cells outside the footprint strictly lethal (100)."""
    X, Y = grid()
    h = np.zeros_like(X)
    # 30 cm bush/curb starting just outside the 0.15 m footprint radius
    h[X > 0.16] = 0.30
    cost = compute_traversability(h, P)['cost']
    c = X.shape[0] // 2
    assert cost[c, c + 1] == 100  # without clamping, the +/-0.15 m window bleeds lethal inside the footprint

    clamped = clamp_footprint_cost(cost, X, Y, 0.0, 0.0, radius=0.15, max_cost=50)
    inside = (X ** 2 + Y ** 2) <= 0.15 ** 2
    assert (clamped[inside] <= 50).all()
    # every cell outside the footprint disc is completely untouched, and the curb wall stays lethal (100)
    assert np.array_equal(clamped[~inside], cost[~inside])
    assert (clamped[(X >= 0.20) & (X <= 0.30) & (np.abs(Y) < 0.5)] == 100).all()
    # unknown (-1), free (0), and moderate cost (< 50) inside the footprint are untouched
    mixed = np.array([[-1, 0, 30, 80, 100]], dtype=np.int8)
    mx = np.array([[0.0, 0.02, 0.04, 0.06, 0.25]])
    my = np.zeros_like(mx)
    out = clamp_footprint_cost(mixed, mx, my, 0.0, 0.0, radius=0.15, max_cost=50)
    assert out.tolist() == [[-1, 0, 30, 50, 100]]


def test_obstacle_cost_ignores_smooth_steep_slope_and_flags_boulder():
    """On a smooth 32 deg hillside, full traversability `cost` marks the hillside lethal (100),
    whereas `obstacle_cost` stays near 0 on the smooth dirt slope and concave hill-bottom transition
    while marking a boulder sitting on that slope lethal (100)."""
    X, Y = grid()
    # Smooth 32 deg ramp for X > 0 transitioning smoothly into flat ground for X <= 0
    s = np.tan(np.radians(32.0))
    h = np.where(X > 0.0, s * (X - 0.5 * (1.0 - np.exp(-2.0 * X))), 0.0)
    # Add a 0.40 m tall boulder on the steep ramp at (1.5, 0.0)
    boulder = ((X - 1.5) ** 2 + Y ** 2) <= 0.30 ** 2
    h = h + np.where(boulder, 0.40, 0.0)

    layers = compute_traversability(h, P)
    smooth_steep = (X > 1.0) & (X < 2.2) & (np.abs(Y) > 0.8) & (np.abs(Y) < 1.8)
    assert (layers['cost'][smooth_steep] == 100).all()
    assert (layers['obstacle_cost'][smooth_steep] == 0).all()
    # Smooth concave transition near X=0 stays non-lethal in obstacle_cost
    concave = (np.abs(X) < 0.3) & (np.abs(Y) < 1.0)
    assert (layers['obstacle_cost'][concave] < 70).all()
    # Boulder edge on the steep slope is strictly lethal (100) in obstacle_cost
    boulder_ring = ((X - 1.5) ** 2 + Y ** 2 <= 0.35 ** 2) & ((X - 1.5) ** 2 + Y ** 2 >= 0.22 ** 2)
    assert (layers['obstacle_cost'][boulder_ring] == 100).mean() > 0.8


def test_rolling_cost_grid_persists_non_lethal_slope_costs():
    from ugv_traversability.elevation_map import RollingCostGrid
    g = RollingCostGrid(length=40.0, resolution=0.20, recenter_dist=5.0, alpha=0.5, max_cost=90)
    g.move_to(0.0, 0.0)
    X, Y = grid()
    local = np.zeros_like(X, dtype=np.int8)
    local[Y > 0.5] = 70    # steep hillside north of trail
    local[Y > 1.5] = 100   # lethal slope (must be capped at max_cost=90 in global_grid)
    assert g.update_from_local(X, Y, local) > 0
    # Move 10 m away (triggers recenter) and confirm scanned hillside cost persists
    g.move_to(10.0, 0.0)
    ix_flat = int(np.floor((0.0 - g.origin[0]) / g.res))
    iy_flat = int(np.floor((0.0 - g.origin[1]) / g.res))
    iy_hill = int(np.floor((1.0 - g.origin[1]) / g.res))
    iy_steep = int(np.floor((1.8 - g.origin[1]) / g.res))
    assert g.data[iy_flat, ix_flat] == 0
    assert 60 <= g.data[iy_hill, ix_flat] <= 80
    assert g.data[iy_steep, ix_flat] == 90  # strictly < 100 on a single scan so transient noise never locks lethal


def test_dropoff_detects_occluded_cliff_without_false_positives_on_rings_or_boulders():
    """Mean-Value-Theorem polar drop-off check:
    1) Plateau z=0 (X <= 0.8) -> occluded NaN gap -> lower slope z=-0.9 (X >= 1.8) flags lip lethal (100).
    2) Gentle 14 deg downhill ramp with 0.7 m NaN lidar ring gaps stays traversable (< 100).
    3) 0.30 m boulder on flat ground casting a NaN shadow onto z=0 behind it never flags flat ground."""
    X, Y = grid(n=120)
    # 1) Occluded cliff drop-off
    h_cliff = np.zeros_like(X)
    h_cliff[(X > 0.80) & (X < 1.80)] = np.nan
    h_cliff[X >= 1.80] = -0.90
    L_cliff = compute_traversability(h_cliff, P, sensor_xy=(0.0, 0.0), X=X, Y=Y)
    lip = (X >= 0.72) & (X <= 0.80) & (np.abs(Y) < 0.8)
    assert (L_cliff['cost'][lip] == 100).mean() > 0.85
    assert L_cliff['dropoff_lethal'][lip].mean() > 0.85

    # 2) Gentle 14 deg downhill ramp with NaN lidar ring gaps -> never flagged as drop-off
    h_ramp = -np.tan(np.radians(14.0)) * np.maximum(X, 0.0)
    h_ramp[(X > 0.90) & (X < 1.60)] = np.nan
    L_ramp = compute_traversability(h_ramp, P, sensor_xy=(0.0, 0.0), X=X, Y=Y)
    assert not L_ramp['dropoff_lethal'].any()
    known_ramp = L_ramp['cost'] >= 0
    assert (L_ramp['cost'][known_ramp] < 100).all()

    # 3) Positive boulder (0.30 m) at X=0.8..1.1 casting NaN shadow X=1.1..1.8 onto flat z=0 ground
    h_boulder = np.zeros_like(X)
    b_mask = ((X - 0.95) ** 2 + Y ** 2) <= 0.18 ** 2
    h_boulder[b_mask] = 0.30
    shadow = (X > 1.10) & (X < 1.80) & (np.abs(Y) < 0.22)
    h_boulder[shadow] = np.nan
    L_boulder = compute_traversability(h_boulder, P, sensor_xy=(0.0, 0.0), X=X, Y=Y)
    behind = (X >= 1.95) & (X <= 2.40) & (np.abs(Y) < 0.25)
    assert (L_boulder['cost'][behind] == 0).all()


def test_convex_rollover_horizon_flags_lip_before_complete_occlusion():
    """Simulate approaching a convex ridge crest that curves smoothly from 0 deg through 21 deg
    and vanishes into complete self-occlusion (NaN forever past X = 1.35 m, no lower hits).
    Extrapolating the downward-accelerating slope across the missing half-window marks the rim lethal."""
    X, Y = grid(n=100)
    # Quadratic downward rollover starting at X = 0.35 m: dz/dx = -0.78 * (X - 0.35)
    # At X = 1.20 -> slope ~ 33 deg; clip visible horizon at X = 1.00 m where local fit_planes alone sees ~22 deg
    u = np.maximum(X - 0.35, 0.0)
    h = -0.36 * (u ** 2)
    h[X > 1.05] = np.nan
    p = TraversabilityParams(slope_critical_deg=23.0, step_outlier_trim=1)
    L = compute_traversability(h, p, sensor_xy=(0.0, 0.0), X=X, Y=Y)
    rim = (X >= 0.96) & (X <= 1.05) & (np.abs(Y) < 0.5)
    assert (L['cost'][rim] == 100).mean() > 0.8


def test_rolling_cost_grid_graduates_persistent_lethal_slope_and_self_clears():
    from ugv_traversability.elevation_map import RollingCostGrid, anchor_height_step
    g = RollingCostGrid(length=30.0, resolution=0.20, recenter_dist=5.0, alpha=0.5,
                        max_cost=90, lethal_confirm_hits=4)
    g.move_to(0.0, 0.0)
    X, Y = grid(n=60)
    local = np.zeros_like(X, dtype=np.int8)
    local[Y > 0.4] = 90
    lethal_m = Y > 0.4

    # Updates 1..3 stay <= 90 (rejects transient single-scan flicker)
    for _ in range(3):
        g.update_from_local(X, Y, local, lethal_mask=lethal_m)
    assert int(g.data.max()) == 90

    # 4th confirmation promotes persistent cliff cells to 100 so NavfnPlanner routes around them
    g.update_from_local(X, Y, local, lethal_mask=lethal_m)
    ix = int(np.floor((0.0 - g.origin[0]) / g.res))
    iy_cliff = int(np.floor((0.8 - g.origin[1]) / g.res))
    assert g.data[iy_cliff, ix] == 100

    # Persists across map recentering
    g.move_to(8.0, 0.0)
    ix2 = int(np.floor((0.0 - g.origin[0]) / g.res))
    iy2 = int(np.floor((0.8 - g.origin[1]) / g.res))
    assert g.data[iy2, ix2] == 100

    # Re-observing flat/moderate ground resets lethal_hits and clears back below 90
    g.move_to(0.0, 0.0)
    cleared = np.full_like(X, 10, dtype=np.int8)
    g.update_from_local(X, Y, cleared, lethal_mask=np.zeros_like(X, dtype=bool))
    ix3 = int(np.floor((0.0 - g.origin[0]) / g.res))
    iy3 = int(np.floor((0.8 - g.origin[1]) / g.res))
    assert g.data[iy3, ix3] < 90

    # Self-healing z_fix anchor converges smoothly from a 0.55 m 3D odometry slip (>= 0.20 m)
    zr = 1.00
    z_map = 1.55
    for _ in range(40):
        dz = anchor_height_step(z_map, zr, max_step=0.02, gain=0.25)
        assert abs(dz) <= 0.02 + 1e-9
        zr += dz
    assert abs(z_map - zr) < 0.01
    assert anchor_height_step(10.0, 1.0, max_mismatch=3.0) == 0.0


def test_rolling_cost_grid_pinned_in_map_frame_despite_odom_drift():
    """Regression for 2026-12-01 park homing failure (`survey_20261201_233749_bfa5`):
    Over a 30-min mission, wheel+IMU `odom` drifts in yaw/position while `lidar_localizer` updates
    `map -> odom` so the robot's `map` pose stays accurate. Transforming local `(X, Y)` via
    `transform_xy_grid(T_map_odom, ...)` before fusing into `RollingCostGrid` (`global_frame: map`)
    keeps previously scanned `home = (47.0, 1.0)` pinned at `(47.0, 1.0)` instead of swinging it
    8.5 m north into `(47.0, 9.5)` and leaving `(47.0, 1.0)` as `-1` unknown!"""
    import math
    from ugv_traversability.elevation_map import RollingCostGrid, transform_xy_grid

    g = RollingCostGrid(length=110.0, resolution=0.20, recenter_dist=5.0, max_cost=90)
    xs = np.linspace(-3.0, 3.0, 121)
    X_loc, Y_loc = np.meshgrid(xs, xs)
    flat_cost = np.zeros_like(X_loc, dtype=np.int8)

    # 1) Mission start at home = (47.0, 1.0, yaw=3.05) in `map`, where `odom` = (0, 0, 0)
    yaw0 = 3.05
    T_gm_0 = np.array([
        [math.cos(yaw0), -math.sin(yaw0), 0.0, 47.0],
        [math.sin(yaw0),  math.cos(yaw0), 0.0,  1.0],
        [0.0,             0.0,            1.0,  0.0],
        [0.0,             0.0,            0.0,  1.0],
    ])
    Xg0, Yg0, rxg0, ryg0 = transform_xy_grid(T_gm_0, X_loc, Y_loc, 0.0, 0.0)
    g.move_to(rxg0, ryg0)
    g.update_from_local(Xg0, Yg0, flat_cost)

    # 2) 30 min later: robot is at (31.0, -12.5) in `map`, while raw `odom` has drifted +14 deg in yaw!
    #    `lidar_localizer` adjusted `T_map_odom` by -14 deg + translation offset to compensate.
    dyaw = math.radians(-14.0)
    yaw1 = yaw0 + dyaw
    T_gm_1 = np.array([
        [math.cos(yaw1), -math.sin(yaw1), 0.0, 45.2],
        [math.sin(yaw1),  math.cos(yaw1), 0.0,  8.5],
        [0.0,             0.0,            1.0,  0.0],
        [0.0,             0.0,            0.0,  1.0],
    ])
    # Robot in odom is at (20.0, 12.0) -> maps near (31, -12.5) in map
    Xg1, Yg1, rxg1, ryg1 = transform_xy_grid(T_gm_1, X_loc + 20.0, Y_loc + 12.0, 20.0, 12.0)
    g.move_to(rxg1, ryg1)
    g.update_from_local(Xg1, Yg1, flat_cost)

    # Historical cells scanned at home (47.0, 1.0) in `map` MUST remain cost=0 (not -1)!
    ix_h = int(np.floor((47.0 - g.origin[0]) / g.res))
    iy_h = int(np.floor((1.0 - g.origin[1]) / g.res))
    assert g.data[iy_h, ix_h] == 0, f'home cell drifted to unknown? got {g.data[iy_h, ix_h]}'


def test_node_reads_only_existing_params_and_yaml_has_no_removed_keys():
    """The node copies ROS parameters onto TraversabilityParams fields; a field that no longer exists (roughness,
    graded slope weights) would crash it at startup, and a stale yaml key would be silently ignored."""
    import re
    import yaml
    here = os.path.join(os.path.dirname(__file__), '..')
    node = open(os.path.join(here, 'ugv_traversability', 'traversability_node.py'), encoding='utf-8').read()
    fields = set(re.findall(r'^\s+p\.(\w+) = ', node, re.M))
    assert fields and all(hasattr(TraversabilityParams(), f) for f in fields), fields
    cfg = yaml.safe_load(open(os.path.join(here, 'config', 'traversability.yaml'), encoding='utf-8'))
    rp = cfg['terrain_traversability']['ros__parameters']
    for k in rp:
        assert 'rough' not in k and not k.endswith('_safe') and not k.startswith('weight_'), k
        assert f"'{k}'" in node, f'{k} in traversability.yaml is not read by the node'


def test_motion_clock_freezes_expiry_while_stationary_and_ages_when_driving():
    """Regression for 2026-12-02 forest run 3 (`new_forest3`):
    Standing still for 15-45 s during an acoustic hunt previously wiped out 85-95% of `RollingElevationMap`
    because a 16-ring lidar only hits discrete rings (>= 0.85 m). `MotionClock` must freeze aging while the
    robot stands still and resume normal 1x aging once the robot translates or rotates."""
    from ugv_traversability.elevation_map import MotionClock, RollingElevationMap

    clk = MotionClock(min_dist=0.01, min_yaw=0.015, max_step=0.5)
    m = RollingElevationMap(length=8.0, resolution=0.05, alpha=0.4, max_age=12.0)
    m.move_to(0.0, 0.0)

    # Initial scan while arriving at (0, 0) fills a patch of ground and a nearby bush obstacle
    xs, ys = np.meshgrid(np.linspace(-1.5, 1.5, 31), np.linspace(-1.5, 1.5, 31))
    pts = np.column_stack([xs.ravel(), ys.ravel(), np.zeros(xs.size)])
    pts = np.vstack([pts, [[0.55, 0.35, 0.25]]])
    t_m = clk.update(0.0, 0.0, 0.0, stamp=100.0)
    m.insert(pts, t_m)
    known_initial = int(np.isfinite(m.h).sum())
    assert known_initial >= 500

    # Stand still for 45 s (simulating a long frog-listening stop): zero cells may expire!
    for dt in np.linspace(0.1, 45.0, 90):
        t_m = clk.update(0.002, -0.001, 0.003, stamp=100.0 + float(dt))
        m.expire(t_m)
    assert t_m == pytest.approx(0.0)
    assert int(np.isfinite(m.h).sum()) == known_initial

    # Resume driving at 0.25 m/s: first step advances at most max_step (0.5 s), and after >12.5 s of driving
    # unrefreshed cells behind the robot cleanly expire.
    x = 0.0
    for k in range(1, 140):   # 14.0 s at 10 Hz -> 3.5 m driven, > 12.0 s of motion
        x += 0.025
        t_m = clk.update(x, 0.0, 0.0, stamp=145.0 + 0.1 * k)
    assert 13.5 <= t_m <= 14.5
    m.expire(t_m)
    assert int(np.isfinite(m.h).sum()) == 0


def _patchy_terrain(seed, n=60):
    """Rolling ground with a ledge, sensor noise and unmeasured cells."""
    rng = np.random.default_rng(seed)
    X, Y = grid(n)
    h = 0.10 * np.sin(1.7 * X) + 0.08 * np.cos(1.3 * Y) - 0.35 * (X > 0.9) + rng.normal(0, 0.006, X.shape)
    h[rng.random(X.shape) < 0.45] = np.nan
    return h, X, Y


def test_fast_step_heights_match_sorting_every_window():
    """The running two-smallest/two-largest pass must give exactly what sorting each window gives."""
    res, radius, k = 0.05, 0.10, 2
    for seed, trim in ((0, 0), (1, 1), (2, 1)):
        h, _, _ = _patchy_terrain(seed)
        gx, gy = robust_gradient(h, res, 0.15)
        got = step_heights(h, res, radius, gx, gy, trim=trim)
        gx, gy = np.nan_to_num(gx), np.nan_to_num(gy)
        hp = np.pad(h, k, constant_values=np.nan)
        want = np.full(h.shape, np.nan)
        for iy, ix in zip(*np.nonzero(np.isfinite(h))):
            r = np.array([hp[iy + k + dy, ix + k + dx] - res * (gx[iy, ix] * dx + gy[iy, ix] * dy)
                          for dy in range(-k, k + 1) for dx in range(-k, k + 1)])
            r = np.sort(r[np.isfinite(r)])
            if len(r) >= 2:
                cut = trim if len(r) >= 2 * trim + 3 else 0
                want[iy, ix] = r[len(r) - 1 - cut] - r[cut]
        np.testing.assert_allclose(got, want, atol=1e-12, equal_nan=True)


def test_fast_plane_fit_matches_least_squares():
    h, _, _ = _patchy_terrain(3)
    res, k = 0.05, 3
    a, b, zc, ok, resid = fit_planes(h, res, 0.15, 0.3, with_residual=True)
    cells = np.argwhere(ok)
    assert len(cells) > 500
    for iy, ix in cells[::37]:
        y0, x0 = max(iy - k, 0), max(ix - k, 0)
        win = h[y0:iy + k + 1, x0:ix + k + 1]
        wy, wx = np.nonzero(np.isfinite(win))
        A = np.stack([(wx + x0 - ix) * res, (wy + y0 - iy) * res, np.ones(len(wx))], axis=1)
        z = win[wy, wx]
        sol = np.linalg.lstsq(A, z, rcond=None)[0]
        np.testing.assert_allclose([a[iy, ix], b[iy, ix], zc[iy, ix]], sol, atol=1e-8)
        np.testing.assert_allclose(resid[iy, ix], np.sqrt(np.mean((z - A @ sol) ** 2)), atol=1e-8)
    half = np.zeros(h.shape, dtype=bool)
    half[:, :30] = True
    ok_half = fit_planes(h, res, 0.15, 0.3, only=half)[3]
    assert np.array_equal(ok_half, ok & half)


def test_dropoff_ray_march_matches_walking_each_ray():
    """Reference: walk every 2 deg ray outward and compare each return with the last smooth ground before it."""
    p = TraversabilityParams(step_outlier_trim=1, slope_critical_deg=23.0, convex_horizon_range=0.0)
    flagged = 0
    for seed in range(4):
        h, X, Y = _patchy_terrain(seed)
        a, b, _, ok = fit_planes(h, p.resolution, p.plane_radius, p.min_valid_ratio)
        gx, gy = robust_gradient(h, p.resolution, p.plane_radius)
        step = step_heights(h, p.resolution, p.step_radius, gx, gy, trim=1)
        slope = np.degrees(np.arctan(np.hypot(a, b)))
        drop, cliff, _ = detect_dropoffs(h, p, ok, slope, gx, gy, step, sensor_xy=(0.0, 0.0), X=X, Y=Y)

        r = np.hypot(X, Y)
        smooth = np.isfinite(h) & ok & (np.nan_to_num(step) < p.step_critical)
        ray = np.clip(np.floor((np.arctan2(Y, X) + np.pi) * (180 / (2 * np.pi))).astype(int), 0, 179)
        want = {'drop': np.zeros(h.shape, bool), 'cliff': np.zeros(h.shape, bool)}
        for az in range(180):
            cells = np.argwhere(np.isfinite(h) & (ray == az) & (r >= 0.15) & (r <= p.dropoff_max_range))
            anchor = None
            for c in sorted(map(tuple, cells), key=lambda c: r[c]):
                if anchor is not None:
                    dr, dz = r[c] - r[anchor], h[anchor] - h[c]
                    if dr >= 1.5 * p.resolution and dz >= p.dropoff_min_depth \
                            and dz / dr >= np.tan(np.radians(p.slope_critical_deg)):
                        kinds = ['drop'] + (['cliff'] if dz / dr >= np.tan(np.radians(50.0)) else [])
                        for kind in kinds:
                            want[kind][anchor] = True
                            if dr <= 0.60:
                                want[kind][c] = True
                if smooth[c]:
                    anchor = c
        for got, w in ((drop, want['drop']), (cliff, want['cliff'])):
            grown = np.zeros(h.shape, bool)          # detect_dropoffs thickens the lip by one measured cell
            for iy, ix in np.argwhere(w):
                grown[max(iy - 1, 0):iy + 2, max(ix - 1, 0):ix + 2] = True
            assert np.array_equal(got, w | (grown & np.isfinite(h)))
        flagged += int(want['drop'].sum())
    assert flagged > 50


def test_node_receives_tf_on_its_own_thread():
    """Regression (2026-12-10 forest runs): TF shared the node's only thread with a 105-129 ms map computation every
    125 ms. Poses came too late, up to 143 of 160 clouds per 10 s were dropped, and /obstacles was seconds old."""
    src = open(os.path.join(os.path.dirname(__file__), '..', 'ugv_traversability', 'traversability_node.py'),
               encoding='utf-8').read()
    assert 'TransformListener(self.tf_buffer, None, spin_thread=True)' in src


def test_rolling_cost_grid_driven_corridor_resists_redbox_trap_on_20_deg_shelf():
    """Regression for hill runs H7/H8/H10/H11 (red-box trap on ~20 deg shelf):
    1) Cells marked via `mark_driven(rx, ry, radius=0.22)` cannot be graduated to lethal `100` by
       noisy far-range slope scans (even after 10 consecutive `lethal_mask=True` updates) and stay
       capped at `<= driven_max_cost` (78 < survey `path_max_cost` 87), preserving the road home.
    2) Adjacent UNDRIVEN hillside cells (> 0.35 m off the track) still graduate normally to `100`
       after `lethal_confirm_hits` scans.
    3) `driven_ok` shifts cleanly on `move_to()`, survives `clear_lethals()`, and resets on `reset()`.
    4) `robot_tilt_deg` gates safe grounding (`< slope_critical_deg - 1.0`) vs tipping/capsized poses."""
    from ugv_traversability.elevation_map import RollingCostGrid, robot_tilt_deg

    g = RollingCostGrid(length=40.0, resolution=0.20, recenter_dist=5.0, alpha=0.5,
                        max_cost=90, lethal_confirm_hits=4, driven_max_cost=78)
    g.move_to(0.0, 0.0)
    X, Y = grid(n=120)  # [-3, 3] m at 5 cm

    # Rover drives east along the y=0 shelf from x=-2.0 to x=+2.0 while safely tilted at 20 deg (< 22 deg)
    assert robot_tilt_deg(imu_rp=(0.0, np.radians(20.0))) == pytest.approx(20.0, abs=0.1)
    assert robot_tilt_deg(imu_rp=(0.0, np.radians(24.0))) > 22.0
    assert robot_tilt_deg(T_fr=np.diag([1.0, 1.0, np.cos(np.radians(75.0)), 1.0])) == pytest.approx(75.0, abs=0.1)
    assert robot_tilt_deg(None, None) is None

    for rx in np.linspace(-2.0, 2.0, 21):
        assert g.mark_driven(float(rx), 0.0, radius=0.22) > 0

    # Now noisy far-range scans push the ENTIRE 20 deg shelf AND adjacent hillside past 23 deg for 10 scans!
    noisy_cost = np.full_like(X, 90, dtype=np.int8)
    noisy_lethal = np.ones_like(X, dtype=bool)
    for _ in range(10):
        g.update_from_local(X, Y, noisy_cost, lethal_mask=noisy_lethal)

    # 1) Every driven road cell along y=0 stays <= 78 (strictly < 87 path_max_cost and NEVER 100 lethal!)
    for rx in np.linspace(-1.8, 1.8, 19):
        ix = int(np.floor((rx - g.origin[0]) / g.res))
        iy = int(np.floor((0.0 - g.origin[1]) / g.res))
        assert g.driven_ok[iy, ix]
        assert 0 <= g.data[iy, ix] <= 78, f'driven road cell at x={rx:.1f} closed with cost={g.data[iy, ix]}'
        assert g.lethal_hits[iy, ix] < g.lethal_confirm_hits

    # 2) Undriven steep hillside 1.2 m north of the road STILL graduates normally to lethal 100!
    ix_mid = int(np.floor((0.0 - g.origin[0]) / g.res))
    iy_cliff = int(np.floor((1.2 - g.origin[1]) / g.res))
    assert not g.driven_ok[iy_cliff, ix_mid]
    assert g.data[iy_cliff, ix_mid] == 100

    # 3) Shift grid via move_to(8.0, 0.0): driven corridor provenance shifts with the map!
    g.move_to(8.0, 0.0)
    ix_s = int(np.floor((0.0 - g.origin[0]) / g.res))
    iy_s = int(np.floor((0.0 - g.origin[1]) / g.res))
    assert g.driven_ok[iy_s, ix_s] and g.data[iy_s, ix_s] <= 78

    # 4) clear_lethals preserves driven_ok while wiping >=65 marks; reset clears everything
    g.clear_lethals(keep_below=65)
    assert g.driven_ok[iy_s, ix_s]
    assert g.data[int(np.floor((1.2 - g.origin[1]) / g.res)), ix_s] == -1
    g.reset()
    assert not g.driven_ok.any() and (g.data == -1).all()
