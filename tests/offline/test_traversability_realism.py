"""Traversability realism & robustness regression tests.

Covers:
  - Attitude error sensitivity (0 deg, 0.5 deg, 1.0 deg at 1-2 m and 2-4 m) on obstacle-free ground
  - Curb, boulder, and tree-trunk recall with trimmed step & range-weighted fusion enabled
  - Low-branch clearance (max_height_above_robot <= 0.5 m instead of 0.9 m)
  - Boxed-in early footprint clamping & RollingCostGrid global persistence
"""
import math
import numpy as np
import pytest

from ugv_traversability.cloud_utils import apply, rpy_to_rot
from ugv_traversability.elevation_map import RollingCostGrid, RollingElevationMap
from ugv_traversability.features import TraversabilityParams, clamp_footprint_cost, compute_traversability


def _params_from_yaml(trav_cfg):
    rp = trav_cfg['terrain_traversability']['ros__parameters']
    p = TraversabilityParams(
        resolution=float(rp.get('resolution', 0.05)),
        plane_radius=float(rp.get('plane_radius', 0.15)),
        step_radius=float(rp.get('step_radius', 0.10)),
        step_outlier_trim=int(rp.get('step_outlier_trim', 1)),
        min_valid_ratio=float(rp.get('min_valid_ratio', 0.3)),
        min_step_cells=int(rp.get('min_step_cells', 6)),
        min_support_spread_m=float(rp.get('min_support_spread_m', 0.035)),
        slope_safe_deg=float(rp.get('slope_safe_deg', 8.0)),
        slope_critical_deg=float(rp.get('slope_critical_deg', 24.0)),
        slope_max_cost=int(rp.get('slope_max_cost', 82)),
        step_critical=float(rp.get('step_critical', 0.045)),
        far_plane_radius=float(rp.get('far_plane_radius', 0.55)),
        far_min_cells=int(rp.get('far_min_cells', 12)),
        far_min_spread_m=float(rp.get('far_min_spread_m', 0.09)),
        far_max_residual_m=float(rp.get('far_max_residual_m', 0.030)),
        ring_bridge_max_gap_m=float(rp.get('ring_bridge_max_gap_m', 1.60)),
    )
    return p, rp


def _sim_lidar_flat_ground(n_scans, attitude_sigma_deg, trav_cfg, seed=0):
    """Simulate a 16-ch lidar (-16..+16 deg) scanning obstacle-free flat ground while the robot
    moves slowly with Gaussian roll/pitch attitude error of `attitude_sigma_deg`."""
    p, rp = _params_from_yaml(trav_cfg)
    rng = np.random.default_rng(seed)
    m = RollingElevationMap(
        length=float(rp.get('map_length', 8.0)),
        resolution=p.resolution,
        alpha=float(rp.get('fusion_alpha', 0.35)),
        max_age=float(rp.get('max_age', 12.0)),
    )
    rw_scale = float(rp.get('range_weight_scale', 1.5))
    stab = bool(rp.get('stabilize_attitude', True))
    az = np.linspace(-math.pi, math.pi, 360, endpoint=False)
    # 8 beams below horizon (-16 .. -2 deg) hitting flat ground z=0 from lidar height 0.15 m
    elev_deg = np.linspace(-16.0, -2.0, 8)
    z_lidar = 0.15
    base_pts = []
    for el in elev_deg:
        r = z_lidar / math.tan(math.radians(-el))
        if 0.3 <= r <= 4.5:
            xs = r * np.cos(az)
            ys = r * np.sin(az)
            zs = np.full_like(xs, -z_lidar)  # in lidar frame
            base_pts.append(np.stack([xs, ys, zs], axis=1))
    pts_lidar = np.vstack(base_pts)

    rx, ry = 0.0, 0.0
    m.move_to(rx, ry)
    for k in range(n_scans):
        t = k * 0.1
        rx = 0.04 * k  # slowly advancing 0.4 m/s
        m.move_to(rx, ry)
        # Noisy lidar range (~6 mm) + attitude estimation error (roll, pitch)
        noisy = pts_lidar + rng.normal(0.0, 0.006, pts_lidar.shape)
        er = math.radians(rng.normal(0.0, attitude_sigma_deg))
        ep = math.radians(rng.normal(0.0, attitude_sigma_deg))
        T = np.eye(4)
        T[:3, :3] = rpy_to_rot(er, ep, 0.0)
        T[:3, 3] = (rx, ry, z_lidar)
        pts_w = apply(T, noisy)
        m.insert(pts_w, t, sensor_xy=(rx, ry), range_weight_scale=rw_scale, stabilize_attitude=stab)
        m.set_footprint(rx, ry, 0.0, 0.12, t)

    L = compute_traversability(m.h, p)
    X, Y = m.cell_centers()
    cost = clamp_footprint_cost(L['cost'], X, Y, rx, ry, 0.20, 50)
    dist = np.hypot(X - rx, Y - ry)
    known = cost >= 0
    near_m = known & (dist >= 1.0) & (dist <= 2.0)
    far_m = known & (dist > 2.0) & (dist <= 4.0)
    near_lethal = float((cost[near_m] >= 100).mean()) if near_m.any() else 0.0
    far_lethal = float((cost[far_m] >= 100).mean()) if far_m.any() else 0.0
    return near_lethal, far_lethal


def test_attitude_error_sensitivity_stays_bounded(trav_cfg):
    """Regression for Realism #1 (before fix: 0.5 deg -> 11-18% near / 39-47% far;
    1.0 deg -> 54-60% near / 76-84% far false lethal cells on obstacle-free ground!).
    With range-weighted fusion + trimmed step + smoother alpha, false lethal rates drop dramatically."""
    near0, far0 = _sim_lidar_flat_ground(25, 0.0, trav_cfg, seed=0)
    near05, far05 = _sim_lidar_flat_ground(25, 0.5, trav_cfg, seed=1)
    near10, far10 = _sim_lidar_flat_ground(25, 1.0, trav_cfg, seed=2)
    assert near0 < 0.01 and far0 < 0.01, f'0 deg noise false lethal: near={near0:.2%}, far={far0:.2%}'
    assert near05 < 0.05, f'0.5 deg near false lethal too high: {near05:.2%} (was 11-18%)'
    assert far05 < 0.15, f'0.5 deg far false lethal too high: {far05:.2%} (was 39-47%)'
    assert near10 < 0.15, f'1.0 deg near false lethal too high: {near10:.2%} (was 54-60%)'
    assert far10 < 0.35, f'1.0 deg far false lethal too high: {far10:.2%} (was 76-84%)'


def test_trimmed_step_still_catches_real_curbs_and_trunks(trav_cfg):
    """Trimming single-cell attitude spikes must NEVER miss a real 5 cm curb or 15 cm tree trunk."""
    p, _ = _params_from_yaml(trav_cfg)
    n = 80
    x = (np.arange(n) - n / 2) * p.resolution
    X, Y = np.meshgrid(x, x)

    # 1) 5.5 cm curb
    h_curb = np.where(X > 0.0, 0.055, 0.0)
    L_curb = compute_traversability(h_curb, p)
    col = np.argmin(np.abs(X[0]))
    assert (L_curb['cost'][10:-10, col - 1:col + 2].max(axis=1) == 100).all()

    # 2) 15x15 cm trunk
    h_trunk = np.zeros_like(X)
    h_trunk[(np.abs(X) < 0.075) & (np.abs(Y) < 0.075)] = 0.25
    L_trunk = compute_traversability(h_trunk, p)
    c = n // 2
    assert L_trunk['cost'][c, c] == 100

    # 3) Single-cell noisy 6 cm spike on flat ground IS rejected by step_outlier_trim >= 1
    h_spike = np.zeros_like(X)
    h_spike[c, c] = 0.06
    L_spike = compute_traversability(h_spike, p)
    assert L_spike['step'][c, c] < p.step_critical


def test_low_branches_ignored_above_chassis_clearance(trav_cfg):
    """Regression: max_height_above_robot=0.9 m treated overhead branches 0.5-0.9 m above the
    27 cm tall rover as impassable walls. Must be <= 0.50 m."""
    _, rp = _params_from_yaml(trav_cfg)
    max_h = float(rp['max_height_above_robot'])
    assert 0.30 <= max_h <= 0.50, f'max_height_above_robot={max_h} m (must clear branches >= 0.5 m)'


def test_global_cost_grid_caps_non_lethal_and_keeps_unseen_unknown():
    """RollingCostGrid must cap slope costs <= 90 (<100 lethal) and leave unseen cells -1."""
    g = RollingCostGrid(length=40.0, resolution=0.20, recenter_dist=5.0, alpha=0.5, max_cost=90)
    g.move_to(0.0, 0.0)
    x = np.linspace(-2.0, 2.0, 81)
    X, Y = np.meshgrid(x, x)
    local = np.full_like(X, -1, dtype=np.int8)
    local[(X > -1.0) & (X < 1.0) & (Y > -1.0) & (Y < 1.0)] = 45
    local[(X > 0.5) & (X < 1.0) & (Y > 0.5) & (Y < 1.0)] = 100
    g.update_from_local(X, Y, local)
    assert int(g.data.max()) <= 90
    assert (g.data == -1).mean() > 0.90  # outside scanned patch stays unknown (-1)


def test_footprint_never_raises_ground_into_fake_step_when_z_est_drifts():
    """Regression for live forest drive stall at (42.0, 1.85) on an 8 deg side-slope:
    when open-loop z_est drifted +5 cm above scanned ground, set_footprint raised real ground
    cells up to z_est, stamping a fake 5 cm lethal curb directly behind the wheels."""
    m = RollingElevationMap(length=4.0, resolution=0.05, alpha=1.0)
    m.move_to(0.0, 0.0)
    X, Y = m.cell_centers()
    slope = np.tan(np.radians(8.0))
    m.h[:, :] = 0.070 + slope * Y
    m.stamp[:, :] = 1.0
    normal = np.array([0.0, -np.sin(np.radians(8.0)), np.cos(np.radians(8.0))])

    z_map = m.ground_height_at(0.0, 0.0, normal=normal)
    assert z_map is not None and abs(z_map - 0.070) < 0.005

    m.set_footprint(0.0, 0.0, 0.123, 0.12, 2.0, normal=normal)
    L = compute_traversability(m.h, TraversabilityParams(step_outlier_trim=1))
    near = (np.hypot(X, Y) < 1.0) & (L['cost'] >= 0)
    assert int((L['cost'][near] >= 100).sum()) == 0, 'set_footprint stamped a fake lethal curb on drifted z_est'


def test_published_terrain_fits_the_robot_tf_with_3d_odometry():
    """Regression (2026-11-24): in RViz the terrain floated above the robot. With 3D odometry the map keeps its own
    drift-free height; what is published must be moved by the drift, so it touches the wheels in the viewer's TF."""
    from ugv_traversability.elevation_map import height_shift
    T_tf, T_fr = np.eye(4), np.eye(4)
    T_tf[2, 3], T_fr[2, 3] = 2.40, 2.65           # odometry has drifted 0.25 m down
    ground_in_map = 2.65
    assert abs(ground_in_map - height_shift(T_fr, T_tf, odom_2d=False) - T_tf[2, 3]) < 1e-9
    assert height_shift(T_fr, T_tf, odom_2d=True) == 0.0       # 2D odometry: no height in the TF to fit


def test_sparse_frontier_rim_on_steep_slope_never_defaults_to_free_green(trav_cfg):
    """Regression (2026-11-25 hill red-zone bug): at the outer rim of a scan on a 26 deg hillside,
    sparse lidar hits have < min_valid_ratio cells in the 7x7 plane window (`ok=False`, `slope=NaN`)
    while `step_heights` is finite (< step_critical). Previously `known` included those cells and
    defaulted NaN slope to `s_n = 0.0` (cost=0 green!), luring frontier exploration onto steep cliffs."""
    p, _ = _params_from_yaml(trav_cfg)
    n = 80
    x = (np.arange(n) - n / 2) * p.resolution
    X, Y = np.meshgrid(x, x)
    h = np.tan(math.radians(26.0)) * X
    # Beyond X = 0.5 is unseen (NaN); in the sparse frontier band 0.25..0.50 only isolated pairs exist
    h[X > 0.50] = np.nan
    rim = (X > 0.25) & (X <= 0.50)
    keep = ((np.arange(n)[:, None] % 5 == 0) & (np.arange(n)[None, :] % 4 == 0))
    h[rim & ~keep] = np.nan

    layers = compute_traversability(h, p)
    cost = layers['cost']
    tcost = layers['terrain_cost']
    # No known cell anywhere on this 26 deg hillside may be marked low-cost (< 65) or free (0)!
    assert not np.any((cost >= 0) & (cost < 65)), (
        f'sparse frontier rim on 26 deg slope leaked fake low-cost cells: {np.unique(cost[(cost >= 0) & (cost < 65)])}')
    assert not np.any((tcost >= 0) & (tcost < 65)), (
        f'global terrain_cost leaked fake low-cost cells on 26 deg slope: {np.unique(tcost[(tcost >= 0) & (tcost < 65)])}')
    # Dense interior of the 26 deg slope is strictly lethal (100)
    dense = (X > -1.0) & (X < 0.0) & (np.abs(Y) < 1.0)
    assert (cost[dense] == 100).all()


def test_deep_downhill_points_retained_and_persistent_cliff_graduates_in_global_grid(trav_cfg):
    """Regression (2026-11-26 hill drop-off):
    1) `max_depth_below_robot` must be >= 10 m so lower-hillside/valley returns > 2 m below the rover
       are kept rather than silently dropped into `-1` unknown.
    2) `RollingCostGrid` keeps single-scan noise <= 90, promotes confirmed steep slopes/drop-offs to
       100 after `global_lethal_confirm_hits` updates, and self-clears if later seen flat."""
    p, rp = _params_from_yaml(trav_cfg)
    assert float(rp['max_depth_below_robot']) >= 10.0
    confirm_n = int(rp.get('global_lethal_confirm_hits', 4))
    assert 2 <= confirm_n <= 8

    g = RollingCostGrid(length=40.0, resolution=0.20, recenter_dist=5.0, alpha=0.5,
                        max_cost=int(rp.get('global_max_cost', 90)), lethal_confirm_hits=confirm_n)
    g.move_to(0.0, 0.0)
    x = np.linspace(-2.0, 2.0, 81)
    X, Y = np.meshgrid(x, x)
    terr = np.where(X > 0.5, 90, 0).astype(np.int8)
    lmask = X > 0.5
    g.update_from_local(X, Y, terr, lethal_mask=lmask)
    assert int(g.data.max()) <= 90  # single scan never locks lethal
    for _ in range(confirm_n - 1):
        g.update_from_local(X, Y, terr, lethal_mask=lmask)
    assert int(g.data.max()) == 100


def _raycast_16ch_lidar_heightfield(rx, ry, z_lidar, z_fn, max_r=4.4, n_az=720):
    """Raycast the ugv_pro_audio 16-ch 3D lidar (-16..+16 deg) against an analytic terrain `z_fn(x, y)`."""
    az = np.linspace(-math.pi, math.pi, n_az, endpoint=False)
    elev_deg = np.linspace(-16.0, 16.0, 16)
    pts = []
    rs = np.arange(0.30, max_r, 0.03)
    ca = np.cos(az)[:, None]
    sa = np.sin(az)[:, None]
    X_ray = rx + ca * rs[None, :]
    Y_ray = ry + sa * rs[None, :]
    Z_terr = z_fn(X_ray, Y_ray)
    for el in elev_deg:
        tan_el = math.tan(math.radians(el))
        Z_beam = z_lidar + tan_el * rs[None, :]
        hit = Z_beam <= Z_terr
        any_hit = hit.any(axis=1)
        if not any_hit.any():
            continue
        first_idx = np.argmax(hit[any_hit], axis=1)
        rows = np.nonzero(any_hit)[0]
        pts.append(np.stack([X_ray[rows, first_idx], Y_ray[rows, first_idx], Z_terr[rows, first_idx]], axis=1))
    return np.vstack(pts) if pts else np.empty((0, 3))


def test_graded_foothill_marked_beyond_camera_while_single_ring_stays_unknown(trav_cfg):
    """Regression for Dec 10 hill Issue #2 (foothill border planning):
    1) Beyond the 2.0 m depth-camera cutoff, multi-ring 3D lidar hits on a rising foothill
       (14 deg -> 20 deg -> 26 deg) score graded non-zero costs (15..82) on the foothill and
       lethal (100 local / 90 global) at >= 23 deg, while flat road stays cost 0.
    2) An isolated single 1D lidar ring floating in unknown space still stays `-1` unknown."""
    p, _ = _params_from_yaml(trav_cfg)
    m = RollingElevationMap(length=8.0, resolution=p.resolution, alpha=1.0)
    m.move_to(0.0, 0.0)

    # Flat road for y <= 1.2 m; quadratic rising foothill for y > 1.2 m:
    # dz/dy = 0.22 * (y - 1.2) -> ~14.8 deg at y=2.4 m, ~19.4 deg at y=2.8 m, ~25.9 deg at y=3.4 m
    def z_hill(x, y):
        u = np.maximum(y - 1.2, 0.0)
        return 0.11 * (u ** 2)

    # Depth camera fills near-field r <= 2.0 m; 16-ch lidar covers out to 4.4 m
    X, Y = m.cell_centers()
    cam = np.hypot(X, Y) <= 1.95
    cam_pts = np.stack([X[cam], Y[cam], z_hill(X[cam], Y[cam])], axis=1)
    lidar_pts = _raycast_16ch_lidar_heightfield(0.0, 0.0, 0.18, z_hill, max_r=4.3)
    m.insert(cam_pts, 1.0)
    m.insert(lidar_pts, 1.0)

    L = compute_traversability(m.h, p, sensor_xy=(0.0, 0.0), X=X, Y=Y)
    tc = L['terrain_cost']
    c = L['cost']

    # Flat road south (y in [-2.8, -0.5], |x| < 1.0) has 0 cost out past 2.5 m
    flat_far = (Y >= -2.9) & (Y <= -2.1) & (np.abs(X) < 0.8) & (tc >= 0)
    assert flat_far.any() and (tc[flat_far] == 0).all()

    # Mid foothill (y in [2.2, 2.55], ~13-16 deg, > 2.2 m beyond camera!): graded > 10 and < 55
    mid_fh = (Y >= 2.20) & (Y <= 2.55) & (np.abs(X) < 0.8) & (tc >= 0)
    assert mid_fh.any(), 'foothill beyond 2 m camera cutoff remained completely unmapped (-1)!'
    assert float(np.median(tc[mid_fh])) >= 15.0 and float(np.median(tc[mid_fh])) < 55.0

    # Upper foothill border (y in [2.70, 2.95], ~18.3-21.0 deg): >= frontier_max_cost (55) yet <= slope_max_cost (82)
    border_fh = (Y >= 2.70) & (Y <= 2.95) & (np.abs(X) < 0.8) & (tc >= 0)
    assert border_fh.any()
    assert float(np.median(tc[border_fh])) >= 55.0
    assert int(tc[border_fh].max()) <= p.slope_max_cost

    # Steep >= 23 deg hillside (y in [3.35, 3.75], ~25-28 deg): lethal (100 local, 90 single-scan global)
    steep_fh = (Y >= 3.35) & (Y <= 3.75) & (np.abs(X) < 0.8) & (c >= 0)
    assert steep_fh.any()
    assert (c[steep_fh] == 100).mean() > 0.85
    assert (tc[steep_fh] == 90).mean() > 0.85

    # Single isolated 1D lidar ring at r = 2.8 m with NO inner ground support stays -1 unknown
    m_single = RollingElevationMap(length=8.0, resolution=p.resolution, alpha=1.0)
    m_single.move_to(0.0, 0.0)
    az = np.linspace(-math.pi, math.pi, 720, endpoint=False)
    ring_only = np.stack([2.8 * np.cos(az), 2.8 * np.sin(az), np.full_like(az, 0.5)], axis=1)
    m_single.insert(ring_only, 1.0)
    Xs, Ys = m_single.cell_centers()
    Ls = compute_traversability(m_single.h, p, sensor_xy=(0.0, 0.0), X=Xs, Y=Ys)
    assert (Ls['cost'] == -1).all(), 'isolated single 1D lidar ring must remain unknown (-1)'


def test_wheelslip_odom_shift_and_z_climb_do_not_ghost_or_tear_open_corridor(trav_cfg):
    """Regression for Dec 10 hill Issue #1, Option A (`boxed_in_12568.npz` & `home_stuck_12606.npz`):
    During uphill wheelspin, wheel+IMU `odom` drifts (-1.5 m, +1.25 m, +8 deg yaw) and +0.48 m in Z
    (+2.4 cm/scan > old 2.0 cm cap!) while `lidar_localizer` shifts `T_map_odom` to keep `map` true.
    With `apply_frame_delta` + pre-insert `anchor_height_step(..., fast_thresh=0.04)`, pre-slip bushes
    never project a ghost red wall across the 2.0 m open corridor and open ground never tears into steps."""
    from ugv_traversability.elevation_map import anchor_height_step, transform_xy_grid

    p, rp = _params_from_yaml(trav_cfg)
    m = RollingElevationMap(length=8.0, resolution=p.resolution, alpha=float(rp.get('fusion_alpha', 0.35)))
    g = RollingCostGrid(length=30.0, resolution=0.20, max_cost=90, lethal_confirm_hits=4)

    # True world in `map`: 10 deg sloped open corridor along y, flanked by two bushes at x = +-1.65, y = -2.2
    slope_y = math.tan(math.radians(10.0))
    normal_map = np.array([0.0, -math.sin(math.radians(10.0)), math.cos(math.radians(10.0))])

    def sample_world_in_map():
        xs, ys = np.meshgrid(np.linspace(-2.5, 2.5, 101), np.linspace(-3.4, 1.2, 93))
        xm, ym = xs.ravel(), ys.ravel()
        zm = slope_y * ym
        b_left = (xm + 1.65) ** 2 + (ym + 2.2) ** 2 <= 0.45 ** 2
        b_right = (xm - 1.65) ** 2 + (ym + 2.2) ** 2 <= 0.45 ** 2
        zm[b_left | b_right] += 0.38
        return np.stack([xm, ym, zm], axis=1)

    pts_map_true = sample_world_in_map()
    T_gm_ref = None
    z_fix = 0.0

    # 25 scans: robot physically stationary at map (0, 0, 0), while odom slips (-1.50, +1.25, +8 deg) & +0.48 m Z
    for k in range(25):
        u = max(0, k - 4) / 20.0
        ox = -1.50 * u
        oy = 1.25 * u
        oyaw = math.radians(8.0 * u)
        oz = 0.48 * u  # 2.4 cm/scan Z climb during wheelspin!

        # True robot pose in map is I -> T_map_odom = inv(T_odom_robot)
        T_odom_robot = np.eye(4)
        T_odom_robot[:3, :3] = rpy_to_rot(math.radians(10.0), 0.0, oyaw)
        T_odom_robot[:3, 3] = (ox, oy, oz)
        # Planar map <- odom published by lidar_localizer (x, y, z, yaw)
        c_y, s_y = math.cos(-oyaw), math.sin(-oyaw)
        T_gm = np.eye(4)
        T_gm[:3, :3] = rpy_to_rot(0.0, 0.0, -oyaw)
        T_gm[0, 3] = -(c_y * ox - s_y * oy)
        T_gm[1, 3] = -(s_y * ox + c_y * oy)

        # Sensor points in raw odom (before z_fix): inv(T_gm) @ pts_map + oz offset
        T_mg = np.linalg.inv(T_gm)
        pts_odom_raw = apply(T_mg, pts_map_true)
        pts_odom_raw[:, 2] += oz

        if m.origin is None or T_gm_ref is None:
            T_gm_ref = T_gm.copy()
        else:
            mode, dx, dy = m.apply_frame_delta(T_mg @ T_gm_ref)
            if mode == 'warped':
                T_gm_ref = T_gm.copy()
            elif mode == 'translated':
                S_inv = np.eye(4)
                S_inv[0, 3], S_inv[1, 3] = -dx, -dy
                T_gm_ref = T_gm_ref @ S_inv

        m.move_to(ox, oy)
        zr = oz + z_fix
        rot_z = rpy_to_rot(0.0, 0.0, oyaw)
        n_odom = rot_z @ normal_map
        z_map = m.ground_height_at(ox, oy, normal=n_odom)
        dz = anchor_height_step(z_map, zr, fast_thresh=0.04)
        z_fix += dz
        zr += dz

        pts_ins = pts_odom_raw.copy()
        pts_ins[:, 2] += z_fix
        m.insert(pts_ins, float(k) * 0.1, sensor_xy=(ox, oy), stabilize_attitude=True)
        m.set_footprint(ox, oy, z_map if z_map is not None else zr, 0.12, float(k) * 0.1, normal=n_odom)

        X, Y = m.cell_centers()
        L = compute_traversability(m.h, p, sensor_xy=(ox, oy), X=X, Y=Y)
        Xg, Yg, rx_g, ry_g = transform_xy_grid(T_gm, X, Y, ox, oy)
        g.move_to(rx_g, ry_g)
        lethal_slope = (L['cost'] >= 100) & (
            (np.nan_to_num(L['slope_deg']) >= p.slope_critical_deg) | L['dropoff_lethal'])
        g.update_from_local(Xg, Yg, L['terrain_cost'], lethal_mask=lethal_slope)

    # Inspect final local cost mapped into true `map` coordinates AND persistent RollingCostGrid
    X, Y = m.cell_centers()
    L_end = compute_traversability(m.h, p, sensor_xy=(ox, oy), X=X, Y=Y)
    cost_end = clamp_footprint_cost(L_end['cost'], X, Y, ox, oy, 0.20, 50)
    Xg, Yg, _, _ = transform_xy_grid(T_gm, X, Y, ox, oy)

    # 1) Open 1.6 m corridor between the bushes (|x_map| <= 0.80, y_map in [-3.0, +0.6]) has ZERO lethal cells!
    corridor = (np.abs(Xg) <= 0.80) & (Yg >= -3.0) & (Yg <= 0.6) & (cost_end >= 0)
    assert corridor.sum() > 400
    assert int((cost_end[corridor] >= 100).sum()) == 0, (
        f'wheelspin tore/ghosted {int((cost_end[corridor] >= 100).sum())} lethal cells across open corridor!')

    # 2) Both real bushes remain lethal (100) at their true map positions (+-1.65, -2.2), never shifted +1.5 m!
    for bx in (-1.65, 1.65):
        bush_ring = (((Xg - bx) ** 2 + (Yg + 2.2) ** 2) <= 0.50 ** 2) & (((Xg - bx) ** 2 + (Yg + 2.2) ** 2) >= 0.30 ** 2)
        assert (cost_end[bush_ring] == 100).any(), f'real bush at ({bx}, -2.2) lost during slip compensation'


def test_far_field_lidar_and_clear_lethals_erase_ghost_wall_beyond_camera_cutoff(trav_cfg):
    """Regression for Dec 10 hill Issue #1, Option B:
    A stale confirmed-lethal (100) ghost wall sits at y = -2.4..-2.9 m (beyond the 2.0 m depth-camera
    cutoff) across a flat open corridor while the robot stands at (0, 0).
    1) Live 16-ch lidar rings at r = 1.71 m and r = 2.86 m clear BOTH `/ground` points on the outer
       ring (`cost == 0` at r = 2.86 m) AND bridge the inter-ring gap in `RollingCostGrid` (`< 65`).
    2) `RollingCostGrid.clear_lethals(keep_below=65)` wipes out-of-sight stale `>= 65`/`100` locks
       while preserving previously explored `< 65` drivable trail memory back toward home."""
    p, _ = _params_from_yaml(trav_cfg)
    g = RollingCostGrid(length=80.0, resolution=0.20, max_cost=90, lethal_confirm_hits=4)
    g.move_to(0.0, 0.0)

    # Seed explored gentle trail at x = 20..25 m (cost = 18) + stale out-of-sight lock at x = 12 m (100)
    # + ghost red wall across south opening x in [-1.5, 1.5], y in [-2.9, -2.2] (100, hits = 4)
    xs_g = g.origin[0] + (np.arange(g.n) + 0.5) * g.res
    ys_g = g.origin[1] + (np.arange(g.n) + 0.5) * g.res
    Xg, Yg = np.meshgrid(xs_g, ys_g)
    trail_m = (Xg >= 20.0) & (Xg <= 25.0) & (np.abs(Yg) <= 1.0)
    stale_far_m = (Xg >= 11.5) & (Xg <= 12.5) & (np.abs(Yg) <= 1.0)
    ghost_corridor_m = (np.abs(Xg) <= 1.2) & (Yg >= -2.85) & (Yg <= -2.25)
    g.data[trail_m] = 18
    g.data[stale_far_m] = 100
    g.lethal_hits[stale_far_m] = 5
    g.data[ghost_corridor_m] = 100
    g.lethal_hits[ghost_corridor_m] = 5

    # 1) Stationary robot at (0, 0): depth camera <= 1.95 m + 16-ch lidar out to 4.3 m on flat corridor
    m = RollingElevationMap(length=8.0, resolution=p.resolution, alpha=1.0)
    m.move_to(0.0, 0.0)
    X, Y = m.cell_centers()
    cam = np.hypot(X, Y) <= 1.95
    m.insert(np.stack([X[cam], Y[cam], np.zeros(int(cam.sum()))], axis=1), 1.0)
    lidar_pts = _raycast_16ch_lidar_heightfield(0.0, 0.0, 0.16, lambda x, y: np.zeros_like(x), max_r=4.3)
    m.insert(lidar_pts, 1.0)

    L = compute_traversability(m.h, p, sensor_xy=(0.0, 0.0), X=X, Y=Y)
    # Outer 2.86 m lidar ring in south corridor has known free `cost == 0` -> publishes `/ground` raytrace points!
    outer_south = (np.abs(X) <= 0.8) & (Y <= -2.6) & (Y >= -3.1) & (L['cost'] >= 0)
    assert outer_south.sum() >= 20, 'outer 2.86 m lidar ring produced no known ground-clearing cells!'
    assert (L['cost'][outer_south] == 0).all()

    # Two updates of RollingCostGrid clear the inter-ring ghost wall (y = -2.25..-2.85) below lethal_cost (65)
    g.update_from_local(X, Y, L['terrain_cost'], lethal_mask=(L['cost'] >= 100))
    g.update_from_local(X, Y, L['terrain_cost'], lethal_mask=(L['cost'] >= 100))
    assert (g.data[ghost_corridor_m] < 65).all(), (
        f'inter-ring ghost wall beyond 2 m failed to clear in RollingCostGrid: max={g.data[ghost_corridor_m].max()}')
    assert (g.lethal_hits[ghost_corridor_m] == 0).all()

    # 2) Global reset service behavior (`clear_lethals(keep_below=65)`): clears out-of-sight 100s, keeps trail=18!
    assert (g.data[stale_far_m] == 100).all()
    g.clear_lethals(keep_below=65)
    assert (g.data[stale_far_m] == -1).all() and (g.lethal_hits[stale_far_m] == 0).all()
    assert (g.data[trail_m] == 18).all(), 'clear_lethals must preserve explored drivable trail memory (< 65)'
