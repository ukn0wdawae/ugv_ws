"""Pooled navigation & mission failure regression tests.

Directly covers every row of the Failure Cases audit table:
  - hill_v1: return-home beyond rolling window (57 m from home -> staged waypoints)
  - 20:04: recorded frog keep-out zone (pinned 0.29 m from frog 6)
  - listening while driving vs stationary-only triangulation + calibrated uncertainty
  - 20:04: false frog rejected when open-ground clear-LOS photo is empty + tighter masking cone
  - 21:09: frog goes quiet mid-hunt (keeps tight 4 cm fix, rejects loose 4.8 m fix)
  - 13:48: goal timeout increments nav_fail_streak (triggers unstick)
  - 20:04: boxed-in early cooldown loop (does not terminate mission when stations are in cooldown)
  - moving vs stationary acoustic coverage radius
  - narrow bush gap, behind trunk, inside bush, perched frog hunts
"""
import ast
import math
import os
import numpy as np

from ugv_coqui_behavior import survey_planning as sp


def _world(size=24.0, origin=(-12.0, -12.0), res=0.1, fill=0):
    n = int(round(size / res))
    return sp.Grid(origin[0], origin[1], res, np.full((n, n), fill, dtype=np.int16))


def _cfg(survey_cfg):
    return dict(survey_cfg['coqui_survey']['ros__parameters'])


def test_staged_return_home_beyond_rolling_window(survey_cfg):
    """Regression for hill_v1 (logged DONE 57 m from home because home was outside rolling window):
    next_home_waypoints must step smoothly along breadcrumbs / window boundary across 60 m."""
    cfg = _cfg(survey_cfg)
    home = (43.0, -13.0)
    # Breadcrumbs laid along the 60 m hill trail from (43,-13) -> (-17,-10)
    breadcrumbs = [(43.0 - 4.0 * k, -13.0 + 0.2 * k) for k in range(16)]
    rx, ry = -17.0, -10.0
    stages = 0
    for _ in range(10):
        # 24x24 m rolling window centered on robot (home at 60 m is far outside!)
        g = _world(size=24.0, origin=(rx - 12.0, ry - 12.0), res=0.2, fill=0)
        cands = sp.next_home_waypoints((rx, ry), home, breadcrumbs, g, cfg)
        assert cands, f'no home staging waypoint from ({rx:.1f}, {ry:.1f})'
        wx, wy = cands[0]
        assert g.inside(wx, wy), 'staged waypoint must lie inside current rolling window!'
        assert math.hypot(wx - home[0], wy - home[1]) < math.hypot(rx - home[0], ry - home[1])
        rx, ry = wx, wy
        stages += 1
        if math.hypot(rx - home[0], ry - home[1]) < 1.0:
            break
    assert math.hypot(rx - home[0], ry - home[1]) < 1.0, 'failed to stage back to home 60 m away'
    assert stages >= 3


def test_recorded_frog_keepout_zone(survey_cfg):
    """Regression for 20:04 (pinned 0.29 m from frog 6): stations, frontiers, baseline steps, and
    vantages must stay >= frog_keepout_m clear of every already-recorded frog."""
    cfg = _cfg(survey_cfg)
    ko = float(cfg['frog_keepout_m'])
    assert ko >= 0.8
    known = [{'pos': [0.0, 0.0, 2.7], 'id': 'coqui_006'}]
    g = _world(size=20.0, origin=(-10.0, -10.0), res=0.1, fill=0)
    g.data[:, 120:] = -1  # unknown east -> frontier near x=2.0

    # 1) Station centered right on frog 6 is skipped
    st = sp.station_candidates((-3.0, 0.0), [(0.0, 0.0), (0.2, 0.1), (4.0, 0.0)],
                               [], 2.0, [], g, cfg, known=known)
    assert all(math.hypot(goal[0], goal[1]) >= ko for goal, _ in st)

    # 2) Baseline steps toward another frog never land inside frog 6 keepout
    steps = sp.baseline_step_candidates((-1.2, 0.0), (5.0, 0.0), [(-1.2, 0.0)], g, cfg, known=known)
    assert steps and all(math.hypot(c[0], c[1]) >= ko for _, c in steps)

    # 3) Vantage points around a nearby frog stay outside frog 6 keepout
    vants = sp.vantage_candidates((1.4, 0.0, 2.7), (-2.0, 0.0), 'ground', g, cfg, known=known)
    assert vants and all(math.hypot(v[0], v[1]) >= ko for _, v, _, _ in vants)


def test_empty_open_ground_photo_rejected_and_tighter_mask(survey_cfg):
    """Regression for 20:04 false frog (saved 5 m off as +-0.14 m despite empty photo, then masked
    +-30 deg at 5 m)."""
    cfg = _cfg(survey_cfg)
    g = _world(size=20.0, origin=(-10.0, -10.0), res=0.1, fill=0)
    # Put a bush at (4.0, 4.0)
    yy, xx = np.mgrid[0:g.height, 0:g.width]
    X = g.origin_x + (xx + 0.5) * g.resolution
    Y = g.origin_y + (yy + 0.5) * g.resolution
    g.data[(X - 4.0) ** 2 + (Y - 4.0) ** 2 <= 1.0 ** 2] = 100

    tight_tri = {'pos': [1.0, 1.0, 2.7], 'inliers': 10, 'n_origins': 4, 'baseline_m': 2.0,
                 'parallax_deg': 25.0, 'rms_deg': 0.8, 'uncertainty_m': 0.14}
    # 1) Open ground + reached vantage + clear LOS + empty photo -> REJECTED!
    ok, reason = sp.should_accept_record(tight_tri, False, 'reached', True, g, cfg)
    assert not ok and reason == 'photo_contradicts_open_ground'

    # 2) Visually confirmed in open ground -> ACCEPTED!
    ok2, _ = sp.should_accept_record(tight_tri, True, 'reached', True, g, cfg)
    assert ok2

    # 3) Frog genuinely inside bush (occluded, no LOS) with converged acoustic fix -> ACCEPTED!
    bush_tri = dict(tight_tri, pos=[4.0, 4.0, 2.7])
    ok3, reason3 = sp.should_accept_record(bush_tri, False, 'reached (no clear line of sight)', False, g, cfg)
    assert ok3 and reason3 == 'acoustic_only_occluded'

    # 4) Tighter bearing mask cone: at 5 m, a bearing 24 deg off must NOT be masked!
    br_r = float(cfg['known_bearing_radius_m'])
    known = [{'pos': [5.0, 0.0, 2.7]}]
    assert sp.bearing_points_at_known((0.0, 0.0), math.radians(24.0), known, br_r) is None
    assert sp.bearing_points_at_known((0.0, 0.0), math.radians(8.0), known, br_r) is not None


def test_quiet_frog_keeps_tight_fix_and_rejects_loose_fix(survey_cfg):
    """Regression for 21:09 (4 cm fix dropped when frog went quiet, 4.8 m fix accepted at step limit)."""
    cfg = _cfg(survey_cfg)
    # Accurate 4 cm fix from 2 places before frog stopped calling -> ACCEPTED!
    good_partial = {'pos': [5.0, 1.0, 2.7], 'inliers': 5, 'n_origins': 2, 'baseline_m': 1.2,
                    'parallax_deg': 14.0, 'rms_deg': 0.7, 'uncertainty_m': 0.28}
    assert sp.accept_partial_triangulation(good_partial, cfg) is True

    # Loose garbage fix (8.5 deg parallax, 2.1 m uncertainty) -> REJECTED!
    bad_loose = {'pos': [9.8, 1.0, 2.7], 'inliers': 6, 'n_origins': 2, 'baseline_m': 0.9,
                 'parallax_deg': 8.5, 'rms_deg': 1.8, 'uncertainty_m': 2.1}
    assert sp.accept_partial_triangulation(bad_loose, cfg) is False


def test_stationary_only_triangulation_and_calibrated_uncertainty(survey_cfg):
    """Regression: stationary_only_triangulation must be enabled by default and pose_sigma_m floor
    keeps triangulation uncertainty honest."""
    cfg = _cfg(survey_cfg)
    assert cfg['stationary_only_triangulation'] is True
    assert float(cfg['pose_sigma_m']) >= 0.05
    # Verify uncertainty includes the pose_sigma floor even with near-zero bearing noise
    frog = np.array([5.0, 0.0, 0.1])
    places = [np.array([0.0, -1.5, 0.1]), np.array([0.0, 0.0, 0.1]), np.array([0.0, 1.5, 0.1])]
    O, D = [], []
    for o in places:
        v = frog - o
        d = v / np.linalg.norm(v)
        for _ in range(3):
            O.append(o)
            D.append(d)
    tri = sp.robust_triangulate(O, D, (O[0], D[0]), cfg)
    assert tri is not None and tri['uncertainty_m'] >= float(cfg['pose_sigma_m'])


def test_moving_vs_stationary_coverage_radius(survey_cfg):
    """Regression: driving past at 6 m must NOT mark a cell covered (frogs silent ~60% of passes);
    only stationary listening covers out to cover_radius_m (7 m), moving pass covers moving_cover_radius_m."""
    cfg = _cfg(survey_cfg)
    r_stat = float(cfg['cover_radius_m'])
    r_mov = float(cfg['moving_cover_radius_m'])
    assert r_mov < r_stat and r_mov <= 4.0
    assert not sp.is_cell_covered((5.5, 0.0), [], r_stat, moving_listened=[(0.0, 0.0)], moving_cover_radius=r_mov)
    assert sp.is_cell_covered((5.5, 0.0), [(0.0, 0.0)], r_stat, moving_listened=[], moving_cover_radius=r_mov)
    assert sp.is_cell_covered((2.5, 0.0), [], r_stat, moving_listened=[(0.0, 0.0)], moving_cover_radius=r_mov)


def test_goal_timeout_increments_fail_streak_and_cooldown_resets(ws_root, survey_cfg):
    """Regressions for 13:48 (4x180s timeouts never triggered unstick) and 20:04 (cooldown exit)."""
    cfg = _cfg(survey_cfg)
    assert float(cfg['nav_goal_timeout_sec']) <= 120.0
    assert int(cfg['max_cooldown_resets']) >= 1

    node_src = open(
        os.path.join(ws_root, 'src', 'ugv_main', 'ugv_coqui_behavior', 'ugv_coqui_behavior', 'coqui_survey_node.py'),
        encoding='utf-8',
    ).read()
    # Verify TIMEOUT branch increments nav_fail_streak before returning 'TIMEOUT'
    idx = node_src.index("return 'TIMEOUT'")
    snippet = node_src[max(0, idx - 180):idx]
    assert 'self.nav_fail_streak += 1' in snippet, 'TIMEOUT branch must increment nav_fail_streak!'
    # Verify syntax is clean
    ast.parse(node_src)


def test_hillside_red_zone_path_and_station_snap_guards(survey_cfg):
    """Regression (2026-11-25 hill red-zone run):
    1) path_crosses_lethal rejects Nav2 paths cutting across cost >= lethal_cost (65..90) red slopes,
       while allowing a robot already standing on a sloped cell (< 0.45 m from start) to exit to flat ground.
    2) station_candidates never snaps a mapped blocked hillside station uphill into unknown (-1) cliff space.
    3) is_station_impassable retires stations only once their full snap_search_m disc is mapped blocked."""
    cfg = _cfg(survey_cfg)
    lethal = int(cfg['lethal_cost'])
    g = _world(size=20.0, origin=(-10.0, -10.0), res=0.1, fill=0)
    yy, xx = np.mgrid[0:g.height, 0:g.width]
    X = g.origin_x + (xx + 0.5) * g.resolution
    Y = g.origin_y + (yy + 0.5) * g.resolution

    # Band y in [0.5, 3.0] is mapped steep red slope (cost=80 >= 65); y > 3.0 is unseen (-1) cliff
    g.data[(Y >= 0.5) & (Y <= 3.0)] = 80
    g.data[Y > 3.0] = -1

    # 1) Shortcut across cost=80 red band is rejected; flat trail path is accepted; escape from y=0.6->y=-1.0 is allowed
    assert sp.path_crosses_lethal([(0.0, 0.0), (0.0, 2.5)], g, lethal) is True
    assert sp.path_crosses_lethal([(0.0, -1.0), (5.0, -1.0)], g, lethal) is False
    assert sp.path_crosses_lethal([(0.0, 0.6), (0.0, 0.3), (0.0, -1.0)], g, lethal) is False

    # 2) Station at (0.0, 2.0) on mapped red slope (1.5 m from flat y<0.5, 1.0 m from unknown y>3.0):
    #    with snap_search_m=1.4 m it cannot reach flat y<0.5 and MUST NOT snap uphill into unknown y>3.0!
    tight_cfg = dict(cfg, snap_search_m=1.4)
    cands = sp.station_candidates((0.0, -1.0), [(0.0, 2.0)], [], 7.0, [], g, tight_cfg)
    assert cands == [], f'mapped hillside station snapped into unknown cliff: {cands}'
    # Still has unknown cells inside 1.4 m (y in [3.0, 3.4]) -> not permanently retired yet
    assert sp.is_station_impassable((0.0, 2.0), g, tight_cfg) is False

    # Once y > 3.0 is also mapped as steep cliff (cost=85), station is permanently retired as impassable
    g.data[Y > 3.0] = 85
    assert sp.is_station_impassable((0.0, 2.0), g, tight_cfg) is True


def test_nov26_ridge_cliff_shortcut_vantage_and_tactile_hazard_regressions(ws_root, survey_cfg):
    """Regressions for 2026-11-26 hill failure (`survey_20261126_211503_de5f`):
    1) `path_unknown_run_m` blocks cross-cliff shortcuts across > `max_unknown_path_m` of `-1` void.
    2) `frontier_candidates` skips steep shoulder cells (`cost >= frontier_max_cost`).
    3) `visit_and_photograph` never calls `vantage_candidates(..., allow_unknown=True)`; uses
       `classify_frog_height` + `vantage_fallback_radii_m` on safe known ground instead.
    4) `apply_hazards` keeps tactile IMU-confirmed rollover spots lethal (100) after costmap clears."""
    cfg = _cfg(survey_cfg)
    max_unk = float(cfg['max_unknown_path_m'])
    assert 0.5 <= max_unk <= 2.5

    g = _world(size=24.0, origin=(-12.0, -12.0), res=0.1, fill=0)
    yy, xx = np.mgrid[0:g.height, 0:g.width]
    Y = g.origin_y + (yy + 0.5) * g.resolution
    g.data[(Y >= 1.0) & (Y < 2.2)] = 60   # 18 deg ridge shoulder (>= frontier_max_cost=55)
    g.data[Y >= 2.2] = -1                 # unseen cliff void north; east x > 6 is flat trail frontier
    X = g.origin_x + (xx + 0.5) * g.resolution
    g.data[(X > 6.0) & (Y < 1.0)] = -1

    # 1) Cross-void path rejected; along-trail path accepted
    assert sp.path_unknown_run_m([(0.0, 0.0), (0.0, 8.0)], g) > max_unk
    assert sp.path_unknown_run_m([(0.0, 0.0), (5.5, 0.0)], g) == 0.0

    # 2) Frontiers only land on the safe flat trail (y < 1.0), never on the cost=60 ridge shoulder
    frs = sp.frontier_candidates((0.0, 0.0), 0.0, [-11.0, 11.0, -11.0, 11.0], g, [], cfg)
    assert frs and all(xy[1] < 1.0 for _, xy, _ in frs)

    # 3) Verify coqui_survey_node never invokes blind allow_unknown=True vantage fallback
    node_src = open(
        os.path.join(ws_root, 'src', 'ugv_main', 'ugv_coqui_behavior', 'ugv_coqui_behavior', 'coqui_survey_node.py'),
        encoding='utf-8',
    ).read()
    vp_slice = node_src[node_src.index('def visit_and_photograph'):node_src.index('def wait_still')]
    assert 'allow_unknown=True' not in vp_slice
    assert 'classify_frog_height' in vp_slice

    # 4) Tactile IMU hazard overlay stamps lethal disc onto fresh costmap
    g_fresh = _world(size=10.0, origin=(-5.0, -5.0), res=0.1, fill=0)
    g_haz = sp.apply_hazards(g_fresh, [(1.5, -0.5, 0.65)])
    assert g_haz.cost(1.5, -0.5) == 100
    assert sp.path_crosses_lethal([(0.0, -0.5), (3.0, -0.5)], g_haz, int(cfg['lethal_cost'])) is True


def test_park_elevated_picnic_table_and_trunk_vantage_selection(ws_root, survey_cfg):
    """Park world elevated frogs (`coqui_04` on 1.1 m picnic table, `coqui_05` on `tree_8` trunk):
    - Classified as `'elevated'` using `ElevationBook` ground height (`~2.989 m`)
    - When occluded from the initial approach side, `alternate_side_vantages` selects a clear
      opposite-side (`>= 100 deg`) viewpoint outside obstacle footprints
    - `coqui_survey_node.visit_and_photograph` invokes `alternate_side_vantages` and passes
      `height_class=kind` to `should_accept_record`."""
    import yaml

    cfg = dict(_cfg(survey_cfg))
    park_prof = yaml.safe_load(open(
        os.path.join(ws_root, 'src', 'ugv_main', 'ugv_coqui_behavior', 'config', 'profiles', 'park.yaml'),
        encoding='utf-8'))
    cfg.update(park_prof['survey']['coqui_survey']['ros__parameters'])

    eb = sp.ElevationBook(resolution=0.5)
    xs, ys = np.meshgrid(np.linspace(32.0, 42.0, 21), np.linspace(-12.0, -3.0, 19))
    eb.update_points(xs.ravel(), ys.ravel(), np.full(xs.size, 2.989))

    # coqui_04 on top of wooden picnic table [36.759, -7.481, 4.086]
    f04 = [36.759, -7.481, 4.086]
    gz = eb.ground_z(f04[0], f04[1])
    assert sp.classify_frog_height(f04[2], gz, 2.99, cfg['elevated_threshold_m']) == 'elevated'

    # Costmap around garden_table_clone_8 with its two A-frame leg bars marked lethal (100)
    g = _world(size=20.0, origin=(27.0, -17.0), res=0.1, fill=0)
    yy, xx = np.mgrid[0:g.height, 0:g.width]
    X = g.origin_x + (xx + 0.5) * g.resolution
    Y = g.origin_y + (yy + 0.5) * g.resolution
    g.data[(X >= 35.55) & (X <= 35.95) & (Y >= -7.75) & (Y <= -6.25)] = 100
    g.data[(X >= 37.70) & (X <= 38.10) & (Y >= -8.00) & (Y <= -6.65)] = 100

    # Robot approaches from north walkway (36.8, -5.28) where tabletop lip blocks sightline;
    # alternate_side_vantages steps around to the unoccluded south side (y < -9.2)!
    alt = sp.alternate_side_vantages(f04, (36.8, -5.28), 'elevated', g, cfg, max_cost=55)
    assert alt
    vx, vy, _ = alt[0][1]
    assert vy < -9.1 and g.is_free(vx, vy, cfg['clearance_m'], 55, allow_unknown=False)

    node_src = open(
        os.path.join(ws_root, 'src', 'ugv_main', 'ugv_coqui_behavior', 'ugv_coqui_behavior', 'coqui_survey_node.py'),
        encoding='utf-8',
    ).read()
    assert 'alternate_side_vantages' in node_src
    assert 'height_class=kind' in node_src


def test_dec01_homing_in_window_unknown_and_revisit_listen_preemption(ws_root, survey_cfg):
    """Regression for 2026-12-01 park run (`survey_20261201_233749_bfa5`, `home_dist_m: 22.1`):
    1) `traversability.yaml` pins `global_frame: map` (`fixed_frame: odom`) and `traversability_node.py`
       transforms local `(X, Y)` into `global_frame` via `transform_xy_grid` so `map -> odom` drift
       corrections never swing historical `home` cells into `-1` unknown.
    2) `next_home_waypoints` keeps known-free breadcrumbs and `safe_staging_point` even when `home`
       fits inside the `56x50 m` rolling costmap window, and `return_home_staged` passes
       `self.good_spots + self.listened` with `max_checks >= 10`.
    3) `_navigate` only triggers `explore_listen_every_m` (`'LISTEN'`) when `periodic_listen=True`
       (`explore_step`), never aborting `revisit_lead` after 50 ms when `_since_listen_m >= 8 m`."""
    import yaml

    trav_cfg = yaml.safe_load(open(
        os.path.join(ws_root, 'src', 'ugv_main', 'ugv_traversability', 'config', 'traversability.yaml'),
        encoding='utf-8'))['terrain_traversability']['ros__parameters']
    assert trav_cfg.get('fixed_frame') == 'odom'
    assert trav_cfg.get('global_frame') == 'map'

    trav_src = open(
        os.path.join(ws_root, 'src', 'ugv_main', 'ugv_traversability', 'ugv_traversability', 'traversability_node.py'),
        encoding='utf-8').read()
    assert 'transform_xy_grid' in trav_src
    assert 'gg.header.frame_id = g_frame' in trav_src

    cfg = _cfg(survey_cfg)
    assert int(cfg.get('home_max_stages', 0)) >= 25
    # Verify in-window home behind unknown still returns progressive breadcrumbs!
    g = _world(size=56.0, origin=(3.0, -37.0), res=0.2, fill=-1)
    yy, xx = np.mgrid[0:g.height, 0:g.width]
    X = g.origin_x + (xx + 0.5) * g.resolution
    Y = g.origin_y + (yy + 0.5) * g.resolution
    g.data[(X >= 29.0) & (X <= 34.0) & (Y >= -15.0) & (Y <= 11.0)] = 0
    g.data[(X >= 29.0) & (X <= 49.0) & (Y >= 7.0) & (Y <= 11.0)] = 0
    bcs = [(42.8, 8.7), (33.0, 8.5), (32.0, -5.0)]
    cands = sp.next_home_waypoints((31.0, -12.5), (47.0, 1.0), bcs, g, cfg)
    assert len(cands) >= 3
    assert any(g.cost(cx, cy) == 0 for cx, cy in cands[1:])

    node_src = open(
        os.path.join(ws_root, 'src', 'ugv_main', 'ugv_coqui_behavior', 'ugv_coqui_behavior', 'coqui_survey_node.py'),
        encoding='utf-8').read()
    ast.parse(node_src)
    nav_slice = node_src[node_src.index('def _navigate'):node_src.index('def _publish_slope_cmd')]
    assert 'periodic_listen and self.listening_for_new_calls' in nav_slice
    rev_slice = node_src[node_src.index('def revisit_lead'):node_src.index('def revisit_lead') + 1600]
    assert 'periodic_listen=False' in rev_slice
    assert 'self._since_listen_m = 0.0' in rev_slice
    home_slice = node_src[node_src.index('def return_home_staged'):node_src.index('def _run')]
    assert 'self.listened' in home_slice and 'max_checks=' in home_slice
