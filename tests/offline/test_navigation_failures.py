"""Pooled navigation & mission failure regression tests.

Directly covers every row of the Failure Cases audit table:
  - hill_v1: return-home beyond rolling window (57 m from home -> staged waypoints)
  - 20:04: recorded frog keep-out zone (pinned 0.29 m from frog 6)
  - listening while driving vs stationary-only triangulation + calibrated uncertainty
  - 20:04: false frog rejected when open-ground clear-LOS photo is empty + tighter masking cone
  - 21:09: frog goes quiet mid-hunt (keeps tight 4 cm fix, rejects loose 4.8 m fix)
  - 13:48: goal timeout increments nav_fail_streak (triggers unstick)
  - 20:04: boxed-in early cooldown loop (does not terminate mission when the goals left are in cooldown)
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
    """Regression for 20:04 (pinned 0.29 m from frog 6): coverage goals, approach points, baseline steps, and
    vantages must stay >= frog_keepout_m clear of every already-recorded frog."""
    cfg = _cfg(survey_cfg)
    ko = float(cfg['frog_keepout_m'])
    assert ko >= 0.8
    known = [{'pos': [0.0, 0.0, 2.7], 'id': 'coqui_006'}]
    g = _world(size=20.0, origin=(-10.0, -10.0), res=0.1, fill=0)
    g.data[:, 120:] = -1  # unknown east -> frontier near x=2.0

    # 1) Unheard ground right around frog 6 gets no coverage goal inside its keepout
    cov = sp.CoverageMap([-9.0, 9.0, -9.0, 9.0], 0.5)
    cov.update(g, int(cfg['lethal_cost']))
    cov.mark_heard((-6.0, 0.0), 5.0)
    cg = sp.coverage_goals((-3.0, 0.0), 0.0, cov, g, 0.0, cfg, known=known, per_cluster=3)
    assert cg and all(math.hypot(xy[0], xy[1]) >= ko for _, xy, _ in cg)
    ap = sp.approach_points((1.4, 0.0), (-3.0, 0.0), g, cfg, known=known)
    assert ap and all(math.hypot(x, y) >= ko for x, y in ap)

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
    res = float(cfg['coverage_res_m'])
    g = _world(size=20.0, origin=(-10.0, -10.0), res=0.1, fill=0)

    def heard_at(x, y, standing, driving):
        cov = sp.CoverageMap([-9.0, 9.0, -9.0, 9.0], res)
        cov.update(g, int(cfg['lethal_cost']))
        for xy in standing:
            cov.mark_heard(xy, r_stat)
        for xy in driving:
            cov.mark_heard(xy, r_mov)
        ix, iy = cov.cell(x, y)
        return bool(cov.heard[iy, ix])

    assert not heard_at(5.6, 0.1, [], [(0.0, 0.0)])
    assert heard_at(5.6, 0.1, [(0.0, 0.0)], [])
    assert heard_at(2.6, 0.1, [], [(0.0, 0.0)])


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
    assert 'self._count_nav_failure(' in snippet, 'TIMEOUT branch must count toward nav_fail_streak!'
    # ... which increments it unless the robot drove >= 1 m toward the goal (then it is not stuck, the goal was bad)
    fn = node_src[node_src.index('def _count_nav_failure'):]
    fn = fn[:fn.index('\n    def ')]
    assert 'self.nav_fail_streak += 1' in fn and '>= 1.0' in fn and 'self.nav_fail_streak = 0' in fn
    # Verify syntax is clean
    ast.parse(node_src)


def test_hillside_red_zone_path_and_coverage_goal_guards(survey_cfg):
    """Regression (2026-11-25 hill red-zone run), with binary traversability:
    1) the survey's plan check rejects Nav2 paths across an unconfirmed steep slope (global grid 90 >= path_max_cost),
       allows a robot already standing on a sloped cell (< 0.45 m from start) to exit to flat ground, and does not
       reject a path through inflation Nav2 itself allows (> inscribed radius, cost < path_max_cost).
    2) coverage goals never land on the red slope or snap uphill into unknown (-1) cliff space."""
    cfg = _cfg(survey_cfg)
    lethal = int(cfg['lethal_cost'])
    max_cost = int(cfg['path_max_cost'])
    assert lethal < max_cost < 90
    g = _world(size=20.0, origin=(-10.0, -10.0), res=0.1, fill=0)
    yy, xx = np.mgrid[0:g.height, 0:g.width]
    X = g.origin_x + (xx + 0.5) * g.resolution
    Y = g.origin_y + (yy + 0.5) * g.resolution

    # Band y in [0.5, 3.0] is a steep slope seen in single scans (global grid 90); y > 3.0 is unseen (-1) cliff
    g.data[(Y >= 0.5) & (Y <= 3.0)] = 90
    g.data[Y > 3.0] = -1
    g.data[(Y >= -3.0) & (Y <= -2.8)] = 75        # inflation band of a narrow gap Nav2 may pass

    # 1) Shortcut across the slope is rejected; flat trail and inflation band accepted; escape allowed
    assert sp.path_crosses_lethal([(0.0, 0.0), (0.0, 2.5)], g, max_cost) is True
    assert sp.path_crosses_lethal([(0.0, -1.0), (5.0, -1.0)], g, max_cost) is False
    assert sp.path_crosses_lethal([(0.0, -1.0), (0.0, -4.0)], g, max_cost) is False
    assert sp.path_crosses_lethal([(0.0, 0.6), (0.0, 0.3), (0.0, -1.0)], g, max_cost) is False

    # 2) The slope is not drivable ground: no coverage goal on it or past it in the unknown
    cov = sp.CoverageMap([-9.0, 9.0, -9.0, 9.0], float(cfg['coverage_res_m']))
    cov.update(g, lethal)
    cov.mark_heard((0.0, -6.0), 4.0)
    goals = sp.coverage_goals((0.0, -1.0), 0.0, cov, g, 0.0, cfg, per_cluster=4)
    assert goals
    for _, (x, y), _ in goals:
        assert y < 0.5 - float(cfg['clearance_m']) + 1e-6, (x, y)
        assert g.is_free(x, y, cfg['clearance_m'], lethal, allow_unknown=False)


def test_nov26_ridge_cliff_shortcut_vantage_and_tactile_hazard_regressions(ws_root, survey_cfg):
    """Regressions for 2026-11-26 hill failure (`survey_20261126_211503_de5f`):
    1) `path_unknown_run_m` blocks cross-cliff shortcuts across > `max_unknown_path_m` of `-1` void.
    2) `frontier_candidates` skips steep shoulder cells (`cost >= frontier_max_cost`).
    3) `visit_and_photograph` never calls `vantage_candidates(..., allow_unknown=True)`; uses
       `classify_frog_height`, viewpoints within `photo_max_range_m` on safe known ground, and approach moves
       over seen-free ground (or defers the photo) instead.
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


def test_survey_yaml_keys_are_node_parameters_and_photos_stay_close(ws_root):
    """Every key in survey_base.yaml and the profiles is a parameter the node declares (a stale key, like the old
    station grid's, is otherwise silently ignored), and no viewpoint setting lets a photo be taken from farther
    than photo_max_range_m (photos were taken 8-18 m from frogs behind obstacles)."""
    import yaml
    pkg = os.path.join(ws_root, 'src', 'ugv_main', 'ugv_coqui_behavior')
    keys = set()
    for f, name in (('coqui_survey_node.py', 'PARAMS'), ('slope_recovery.py', 'SLOPE_DEFAULTS')):
        tree = ast.parse(open(os.path.join(pkg, 'ugv_coqui_behavior', f), encoding='utf-8').read())
        for n in tree.body:
            if isinstance(n, ast.Assign) and getattr(n.targets[0], 'id', None) == name:
                keys |= {k.value for k in n.value.keys if k is not None}
    assert 'photo_max_range_m' in keys and 'station_spacing_m' not in keys
    base = yaml.safe_load(open(os.path.join(pkg, 'config', 'survey_base.yaml'), encoding='utf-8'))
    rp = base['coqui_survey']['ros__parameters']
    sources = {'survey_base.yaml': rp}
    prof_dir = os.path.join(pkg, 'config', 'profiles')
    for f in sorted(os.listdir(prof_dir)):
        prof = yaml.safe_load(open(os.path.join(prof_dir, f), encoding='utf-8')) or {}
        sources[f] = ((prof.get('survey') or {}).get('coqui_survey') or {}).get('ros__parameters') or {}
    for src, params in sources.items():
        unknown = sorted(set(params) - keys - {'use_sim_time'})
        assert not unknown, f'{src}: not node parameters: {unknown}'
        merged = dict(rp, **params)
        far = max(merged['standoff_ground_m'], merged['standoff_elevated_m']) + max(merged['vantage_extra_radii_m'])
        assert far <= merged['photo_max_range_m'] + 1e-6, src
        assert merged['photo_max_range_m'] <= 4.5, src


def test_geofence_and_survey_areas_stay_on_the_terrain(ws_root):
    """Regression (2026-12-02 forest run): the forest survey_area reached x = 50.0 while the terrain mesh ends at
    x = 49.31; beyond it there is no ground, which the lidar cannot tell from unseen ground, and the robot drove off
    the edge. Every profile's area must lie on its world's terrain mesh with a margin, and the survey refuses plans /
    stops drives that leave the area by more than geofence_margin_m."""
    import re
    import yaml
    # 1) geofence helpers
    area = [18.0, 48.5, -15.0, 15.0]
    assert sp.outside_area_m((30.0, 0.0), area) == 0.0
    assert math.isclose(sp.outside_area_m((49.0, 0.0), area), 0.5)
    assert math.isclose(sp.outside_area_m((51.5, 19.0), area), 5.0)
    assert not sp.path_leaves_area([(47.0, 0.0), (48.7, 2.0), (47.0, 4.0)], area, 0.3)
    assert sp.path_leaves_area([(47.0, 0.0), (49.0, 2.0), (47.0, 4.0)], area, 0.3)
    # a robot that starts outside may drive back in, but not farther out
    assert not sp.path_leaves_area([(49.5, 0.0), (48.0, 0.0)], area, 0.3, start_out=1.0)
    assert sp.path_leaves_area([(49.5, 0.0), (50.0, 0.0)], area, 0.3, start_out=1.0)
    node_src = open(os.path.join(ws_root, 'src', 'ugv_main', 'ugv_coqui_behavior', 'ugv_coqui_behavior',
                                 'coqui_survey_node.py'), encoding='utf-8').read()
    assert node_src.count('path_leaves_area(') == 1 and 'outside_area_m(p, area) > fence_limit' in node_src

    # 2) every profile's area lies >= 0.8 m inside its world's terrain mesh
    pkg = os.path.join(ws_root, 'src', 'ugv_main')
    prof_dir = os.path.join(pkg, 'ugv_coqui_behavior', 'config', 'profiles')
    checked = 0
    for f in sorted(os.listdir(prof_dir)):
        name = f.split('.')[0]
        world = os.path.join(pkg, 'ugv_gazebo', 'worlds', f'{name}_coqui_survey.world')
        if not os.path.exists(world):
            continue
        w = open(world, encoding='utf-8').read()
        m = re.search(r"<collision name='[^']*'>.*?<uri>model://([^<]+\.dae)</uri>\s*<scale>([^<]+)</scale>", w, re.S)
        if not m or 'terr' not in m.group(1):
            continue
        dae_path = os.path.join(pkg, 'ugv_gazebo', 'models', m.group(1))
        if not os.path.exists(dae_path):
            dae_path = os.path.join(ws_root, 'gazebo_models', m.group(1))
        dae = open(dae_path, encoding='utf-8').read()
        txt = re.search(r'<float_array[^>]*id="[^"]*positions-array"[^>]*>([^<]+)</float_array>', dae).group(1)
        v = np.array(txt.split(), float).reshape(-1, 3) * np.array([float(s) for s in m.group(2).split()])
        prof = yaml.safe_load(open(os.path.join(prof_dir, f), encoding='utf-8'))
        xmin, xmax, ymin, ymax = prof['survey']['coqui_survey']['ros__parameters']['survey_area']
        assert xmin >= v[:, 0].min() + 0.8 and xmax <= v[:, 0].max() - 0.8, (name, v[:, 0].min(), v[:, 0].max())
        assert ymin >= v[:, 1].min() + 0.8 and ymax <= v[:, 1].max() - 0.8, (name, v[:, 1].min(), v[:, 1].max())
        checked += 1
    assert checked >= 1


def test_geofence_cannot_ratchet_outward_and_drives_back_in(ws_root):
    """Regression (2026-12-02 forest run 4): homing along the east edge, the robot crossed the fence; every new Nav2
    goal then started outside, the runtime limit grew with the start (+0.1 m per goal) and the controller rolled on
    outward before turning: 48.85 -> 49.06 -> 49.25 -> 49.30 and it fell off the terrain edge (49.31).
    The limit must not grow with the start, and a robot beyond the fence drives back in without Nav2."""
    area = [18.0, 48.5, -15.0, 15.0]
    assert math.isclose(sp.inside_depth_m((48.0, 2.1), area), 0.5)
    assert math.isclose(sp.inside_depth_m((49.0, 0.0), area), -0.5)
    # facing outward (east) on the edge: reverse straight back in, no half turn on the lip
    vx, wz, done = sp.fence_return_cmd((49.0, 5.8, 0.0, 0.0), area)
    assert not done and vx < 0 and abs(wz) < 1e-6
    # facing inward (west): drive forward
    vx, wz, done = sp.fence_return_cmd((49.0, 5.8, 0.0, math.pi), area)
    assert not done and vx > 0 and abs(wz) < 1e-6
    # side-on (heading south along the edge): mostly turning, little translation, and never outward
    vx, wz, done = sp.fence_return_cmd((49.0, 5.8, 0.0, -math.pi / 2), area)
    assert not done and abs(vx) < 0.02 and abs(wz) > 0.3
    # simulate: from every heading the commands bring the robot inside without going farther out than it started
    for yaw0 in np.linspace(-math.pi, math.pi, 13):
        x, y, yaw, worst = 49.1, 5.7, float(yaw0), sp.outside_area_m((49.1, 5.7), area)
        start_out = worst
        for _ in range(400):
            vx, wz, done = sp.fence_return_cmd((x, y, 0.0, yaw), area)
            if done:
                break
            dt = 0.066
            yaw += wz * dt
            x += vx * math.cos(yaw) * dt
            y += vx * math.sin(yaw) * dt
            worst = max(worst, sp.outside_area_m((x, y), area))
        assert done, yaw0
        assert worst <= start_out + 0.03, (yaw0, worst)
        assert sp.inside_depth_m((x, y), area) >= 0.3
    # inside already: nothing to do
    assert sp.fence_return_cmd((40.0, 0.0, 0.0, 1.0), area)[2]

    node_src = open(os.path.join(ws_root, 'src', 'ugv_main', 'ugv_coqui_behavior', 'ugv_coqui_behavior',
                                 'coqui_survey_node.py'), encoding='utf-8').read()
    nav = node_src[node_src.index('    def _navigate('):]
    nav = nav[:nav.index('\n    def ')]
    # the old ratchet: max(fence, start_out + 0.05) + 0.05
    assert 'outside_area_m(p_start, area)) + 0.05) + 0.05' not in nav
    # a goal never starts beyond the fence, and a fence trip drives back in before the caller picks again
    assert nav.index('return_inside_fence(') < nav.index('send_goal_async')
    assert nav.count('return_inside_fence(') == 2


def test_return_home_forgets_stale_far_marks_before_giving_up(ws_root):
    """Regression (2026-12-02 forest run): far obstacle marks (vegetation seen at 4-5 m) walled off the way back and the
    robot stopped 11.6 m from home after clearing only the local costmap. Staged homing must clear the global costmap
    once (and log why plans were refused, with a costmap dump) before it gives up."""
    src = open(os.path.join(ws_root, 'src', 'ugv_main', 'ugv_coqui_behavior', 'ugv_coqui_behavior',
                            'coqui_survey_node.py'), encoding='utf-8').read()
    fn = src[src.index('def return_home_staged'):]
    fn = fn[:fn.index('\n    def ')]
    assert 'clear_costmaps(include_global=True)' in fn
    assert fn.index('clear_costmaps(include_global=True)') < fn.index("'home_failed'")
    assert "dump_costmap('home_stuck')" in fn and 'why=self.plan_rejects' in fn


def test_planned_paths_leave_the_controller_the_whole_fence_margin(ws_root):
    """Regression (2026-12-02 forest run 5): plans could run 0.3 m outside the area and drives were stopped at 0.35 m,
    so the controller's corner cutting took the robot over the fence (48.87) toward a frontier near the void edge.
    Plans must stay inside the area (plan_fence_margin_m 0) while drives stop only past geofence_margin_m."""
    import yaml
    base = yaml.safe_load(open(os.path.join(ws_root, 'src', 'ugv_main', 'ugv_coqui_behavior', 'config',
                                            'survey_base.yaml'), encoding='utf-8'))['coqui_survey']['ros__parameters']
    assert base['plan_fence_margin_m'] + 0.25 <= base['geofence_margin_m']
    src = open(os.path.join(ws_root, 'src', 'ugv_main', 'ugv_coqui_behavior', 'ugv_coqui_behavior',
                            'coqui_survey_node.py'), encoding='utf-8').read()
    fn = src[src.index('    def plan_length('):]
    fn = fn[:fn.index('\n    def ')]
    assert "self.cfg['plan_fence_margin_m']" in fn and 'geofence_margin_m' not in fn.split('path_leaves_area')[1][:120]
    # failed goals go through the backoff book, and a cooldown reset keeps dropped places out
    assert 'failed_ts' not in src and 'self.failures.reset()' in src and 'self.failures.retryable(now)' in src


def test_hill_profile_costmap_and_frontier_ring_splitting_configured(ws_root):
    """Hill switchback survey_area spans [-39, 48] x [-16.5, 16.5] (33 m in y between lower road y=-13 and
    upper ridge y=+13). Rolling global_costmap height must keep both roads inside the window (>= 60 m), and
    open-terrain frontier contour splitting must be configured in survey_base.yaml and PARAMS."""
    import yaml
    base = yaml.safe_load(open(os.path.join(ws_root, 'src', 'ugv_main', 'ugv_coqui_behavior', 'config',
                                            'survey_base.yaml'), encoding='utf-8'))['coqui_survey']['ros__parameters']
    hill = yaml.safe_load(open(os.path.join(ws_root, 'src', 'ugv_main', 'ugv_coqui_behavior', 'config', 'profiles',
                                            'hill.yaml'), encoding='utf-8'))
    gc = hill['nav2']['global_costmap']['global_costmap']['ros__parameters']
    assert gc['width'] >= 100 and gc['height'] >= 60
    assert 1.5 <= float(base['frontier_split_m']) <= 5.0
    trav = yaml.safe_load(open(os.path.join(ws_root, 'src', 'ugv_main', 'ugv_traversability', 'config',
                                            'traversability.yaml'), encoding='utf-8'))
    assert trav['terrain_traversability']['ros__parameters']['global_map_length'] >= 160.0


def test_standing_footprint_corners_cleared_and_unstick_escapes_before_nav2(ws_root):
    """Regression for 2026-12-07 forest run (`survey_20261207_024102_79b2`):
    The `[+-0.15, +-0.12]` footprint corners sit at `hypot(0.15, 0.12) = 0.192 m` and rasterize up to
    `0.192 + 0.035 = 0.227 m` on the 5 cm local costmap. Both `footprint_clear_radius` and `obstacle_min_range`
    must be >= 0.23 m so standing next to a tree never locks DWB reverse and Nav2 BackUp at `t = 0`, and
    `unstick()` must attempt `unstick_escape` before calling `self.navigate`."""
    import math
    import yaml

    corner_plus_cell = math.hypot(0.15, 0.12) + 0.5 * math.hypot(0.05, 0.05)   # ~0.2274 m
    trav = yaml.safe_load(open(os.path.join(ws_root, 'src', 'ugv_main', 'ugv_traversability', 'config',
                                            'traversability.yaml'), encoding='utf-8'))['terrain_traversability']['ros__parameters']
    assert float(trav['footprint_clear_radius']) > corner_plus_cell

    nav2 = yaml.safe_load(open(os.path.join(ws_root, 'src', 'ugv_main', 'ugv_coqui_behavior', 'config',
                                            'nav2_survey_base.yaml'), encoding='utf-8'))
    for layer_key in ('local_costmap', 'global_costmap'):
        obs_min = nav2[layer_key][layer_key]['ros__parameters']['obstacle_layer']['obstacles_cloud']['obstacle_min_range']
        assert float(obs_min) > corner_plus_cell
        # 2026-12-10 forest run: Nav2's default footprint_padding (0.01 m) moves the corner Nav2 checks to 0.241 m, outside
        # the cleared 0.24 m. One grass cell at 0.23 m froze drive, BackUp and Spin for 25 s.
        pad = float(nav2[layer_key][layer_key]['ros__parameters'].get('footprint_padding', 0.01))
        checked = math.hypot(0.15 + pad, 0.12 + pad) + 0.5 * math.hypot(0.05, 0.05)
        assert checked < float(trav['footprint_clear_radius']), f'{layer_key}: footprint_padding={pad}'

    src = open(os.path.join(ws_root, 'src', 'ugv_main', 'ugv_coqui_behavior', 'ugv_coqui_behavior',
                            'coqui_survey_node.py'), encoding='utf-8').read()
    fn = src[src.index('    def unstick(self):'):]
    fn = fn[:fn.index('\n    def ')]
    assert 'self.unstick_escape(' in fn and fn.index('self.unstick_escape(') < fn.index('self.navigate(')


def test_survey_parameters_are_declared_once():
    """Regression (2026-12-10 merge): PARAMS held path_max_cost twice (87, then 85). Python keeps the last one without
    a word, and 85 refuses every plan through 1-cell inflation at 0.15 m (86): 42 of 42 return-home plans that day."""
    import ugv_coqui_behavior
    pkg = os.path.dirname(ugv_coqui_behavior.__file__)
    for f, name in (('coqui_survey_node.py', 'PARAMS'), ('slope_recovery.py', 'SLOPE_DEFAULTS')):
        tree = ast.parse(open(os.path.join(pkg, f), encoding='utf-8').read())
        keys = [k.value for n in tree.body if isinstance(n, ast.Assign) and getattr(n.targets[0], 'id', None) == name
                for k in n.value.keys if k is not None]
        twice = sorted({k for k in keys if keys.count(k) > 1})
        assert keys and not twice, f'{f}: {name} declares {twice} more than once'


def test_dec10_hill_foothill_border_inflation_path_cost_and_global_clear_hooks(ws_root, survey_cfg):
    """Regression for 2026-12-10 hill run (`survey_20261210_191439_4410`):
    1) Every parameter in `survey_base.yaml` and `profiles/*.yaml` (`survey:`) is declared in
       `coqui_survey_node.PARAMS` or `slope_recovery.SLOPE_DEFAULTS`.
    2) `path_max_cost` (`87`) allows legal 1-cell (`0.15 m`) obstacle inflation (`86`) and drivable
       `< 23 deg` switchback climbs (`<= 82`) while rejecting single-scan unconfirmed `>= 23 deg`
       cliffs (`90` -> `88` in Nav2 `/global_costmap/costmap`) and confirmed lethals (`100`).
    3) Graded foothill costs keep `frontier_candidates` off `>= 18.5 deg` borders (`cost >= 55`) and
       make `path_terrain_cost` prefer flat road routes over foothill-border shortcuts.
    4) `clear_costmaps` calls `/terrain_traversability/clear_{local,global}` and `return_home_staged`
       escalates to `clear_costmaps(include_global=True)` before giving up."""
    import glob
    import yaml
    from ugv_coqui_behavior import slope_recovery as sr

    node_path = os.path.join(
        ws_root, 'src', 'ugv_main', 'ugv_coqui_behavior', 'ugv_coqui_behavior', 'coqui_survey_node.py')
    node_src = open(node_path, encoding='utf-8').read()
    tree = ast.parse(node_src)
    declared_keys = set(sr.SLOPE_DEFAULTS.keys())
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'PARAMS' for t in stmt.targets):
            for k_node in stmt.value.keys:
                if isinstance(k_node, ast.Constant) and isinstance(k_node.value, str):
                    declared_keys.add(k_node.value)

    base_params = _cfg(survey_cfg)
    for k in base_params:
        if k != 'use_sim_time':
            assert k in declared_keys, f'survey_base.yaml key {k!r} missing from coqui_survey_node.PARAMS'
    prof_glob = os.path.join(ws_root, 'src', 'ugv_main', 'ugv_coqui_behavior', 'config', 'profiles', '*.yaml')
    for prof_path in sorted(glob.glob(prof_glob)):
        prof_doc = yaml.safe_load(open(prof_path, encoding='utf-8')) or {}
        p_params = ((prof_doc.get('survey') or {}).get('coqui_survey') or {}).get('ros__parameters') or {}
        for k in p_params:
            if k != 'use_sim_time':
                assert k in declared_keys, f'{os.path.basename(prof_path)} key {k!r} missing from PARAMS'

    lethal = int(base_params['lethal_cost'])
    path_max = int(base_params['path_max_cost'])
    assert lethal == 65 and 86 < path_max <= 88, (
        f'path_max_cost={path_max} must exceed 0.15 m 1-cell inflation (86) and block >=23 deg slopes (88..100)')

    # 0.15 m resolution hill costmap: narrow opening with 1-cell inflation (cost=86) vs unconfirmed cliff (cost=88)
    g_hill = sp.Grid(-15.0, -15.0, 0.15, np.zeros((100, 100), dtype=np.int16))
    yy, xx = np.mgrid[0:g_hill.height, 0:g_hill.width]
    Xh = g_hill.origin_x + (xx + 0.5) * g_hill.resolution
    Yh = g_hill.origin_y + (yy + 0.5) * g_hill.resolution
    # Two bushes flanking x = -6.9, leaving a passable opening whose 1-cell 0.15 m inflation ring is cost = 86
    g_hill.data[(np.abs(Xh + 6.9) <= 0.30) & (np.abs(Yh + 11.0) <= 0.45)] = 86
    # Steep >= 23 deg ungraduated cliff band north at y > -7.3 (global_grid 90 -> Nav2 OccupancyGrid 88)
    g_hill.data[Yh >= -7.3] = 88

    corridor_path = [(-6.9, -9.0), (-6.9, -13.0)]
    cliff_path = [(-6.9, -9.0), (-6.9, -6.5)]
    assert sp.path_crosses_lethal(corridor_path, g_hill, path_max) is False
    assert sp.path_crosses_lethal(cliff_path, g_hill, path_max) is True

    # Graded foothill: y in [-14, -11] flat road (0); y in (-11, -9] mild foothill (30);
    # y in (-9, -7.3] 19 deg border (58 >= frontier_max_cost 55); x < -11 is unknown (-1)
    g_fh = sp.Grid(-20.0, -16.0, 0.15, np.zeros((100, 120), dtype=np.int16))
    yy2, xx2 = np.mgrid[0:g_fh.height, 0:g_fh.width]
    Xf = g_fh.origin_x + (xx2 + 0.5) * g_fh.resolution
    Yf = g_fh.origin_y + (yy2 + 0.5) * g_fh.resolution
    g_fh.data[(Yf > -11.0) & (Yf <= -9.0)] = 30
    g_fh.data[(Yf > -9.0) & (Yf <= -7.3)] = 58
    g_fh.data[Yf > -7.3] = 100
    g_fh.data[Xf < -11.0] = -1

    frs = sp.frontier_candidates((-6.0, -12.5), math.pi, [-19.0, 0.0, -15.5, -5.0], g_fh, [], base_params)
    assert frs, 'expected west road/mild-foothill frontiers'
    assert all(xy[1] <= -9.0 for _, xy, _ in frs), f'frontier landed on >=19 deg foothill border: {frs}'
    assert frs[0][1][1] < -10.5, f'best frontier should prefer flat road over foothill, got {frs[0]}'

    road_route = [(-6.0, -12.5), (-10.5, -12.5)]               # 4.5 m on flat road (cost 0)
    border_route = [(-6.0, -8.2), (-9.8, -8.2)]                # 3.8 m hugging 19 deg border (cost 58)
    assert sp.path_terrain_cost(road_route, g_fh, base_params['path_slope_weight']) < \
        sp.path_terrain_cost(border_route, g_fh, base_params['path_slope_weight'])

    # Service hooks in clear_costmaps and return_home_staged
    clr_slice = node_src[node_src.index('def clear_costmaps'):node_src.index('def reset_triangulation')]
    assert 'clear_trav_global' in clr_slice and 'clear_trav_local' in clr_slice
    home_slice = node_src[node_src.index('def return_home_staged'):node_src.index('def _run')]
    assert 'include_global=True' in home_slice
    plan_slice = node_src[node_src.index('def plan_length'):node_src.index('def best_reachable')]
    assert 'path_max_cost' in plan_slice


def test_checkpoint1_reliability_wiring_and_f16_node_lifecycle(ws_root):
    """End-to-end Checkpoint 1 wiring & regression checks covering H12, H7/H8/H10/H11, H9, F16, and Park homing:
    1) `coqui_survey_node.py` uses `select_best_reachable`, `FrontierStallTracker`, `PendingPhotoBook`,
       passes `terrain_grid=trav_grid` to `choose_descent_cmd`, and uses `first_reachable=True` +
       `home_failed.clear()` + `unstick_escape` in `return_home_staged`.
    2) `traversability_node.py` marks `driven_ok` via `global_map.mark_driven` ONLY when safely grounded
       (`tilt_deg < slope_critical_deg - 1.0`).
    3) Real `CoquiSurveyNode` methods (`defer_photo`, `_release_pending`, `visit_pending`,
       `finish_pending_photos`) preserve F16's 6th frog across a failed 2nd photo attempt AND flush it
       as an ear-only record at mission end (and even during a `MissionAbort` without calling `point_camera`)."""
    node_path = os.path.join(
        ws_root, 'src', 'ugv_main', 'ugv_coqui_behavior', 'ugv_coqui_behavior', 'coqui_survey_node.py')
    node_src = open(node_path, encoding='utf-8').read()
    ast.parse(node_src)

    # 1) H12: best_reachable uses select_best_reachable; explore_step uses explore_goal_extra_cost & frontier_stalls
    br_slice = node_src[node_src.index('def best_reachable'):node_src.index('def _active_failed')]
    assert 'sp.select_best_reachable(' in br_slice
    assert '1.25 * straight' not in br_slice, 'old straight-line ratio fast_accept bug must be removed!'
    ex_slice = node_src[node_src.index('def explore_step'):node_src.index('def frontier_unseeable')]
    assert 'explore_goal_extra_cost' in ex_slice and 'self.frontier_stalls.record_attempt' in ex_slice

    # 2) H9: slope_descent wires local /terrain_traversability/grid into choose_descent_cmd
    sd_slice = node_src[node_src.index('def slope_descent'):node_src.index('def unstick_escape')]
    assert 'terrain_grid=trav_grid' in sd_slice and 'self.trav_grid_msg' in sd_slice

    # 3) Park / Hill homing: return_home_staged preserves priority order via first_reachable=True
    home_slice = node_src[node_src.index('def return_home_staged'):node_src.index('def _run')]
    assert 'first_reachable=True' in home_slice
    assert 'home_failed.clear()' in home_slice
    assert 'self.unstick_escape(' in home_slice

    # 4) H7/H8/H10/H11: traversability_node marks driven corridor only when safely grounded
    trav_path = os.path.join(
        ws_root, 'src', 'ugv_main', 'ugv_traversability', 'ugv_traversability', 'traversability_node.py')
    trav_src = open(trav_path, encoding='utf-8').read()
    ast.parse(trav_src)
    timer_slice = trav_src[trav_src.index('def on_timer'):trav_src.index('def make_cloud')]
    assert 'robot_tilt_deg(' in timer_slice and 'slope_critical_deg - 1.0' in timer_slice
    assert 'self.global_map.mark_driven(' in timer_slice

    # 5) F16 pending-photo wiring & lifecycle check (pure-Python, zero rclpy required)
    dp_slice = node_src[node_src.index('def defer_photo'):node_src.index('def try_pending_photos')]
    assert 'self.pending_book.defer(' in dp_slice
    assert 'self.pending_book.unmask(' in dp_slice
    assert 'self.pending_book.release(' in dp_slice
    assert 'self.pending_book.ensure_masked(' in dp_slice
    assert 'finally:' in dp_slice
    rec_slice = node_src[node_src.index('def record('):node_src.index('def publish_markers')]
    assert 'ear_only_flush' in rec_slice
    assert 'not ear_only_flush and self.safety_abort_reason is None' in rec_slice
    fp_slice = node_src[node_src.index('def frog_point('):node_src.index('def aim(')]
    assert 'self.pose(quiet=True)' in fp_slice

    # Simulate exact F16 multi-attempt deferral + abort + end-of-mission ear-only flush on PendingPhotoBook
    class _StubTracker:
        def __init__(self, pos):
            self._tri = {
                'pos': list(pos), 'inliers': 9, 'n_obs': 12, 'n_origins': 3,
                'rays_per_place': [3, 3, 3], 'level_sd_db': 0.8, 'baseline_m': 2.5,
                'parallax_deg': 24.0, 'rms_deg': 0.5, 'uncertainty_m': 0.14, 'source_level_db': -1.0,
            }

        def triangulate(self):
            return self._tri

    book = sp.PendingPhotoBook()
    known = []
    trk = _StubTracker([32.19, 11.31, 3.27])
    e = book.defer(trk, steps=3, hunt_s=35.0, now=13012.4, pose_xy=(35.0, 9.0), known=known)
    assert len(book.entries) == 1 and len(known) == 1
    # 2nd attempt fails after unmasking (exact F16 scenario): must remain in book.entries AND known!
    book.unmask(e, known)
    book.defer(trk, steps=3, hunt_s=35.0, now=13226.6, pose_xy=(44.06, 14.68), known=known, entry=e)
    assert len(book.entries) == 1 and book.entries[0] is e and e['attempts'] == 2
    assert len(known) == 1 and known[0] is e['known']
    # Simulated abort during attempt 3: finally restores both book.entries and known
    book.unmask(e, known)
    book.ensure_masked(e, known)
    assert len(book.entries) == 1 and len(known) == 1
    # Final ear-only flush releases entry and records via should_accept_record
    book.release(e, known)
    assert len(book.entries) == 0 and len(known) == 0
    g = _world(size=20.0, origin=(22.0, 2.0), res=0.1, fill=0)
    ok, reason = sp.should_accept_record(
        trk.triangulate(), visually_confirmed=False,
        vantage='not reached (no viewpoint within 4.0 m reachable)', los_clear=False,
        grid=g, cfg={'lethal_cost': 65, 'min_rays': 6, 'min_places': 3, 'min_rays_per_place': 2,
                     'max_level_sd_db': 3.0, 'min_baseline_m': 1.0, 'min_parallax_deg': 15.0,
                     'max_uncertainty_m': 0.6, 'reject_empty_open_photo': True},
        heard_near=None, height_class='ground')
    assert ok is True and reason == 'acoustic_only_occluded'
