"""Offline scenario tests for the Coqui survey decision logic (no ROS, no Gazebo; ~seconds).

    cd src/ugv_main/ugv_coqui_behavior && python3 -m pytest test/test_survey_planning.py -q

Scenarios are synthetic costmaps (0 free, 100 lethal, -1 unknown) at 5 cm. `GridPlanner` stands in for
Nav2's planner (A* with the robot clearance); `simulate_hunt` replays the node's hunt loop with noisy
acoustic bearings and least-squares triangulation, using the same functions the node uses.
"""
import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from ugv_coqui_behavior import survey_planning as sp  # noqa: E402

CFG = {
    'clearance_m': 0.25, 'lethal_cost': 65, 'failed_radius_m': 1.0,
    'step_min_m': 0.8, 'step_max_m': 1.8, 'step_angles': 12, 'keepout_m': 1.2,
    'approach_until_m': 5.0, 'approach_gain_deg_per_m': 6.0, 'step_cost_deg_per_m': 4.0,
    'min_rays': 6, 'min_baseline_m': 1.0, 'max_uncertainty_m': 0.6, 'min_parallax_deg': 15.0, 'min_places': 3,
    'ray_inlier_deg': 6.0, 'anchor_tol_deg': 12.0, 'max_range_m': 25.0, 'doa_sigma_deg': 3.0,
    'standoff_ground_m': 1.4, 'standoff_elevated_m': 2.2, 'vantage_angles': 16,
    'vantage_extra_radii_m': [0.0, 0.5, 1.0, 2.0], 'los_skip_end_m': 0.5,
    'no_los_penalty': 10.0, 'extra_radius_penalty': 1.0,
}
RES = 0.05


def world(size=20.0, origin=(-10.0, -10.0)):
    n = int(size / RES)
    return sp.Grid(origin[0], origin[1], RES, np.zeros((n, n), dtype=np.int16))


def disc(g, cx, cy, r, val=100):
    yy, xx = np.mgrid[0:g.height, 0:g.width]
    X = g.origin_x + (xx + 0.5) * RES
    Y = g.origin_y + (yy + 0.5) * RES
    g.data[(X - cx) ** 2 + (Y - cy) ** 2 <= r * r] = val


def rect(g, x0, x1, y0, y1, val=100):
    yy, xx = np.mgrid[0:g.height, 0:g.width]
    X = g.origin_x + (xx + 0.5) * RES
    Y = g.origin_y + (yy + 0.5) * RES
    g.data[(X >= x0) & (X <= x1) & (Y >= y0) & (Y <= y1)] = val


# ------------------------------------------------------------------------------------- basics
def test_grid_queries():
    g = world()
    disc(g, 2.0, 0.0, 0.5)
    assert g.cost(2.0, 0.0) == 100 and g.cost(0.0, 0.0) == 0 and g.cost(50.0, 0.0) == -1
    assert not g.is_free(1.6, 0.0, 0.25, 65) and g.is_free(0.0, 0.0, 0.25, 65)
    assert g.line_blocked((0, 0), (4, 0), 65) and not g.line_blocked((0, 1), (4, 1), 65)
    fx, fy = g.nearest_free(2.0, 0.0, 0.25, 65, max_search=1.5)
    assert math.hypot(fx - 2.0, fy) >= 0.7


def test_bearing_attribution_to_known_frog():
    known = [{'pos': [6.0, 0.0, 0.0]}]
    assert sp.bearing_points_at_known((0, 0), 0.0, known, 2.0)
    assert sp.bearing_points_at_known((0, 0), math.radians(20), known, 2.0)      # within atan(2/6)+8 deg
    assert sp.bearing_points_at_known((0, 0), math.radians(35), known, 2.0) is None
    assert sp.near_known((5.0, 1.0), known, 2.0) and sp.near_known((3.0, 0.0), known, 2.0) is None


def test_height_classification():
    assert sp.classify_height(4.3, 2.8, 0.8) == 'elevated'
    assert sp.classify_height(3.0, 2.8, 0.8) == 'ground'


# ----------------------------------------------------------------------------- narrow bush gap
def bush_wall_with_gap(gap):
    """Two bushes forming a wall at x=2 with a gap of `gap` metres centred on y=0."""
    g = world()
    rect(g, 1.5, 2.5, -8.0, -gap / 2)
    rect(g, 1.5, 2.5, gap / 2, 8.0)
    return g


@pytest.mark.parametrize('gap,passable', [(0.3, False), (0.45, False), (0.8, True)])
def test_narrow_gap_between_bushes_is_planned_around_not_through(gap, passable):
    g = bush_wall_with_gap(gap)
    planner = sp.GridPlanner(g, CFG['clearance_m'], CFG['lethal_cost'])
    L = planner.plan((0.0, 0.0), (4.0, 0.0))
    assert L is not None                       # the wall ends at y=+-8, so there is always a way round
    if passable:
        assert L == pytest.approx(4.0, abs=0.5)    # straight through the gap
    else:
        assert L > 15.0                             # around the end of the wall, never through the gap


def test_baseline_step_never_proposes_a_spot_in_or_beyond_an_impassable_gap():
    """Frog behind a bush wall with a 0.3 m gap: the best-parallax steps are across the wall,
    but no candidate inside the bush is proposed and the planner rejects those beyond it, so the
    robot steps sideways on its own side instead."""
    g = bush_wall_with_gap(0.3)
    planner = sp.GridPlanner(g, CFG['clearance_m'], CFG['lethal_cost'])
    frog = (5.0, 0.0)
    cands = sp.baseline_step_candidates((0.5, 0.0), frog, [(0.5, 0.0)], g, CFG)
    assert cands
    for _, c in cands:
        assert g.is_free(c[0], c[1], CFG['clearance_m'], CFG['lethal_cost'])
    reachable = [c for _, c in cands if planner.plan((0.5, 0.0), c) is not None]
    assert reachable and all(c[0] < 1.5 for c in reachable)
    best = reachable[0]
    assert sp.parallax_deg(frog, [(0.5, 0.0)], best) > 8.0


# ---------------------------------------------------------------------------------- vantage
def test_vantage_frog_inside_bush_stops_outside_and_flags_no_line_of_sight():
    g = world()
    disc(g, 4.0, 0.0, 1.6)                     # dense bush, frog ~at its centre
    frog = (4.0, 0.0, 0.0)
    cands = sp.vantage_candidates(frog, (0.0, 0.0), 'ground', g, CFG)
    assert cands, 'some viewpoint outside the bush must exist'
    for _, (vx, vy, _), r, los in cands:
        assert math.hypot(vx - 4.0, vy) > 1.6 + CFG['clearance_m'] - 1e-6
        assert not los                          # the bush hides a frog sitting inside it
    planner = sp.GridPlanner(g, CFG['clearance_m'], CFG['lethal_cost'])
    assert planner.plan((0.0, 0.0), cands[0][1][:2]) is not None


def test_vantage_frog_behind_trunk_picks_a_side_with_line_of_sight():
    g = world()
    disc(g, 3.0, 0.0, 0.25)                    # trunk between robot and frog
    frog = (3.6, 0.0, 0.0)
    cands = sp.vantage_candidates(frog, (0.0, 0.0), 'ground', g, CFG)
    best = cands[0]
    assert best[3], 'best viewpoint must have line of sight'
    assert not g.line_blocked(best[1][:2], frog[:2], 65, skip_start=0.25, skip_end=0.5)
    # the straight-ahead viewpoint (in line with the trunk) is not the chosen one
    assert abs(best[1][1]) > 0.4


def test_vantage_elevated_frog_uses_longer_standoff_and_ignores_low_obstacles():
    g = world()
    disc(g, 3.0, 0.0, 0.25)                    # its trunk
    rect(g, 1.0, 1.4, -3, 3)                    # low bush row between robot and tree
    frog = (3.0, -0.3, 1.5)
    cands = sp.vantage_candidates(frog, (0.0, 0.0), 'elevated', g, CFG)
    assert cands and all(c[3] for c in cands)
    assert min(c[2] for c in cands) == pytest.approx(CFG['standoff_elevated_m'])


# ------------------------------------------------------------------------- coverage of drivable ground
def test_viewpoints_never_farther_than_photo_range():
    """Regression: photos were taken 8-18 m from frogs behind obstacles (fallback radii up to 8 m)."""
    g = world()
    frog = (3.0, 0.0, 0.05)
    rect(g, 1.0, 1.3, -3.0, 3.0)                   # a log between robot and frog
    cfg = dict(CFG, vantage_extra_radii_m=[0.0, 0.5, 1.0, 1.6, 3.0, 6.0], photo_max_range_m=4.0)
    for kind in ('ground', 'elevated'):
        cands = sp.vantage_candidates(frog, (0.0, 0.0), kind, g, cfg)
        assert cands
        assert all(r <= 4.0 + 1e-6 for _, _, r, _ in cands)
        assert all(math.hypot(v[0] - frog[0], v[1] - frog[1]) <= 4.0 + 1e-6 for _, v, _, _ in cands)
    # nothing within range seen free: no viewpoint at all (the node approaches or defers the photo)
    g.data[:, :] = -1
    rect(g, -6.0, -2.0, -2.0, 2.0, val=0)          # only the robot's side, > 5 m from the frog, is mapped
    assert sp.vantage_candidates(frog, (-4.0, 0.0), 'ground', g, cfg, allow_unknown=False) == []


def test_approach_points_lead_toward_an_unmapped_frog_over_seen_ground():
    g = world()
    g.data[:, :] = -1
    rect(g, -6.0, 0.5, -3.0, 3.0, val=0)           # mapped so far: west of x = 0.5
    frog = (4.0, 0.0)
    cfg = dict(CFG, approach_max_m=8.0)
    pts = sp.approach_points(frog, (-4.0, 0.0), g, cfg)
    assert pts
    d = [math.hypot(x - frog[0], y - frog[1]) for x, y in pts]
    assert d == sorted(d)                          # nearest to the frog first
    assert d[0] < 4.5 and all(v >= CFG['keepout_m'] and v <= 8.0 + 1e-6 for v in d)
    for x, y in pts:
        assert g.is_free(x, y, CFG['clearance_m'], 65, allow_unknown=False)
    # never inside a recorded frog's keep-out
    near = sp.approach_points(frog, (-4.0, 0.0), g, cfg, known=[{'pos': [pts[0][0], pts[0][1], 0.0]}])
    assert all(math.hypot(x - pts[0][0], y - pts[0][1]) > 0.9 for x, y in near)


def test_coverage_map_tracks_drivable_blocked_and_heard_ground():
    g = world(size=20.0, origin=(-10.0, -10.0))
    g.data[:, :] = -1
    rect(g, -4.0, 4.0, -4.0, 4.0, val=0)          # seen and drivable
    rect(g, 1.0, 4.0, 1.0, 4.0, val=100)          # a seen bush
    cov = sp.CoverageMap([-8.0, 8.0, -8.0, 8.0], 0.5)
    cov.update(g, 65)
    drivable, heard = cov.stats()
    assert drivable == pytest.approx(64.0 - 9.0, abs=1.0) and heard == 0.0
    assert cov.state[cov.cell(2.5, 2.5)[::-1]] == cov.BLOCKED
    assert cov.state[cov.cell(-6.0, -6.0)[::-1]] == cov.UNKNOWN      # never seen: no goal in itself
    # a later look keeps what the rolling costmap no longer shows
    g.data[:, :] = -1
    cov.update(g, 65)
    assert cov.stats()[0] == pytest.approx(drivable)
    cov.mark_heard((-2.0, -2.0), 3.0)
    assert 0.0 < cov.heard_pct() < 100.0
    assert not cov.unheard_near((-2.0, -2.0), 1.0) and cov.unheard_near((3.5, -3.5), 1.0)
    # the bush itself is never "unheard ground"
    assert not cov.unheard_near((2.5, 2.5), 0.4)
    st = {s for _, _, s in cov.patches(0.0)}
    assert st == {'heard', 'open'}
    cov.mark_unreachable((3.5, -3.5), 1.0, until=100.0)
    assert {s for _, _, s in cov.patches(0.0)} == {'heard', 'open', 'unreachable'}
    assert cov.any_unreachable(0.0) and not cov.any_unreachable(100.0)
    cov.mark_heard((0.0, 0.0), 20.0)
    assert cov.heard_pct() == pytest.approx(100.0) and cov.clusters(0.0) == []


def test_coverage_goals_go_to_unheard_drivable_ground_only():
    g = world(size=20.0, origin=(-10.0, -10.0))
    g.data[:, :] = -1
    rect(g, -6.0, 6.0, -1.0, 1.0, val=0)          # a 12 m corridor seen from the middle
    cov = sp.CoverageMap([-9.0, 9.0, -9.0, 9.0], 0.5)
    cov.update(g, 65)
    cov.mark_heard((0.0, 0.0), 3.5)               # the middle has been heard
    cfg = dict(CFG, frontier_heading_penalty_m=2.0)
    goals = sp.coverage_goals((0.0, 0.0), 0.0, cov, g, 0.0, cfg)
    assert len(goals) == 2                         # one per unheard end of the corridor
    xs = sorted(xy[0] for _, xy, _ in goals)
    assert xs[0] < -3.0 and xs[1] > 3.0
    assert goals[0][1][0] > 0.0                    # facing east: the east end first
    for _, xy, _ in goals:
        assert g.is_free(xy[0], xy[1], CFG['clearance_m'], 65, allow_unknown=False)
    # ground Nav2 could not reach waits out its cooldown; nothing open is left once all is heard
    cov.mark_unreachable((5.0, 0.0), 2.5, until=50.0)
    assert all(xy[0] < 0.0 for _, xy, _ in sp.coverage_goals((0.0, 0.0), 0.0, cov, g, 0.0, cfg))
    cov.mark_heard((-5.0, 0.0), 3.5)
    cov.mark_heard((5.0, 0.0), 3.5)
    assert sp.coverage_goals((0.0, 0.0), 0.0, cov, g, 100.0, cfg) == []


# --------------------------------------------------------------------- robust triangulation
def bearing(o, target, rng, noise_deg):
    a = math.atan2(target[1] - o[1], target[0] - o[0]) + math.radians(rng.normal(0, noise_deg))
    dz = target[2] - o[2]
    el = math.atan2(dz, math.hypot(target[0] - o[0], target[1] - o[1])) + math.radians(rng.normal(0, noise_deg))
    return np.array([math.cos(el) * math.cos(a), math.cos(el) * math.sin(a), math.sin(el)])


def test_robust_triangulation_ignores_a_second_frog_calling_in_between():
    rng = np.random.default_rng(3)
    target, other = (6.0, 2.0, 0.05), (3.0, -5.0, 0.05)
    places = [(0, 0, 0.1), (0.8, -0.6, 0.1), (1.4, -1.4, 0.1), (0.4, 1.0, 0.1)]
    O, D, label = [], [], []
    for p in places:
        for _ in range(5):
            O.append(p)
            D.append(bearing(p, target, rng, 2.5))
            label.append('target')
        for _ in range(5):                     # the other frog calls just as often
            O.append(p)
            D.append(bearing(p, other, rng, 2.5))
            label.append('other')
    label = np.array(label)
    anchor = (np.array(places[0]), bearing(places[0], target, rng, 0.0))
    tri = sp.robust_triangulate(O, D, anchor, CFG)
    assert tri is not None
    assert not np.any(tri['inlier_mask'] & (label == 'other')), "the other frog's bearings must not be used"
    assert np.sum(tri['inlier_mask'] & (label == 'target')) >= 17
    # same answer as triangulating the target's bearings alone (noise limits accuracy, not the mixing)
    alone = sp.robust_triangulate([o for o, lb in zip(O, label) if lb == 'target'],
                                  [d for d, lb in zip(D, label) if lb == 'target'], anchor, CFG)
    assert math.hypot(tri['pos'][0] - alone['pos'][0], tri['pos'][1] - alone['pos'][1]) < 0.05
    assert math.hypot(tri['pos'][0] - 6.0, tri['pos'][1] - 2.0) < 1.2   # ~25 deg parallax, 2.5 deg noise
    assert tri['n_origins'] == 4 and tri['parallax_deg'] > 15
    # anchoring on the other frog finds the other frog from the same bearings
    anchor2 = (np.array(places[0]), bearing(places[0], other, rng, 0.0))
    tri2 = sp.robust_triangulate(O, D, anchor2, CFG)
    assert not np.any(tri2['inlier_mask'] & (label == 'target'))
    assert math.hypot(tri2["pos"][0] - 3.0, tri2["pos"][1] + 5.0) < 1.2


def test_robust_triangulation_needs_two_places_and_recovers_height():
    rng = np.random.default_rng(0)
    frog = (5.0, 0.0, 1.6)                      # perched 1.5 m above the robot's ground
    one = [(0, 0, 0.1)] * 6
    D1 = [bearing(p, frog, rng, 2.0) for p in one]
    anchor = (np.array(one[0]), D1[0])
    assert sp.robust_triangulate(one, D1, anchor, CFG) is None
    two = one + [(0.5, 1.2, 0.1)] * 6 + [(1.0, -1.2, 0.1)] * 6
    D2 = D1 + [bearing(p, frog, rng, 2.0) for p in two[6:]]
    tri = sp.robust_triangulate(two, D2, anchor, CFG)
    assert tri is not None and math.hypot(tri['pos'][0] - 5.0, tri['pos'][1]) < 0.5
    assert abs(tri['pos'][2] - 1.6) < 0.5
    assert sp.classify_height(tri['pos'][2], 0.0, 0.8) == 'elevated'


# ---------------------------------------------------------------------- simulated hunt loop
def simulate_hunt(g, robot, frog, noise_deg=3.0, seed=0, max_steps=8, rays_per_stop=4, distractor=None):
    """Replays the node's HUNT loop: listen (noisy bearings, optionally a second frog calling too),
    robust triangulation anchored on the first call, pick the best reachable baseline step, move.
    Returns (estimate, steps, robot path)."""
    rng = np.random.default_rng(seed)
    planner = sp.GridPlanner(g, CFG['clearance_m'], CFG['lethal_cost'])
    frog3 = (frog[0], frog[1], 0.05)
    O, D, path = [], [], [tuple(robot)]
    anchor = (np.array([robot[0], robot[1], 0.1]), bearing((robot[0], robot[1], 0.1), frog3, rng, noise_deg))
    tri = None
    for step in range(max_steps + 1):
        o = (robot[0], robot[1], 0.1)
        for _ in range(rays_per_stop):
            O.append(o)
            D.append(bearing(o, frog3, rng, noise_deg))
            if distractor is not None:
                O.append(o)
                D.append(bearing(o, (distractor[0], distractor[1], 0.05), rng, noise_deg))
        tri = sp.robust_triangulate(O, D, anchor, CFG)
        if tri is None:
            est = (anchor[0][0] + 6.0 * anchor[1][0], anchor[0][1] + 6.0 * anchor[1][1])
            places = [tuple(robot)]
        else:
            est = tri['pos'][:2]
            places = [tuple(oo[:2]) for oo, m in zip(O, tri['inlier_mask']) if m]
            if sp.triangulation_done(tri, CFG):
                break
        cands = sp.baseline_step_candidates(robot, est, places, g, CFG)
        nxt = None
        for _, c in cands[:6]:
            if planner.plan(robot, c) is not None:
                nxt = c
                break
        assert nxt is not None, 'no reachable baseline step'
        assert g.is_free(nxt[0], nxt[1], CFG['clearance_m'], CFG['lethal_cost'])
        robot = nxt
        path.append(tuple(robot))
    return (tri['pos'] if tri else est), step, path


@pytest.mark.parametrize('name,setup,frog', [
    ('open', lambda g: None, (5.0, 1.0)),
    ('behind_trunk', lambda g: disc(g, 4.4, 1.0, 0.25), (5.0, 1.0)),
    ('inside_bush', lambda g: disc(g, 5.0, 1.0, 1.5), (5.0, 1.0)),
    ('bush_wall_with_small_gap', lambda g: (rect(g, 2.5, 3.2, -8, 0.85), rect(g, 2.5, 3.2, 1.15, 8)), (5.0, 1.0)),
])
@pytest.mark.parametrize('seed', [0, 1, 2])
@pytest.mark.parametrize('distractor', [None, (2.0, -6.0)])
def test_simulated_hunt_converges_without_entering_obstacles(name, setup, frog, seed, distractor):
    g = world()
    setup(g)
    est, steps, path = simulate_hunt(g, (0.0, 0.0), frog, seed=seed, distractor=distractor)
    err = math.hypot(est[0] - frog[0], est[1] - frog[1])
    assert err < 0.8, f'{name}: estimate {est} is {err:.2f} m off after {steps} steps'
    assert steps <= 6
    for p in path:
        assert g.is_free(p[0], p[1], CFG['clearance_m'], CFG['lethal_cost'])


# ------------------------------------------------------------------ recorded Gazebo regression
def test_recorded_gazebo_hunt_bush_frog_with_base_parameters():
    """Bearings recorded in Gazebo while hunting the frog inside the bush. With the first parameters
    (6 deg window, inlier counting) a neighbouring frog's bout pulled the estimate 0.95 m off; with the
    base parameters (2 deg, MSAC scoring, bouts) it must land on the frog."""
    import json
    import yaml
    fx = json.load(open(os.path.join(os.path.dirname(__file__), 'data', 'hunt_bush_frog_gazebo.json')))
    base = yaml.safe_load(open(os.path.join(os.path.dirname(__file__), '..', 'config', 'survey_base.yaml')))
    cfg = base['coqui_survey']['ros__parameters']
    obs = np.array(fx['obs'])
    anchor = (np.array(fx['anchor'][0]), np.array(fx['anchor'][1]))
    groups = sp.bout_ids(list(obs[:, 0]), cfg['bout_gap_s'])
    tri = sp.robust_triangulate(obs[:, 1:4], obs[:, 4:7], anchor, cfg, groups=groups)
    true = fx['true_frog']
    assert math.hypot(tri['pos'][0] - true[0], tri['pos'][1] - true[1]) < 0.3
    assert abs(tri['pos'][2] - true[2]) < 0.3


def test_vantage_prefers_ground_already_seen_free_over_unknown():
    """Next to a bush the unseen cells usually turn out to be bush: only seen-free viewpoints are
    offered unless asked otherwise."""
    g = world()
    disc(g, 4.0, 0.0, 1.0)                     # bush with the frog in it
    rect(g, 4.0, 10.0, -10.0, 10.0, val=-1)    # far side of the bush not seen yet
    frog = (4.0, 0.0, 0.0)
    seen = sp.vantage_candidates(frog, (0.0, 0.0), 'ground', g, CFG)
    assert seen and all(v[0] < 4.0 for _, v, _, _ in seen)
    anyc = sp.vantage_candidates(frog, (0.0, 0.0), 'ground', g, CFG, allow_unknown=True)
    assert any(v[0] > 4.0 for _, v, _, _ in anyc)


def test_baseline_steps_prefer_ground_already_seen_free():
    g = world()
    rect(g, 0.6, 10.0, -10.0, 10.0, val=-1)    # everything beyond x=0.6 unseen (e.g. a bush edge)
    cands = sp.baseline_step_candidates((0.0, 0.0), (5.0, 0.0), [(0.0, 0.0)], g, CFG)
    assert cands and all(c[0] <= 0.6 for _, c in cands)
    anyc = sp.baseline_step_candidates((0.0, 0.0), (5.0, 0.0), [(0.0, 0.0)], g, CFG, allow_unknown=True)
    assert any(c[0] > 0.6 for _, c in anyc)


# ----------------------------------------------------------------------- frontier & two-tier acoustics
def test_frontier_candidates_cluster_heading_and_whisper_bias():
    g = world(size=20.0, origin=(-10.0, -10.0))
    g.data[:, :] = -1
    # robot mapped a 6 m square around (0, 0), leaving frontiers to east (+x) and west (-x)
    rect(g, -3.0, 3.0, -3.0, 3.0, val=0)
    # obstacle blocking north and south borders
    rect(g, -3.5, 3.5, 2.8, 3.5, val=100)
    rect(g, -3.5, 3.5, -3.5, -2.8, val=100)
    area = [-9.0, 9.0, -9.0, 9.0]
    # facing east (yaw=0): east frontier wins via heading continuity
    cands = sp.frontier_candidates((0.0, 0.0), 0.0, area, g, [], CFG)
    assert len(cands) >= 2
    assert cands[0][1][0] > 2.0
    # weak Tier-1 whisper ray pointing west (pi): flips preference to west frontier!
    biased = sp.frontier_candidates((0.0, 0.0), 0.0, area, g, [], CFG, weak_rays=[((0.0, 0.0), math.pi, 11.5)])
    assert biased[0][1][0] < -2.0
    assert sp.frontier_still_unknown(biased[0][1], g, 1.0)
    # frontiers with nothing unheard around them add nothing to the survey (e.g. tree shadows in heard ground)
    cov = sp.CoverageMap(area, 0.5)
    cov.update(g, 65)
    cov.mark_heard((6.0, 0.0), 6.0)                # everything east, out to beyond the frontier, has been heard
    west_only = sp.frontier_candidates((0.0, 0.0), 0.0, area, g, [], CFG, coverage=cov, useful_radius=2.0)
    assert west_only and all(xy[0] < 0.0 for _, xy, _ in west_only)
    # ... and so do frontiers with only a sliver of unheard ground near them (the edge of a listening circle)
    cov2 = sp.CoverageMap(area, 0.5)
    cov2.update(g, 65)
    cov2.mark_heard((0.0, 0.0), 30.0)             # all heard but a 1 m2 sliver east and 9 m2 west
    for x0, x1 in ((5.5, 6.5), (-7.5, -4.5)):
        ix0, iy0 = cov2.cell(x0 + 0.01, -0.49 if x0 > 0 else -1.49)
        ix1, iy1 = cov2.cell(x1 - 0.01, 0.49 if x0 > 0 else 1.49)
        cov2.heard[iy0:iy1 + 1, ix0:ix1 + 1] = False
    assert cov2.unheard_area_near((6.0, 0.0), 2.0) == pytest.approx(1.0)
    strict = sp.frontier_candidates((0.0, 0.0), 0.0, area, g, [], dict(CFG, frontier_min_unheard_m2=4.0),
                                    coverage=cov2, useful_radius=4.0)
    assert strict and all(xy[0] < 0.0 for _, xy, _ in strict)    # only the west frontier is worth the trip
    lax = sp.frontier_candidates((0.0, 0.0), 0.0, area, g, [], dict(CFG, frontier_min_unheard_m2=0.5),
                                 coverage=cov2, useful_radius=4.0)
    assert any(xy[0] > 0.0 for _, xy, _ in lax)
    # a located frog still waiting for its photo pulls exploration toward it
    pulled = sp.frontier_candidates((0.0, 0.0), 0.0, area, g, [], dict(CFG, frontier_attract_bonus_m=8.0),
                                    attractors=[(-6.0, 0.0)])
    assert pulled[0][1][0] < -2.0


def test_adaptive_baseline_steps_fit_tight_corridor_and_scale_with_range():
    g = world()
    # narrow 0.9 m corridor along x, walls at y = +-0.45
    rect(g, -8.0, 8.0, 0.45, 8.0, val=100)
    rect(g, -8.0, 8.0, -8.0, -0.45, val=100)
    acfg = dict(CFG, clearance_m=0.18, adaptive_steps=True)
    # close frog off to the side: nimble 0.45 m steps along the narrow corridor are offered
    close_cands = sp.baseline_step_candidates((0.0, 0.0), (0.0, 2.5), [(0.0, 0.0)], g, acfg)
    assert close_cands
    dists = [math.hypot(c[0], c[1]) for _, c in close_cands]
    assert min(dists) < 0.6
    # distant frog (12 m): longer steps > 2.0 m are offered for faster parallax
    far_cands = sp.baseline_step_candidates((0.0, 0.0), (0.0, 12.0), [(0.0, 0.0)], world(), acfg)
    assert max(math.hypot(c[0], c[1]) for _, c in far_cands) > 2.2


def test_passive_triangulation_catches_quiet_frog_while_ignoring_known():
    rng = np.random.default_rng(7)
    frog = (6.0, 3.0, 2.8)
    obs = []
    t = 0.0
    for ox, oy in [(0.0, 0.0), (2.5, 0.0), (5.0, 0.0)]:
        for _ in range(3):
            o = np.array([ox, oy, 2.8])
            d = bearing(o, frog, rng, 1.0)
            obs.append((t, o, d, 11.8))  # quiet (< hunt_trigger_snr_db)
            t += 0.5
        t += 2.0  # distinct bouts
    cfg = dict(CFG, known_frog_radius_m=2.0, bout_gap_s=1.2)
    tri, anchor = sp.check_passive_triangulation(obs, [], cfg)
    assert tri is not None and anchor is not None
    assert math.hypot(tri['pos'][0] - frog[0], tri['pos'][1] - frog[1]) < 0.6
    # once recorded as known, passive check ignores it
    tri2, _ = sp.check_passive_triangulation(obs, [{'pos': list(frog)}], cfg)
    assert tri2 is None


def test_intrabount_moving_triangulation_and_area_boundary_margin():
    rng = np.random.default_rng(11)
    frog = (40.5, -2.5, 3.0)
    # Single continuous calling bout (dt=0.75s < bout_gap_s=1.2s) while fast robot moves 2.7 m
    O = [np.array([46.8 - 0.1 * k, 0.0 - 0.25 * k, 2.8]) for k in range(11)]
    D = [bearing(o, frog, rng, 0.8) for o in O]
    groups = sp.bout_ids([0.75 * k for k in range(11)], 1.2)
    assert len(set(groups)) == 1
    tri = sp.robust_triangulate(O, D, (O[0], D[0]), CFG, groups=groups)
    assert tri is not None
    assert math.hypot(tri['pos'][0] - frog[0], tri['pos'][1] - frog[1]) < 0.6
    # Boundary safety margin keeps baseline steps and vantages strictly inside survey_area
    g = world(size=30.0, origin=(30.0, -15.0))
    bcfg = dict(CFG, survey_area=[30.0, 50.0, -15.0, 15.0], area_margin_m=1.2)
    cands = sp.baseline_step_candidates((48.6, -6.0), (47.5, -9.0), [(48.6, -6.0)], g, bcfg)
    assert cands and all(c[0] <= 48.8 + 1e-9 for _, c in cands)
    vcands = sp.vantage_candidates((48.5, -6.0, 3.0), (46.0, -6.0), 'ground', g, bcfg)
    assert vcands and all(v[0] <= 48.8 + 1e-9 for _, v, _, _ in vcands)
    # Close-range elevation rays outweigh noisy distant rays in z estimation
    elev_frog = (47.5, -9.5, 4.4)
    O_far = [np.array([24.0 + 0.3 * k, -8.5, 3.5]) for k in range(6)]
    D_far = [np.array([elev_frog[0] - o[0], elev_frog[1] - o[1], -1.5]) for o in O_far]
    D_far = [d / np.linalg.norm(d) for d in D_far]
    O_near = [np.array([46.5, -3.5 + 0.5 * k, 2.8]) for k in range(3)]
    D_near = [bearing(o, elev_frog, rng, 0.2) for o in O_near]
    tri_z = sp.robust_triangulate(O_far + O_near, D_far + D_near, (O_near[-1], D_near[-1]), CFG)
    assert tri_z is not None and abs(tri_z['pos'][2] - 4.4) < 0.3


def test_refinement_cannot_drift_behind_anchor_onto_collinear_distant_frog():
    """When the robot drives west past a close foreground frog while earlier bouts pointed straight
    west at a distant collinear frog, the distant frog's rays pass near the anchor. Refinement must
    reject any hypothesis that pulls the estimate off or behind the anchor bearing."""
    rng = np.random.default_rng(19)
    near_frog = (30.0, -13.9, 2.6)
    far_frog = (16.1, -11.5, 2.7)
    O, D, times = [], [], []
    # Bout 0: robot driving west from x=32.4 to 30.2 hearing the distant west frog
    for k in range(10):
        o = np.array([32.4 - 0.24 * k, -13.8 + 0.04 * k, 2.65])
        O.append(o)
        D.append(bearing(o, far_frog, rng, 0.5))
        times.append(0.75 * k)
    # Bout 1: robot passes the close frog from x=30.1 to 28.2, anchor points SE (+x, -y)
    for k in range(10):
        o = np.array([30.1 - 0.21 * k, -13.4 + 0.08 * k, 2.70])
        O.append(o)
        D.append(bearing(o, near_frog, rng, 1.0))
        times.append(10.0 + 0.75 * k)
    anchor = (O[14], D[14])
    groups = sp.bout_ids(times, 1.2)
    cfg = dict(CFG, ray_inlier_deg=2.0, anchor_tol_deg=8.0)
    tri = sp.robust_triangulate(O, D, anchor, cfg, groups=groups)
    assert tri is not None
    assert math.hypot(tri['pos'][0] - near_frog[0], tri['pos'][1] - near_frog[1]) < 0.35


def test_low_slope_preference_in_vantage_frontiers_and_path_cost():
    g = world(size=20.0, origin=(-10.0, -10.0))
    # North half (y > 0) is a 18 deg sloped hillside (cost=55); south half (y <= 0) is flat trail (cost=0)
    rect(g, -10.0, 10.0, 0.2, 10.0, val=55)
    # 1) Vantage around an elevated tree frog at (0, 0): robot starts slightly uphill at (0, 1.5),
    #    yet flat trail viewpoints (cost=0, y <= 0) must outrank closer tilted hillside viewpoints (y > 0.2, cost=55)
    vcands = sp.vantage_candidates((0.0, 0.0, 1.5), (0.0, 1.5), 'elevated', g, CFG)
    assert vcands and vcands[0][1][1] <= 0.01
    assert g.cost(vcands[0][1][0], vcands[0][1][1]) == 0
    # 2) Terrain-weighted path cost: 5 m flat detour beats 3 m steep hillside shortcut
    flat_path = [(0.0, -1.0), (5.0, -1.0)]
    steep_path = [(0.0, 1.0), (3.0, 1.0)]
    assert sp.path_terrain_cost(flat_path, g, slope_weight=3.0) < sp.path_terrain_cost(steep_path, g, slope_weight=3.0)


def test_downhill_frog_routes_around_switchback_and_rejects_unknown_cliff_shortcut():
    """Upper ridge (y=+6) and lower trail (y=-6) separated by a cliff band (half lethal 100, half
    unseen -1) with a gentle switchback connecting them on the west end (x in [-8, -6]).
    Direct cliff shortcuts must be rejected by `path_unknown_run_m` / `path_crosses_lethal`, while
    planning around the switchback reaches a safe known-free lower-trail vantage."""
    g = world(size=24.0, origin=(-12.0, -12.0))
    # East half of cliff band is unmapped (-1); middle is mapped lethal cliff (100); west x<-6 is switchback (cost=15)
    rect(g, -6.0, 2.0, -4.0, 4.0, val=100)
    rect(g, 2.0, 12.0, -4.0, 4.0, val=-1)
    rect(g, -9.0, -6.0, -4.0, 4.0, val=15)

    robot = (4.0, 6.0)
    frog = (4.0, -5.8, 2.5)

    # 1) NavfnPlanner-style shortcut straight across the unmapped (-1) cliff has >7 m unknown run -> rejected!
    shortcut = [(4.0, 6.0), (4.0, 3.5), (4.0, -4.5)]
    assert sp.path_unknown_run_m(shortcut, g) > 7.0
    # Short local path grazing <= 0.5 m of unknown stays allowed (<= 1.2 m)
    local_graze = [(4.0, 6.0), (4.0, 3.7), (3.5, 4.5)]
    assert sp.path_unknown_run_m(local_graze, g) < 1.0

    # 2) Vantage candidates on known-free ground sit on the lower trail (y <= -4.2) and route via the west switchback
    vcands = sp.vantage_candidates(frog, robot, 'ground', g, CFG, allow_unknown=False, max_cost=55)
    assert vcands
    planner = sp.GridPlanner(g, CFG['clearance_m'], CFG['lethal_cost'], allow_unknown=False)
    best_goal = vcands[0][1][:2]
    path_len = planner.plan(robot, best_goal)
    assert path_len is not None and path_len > 24.0  # detours around west switchback, never straight across cliff


def test_mid_cliff_elevated_frog_uses_elevation_book_and_safe_ridge_standoff():
    """Replay Nov 26 `coqui_004`: robot on upper plateau `(35.35, 8.15, z=14.05)`, frog at
    `(39.60, -0.35, z=13.94)` perched in a tree mid-cliff (`z_ground=8.88`).
    1) `ElevationBook` + `classify_frog_height` classifies the frog as `'elevated'` (not `'ground'`).
    2) Close 1.4..4.2 m vantages are all steep/unknown (`[]`), `safe_staging_point` stays on the flat
       plateau (`y >= 4.8`), and fallback stand-off radii select a safe plateau viewpoint (`cost == 0`)."""
    eb = sp.ElevationBook(resolution=0.50)
    rng = np.random.default_rng(42)
    xs = rng.uniform(38.8, 40.4, 80)
    ys = rng.uniform(-1.2, 0.4, 80)
    zs = np.full(80, 8.88)
    zs[:15] = 11.5  # bush/branch returns mixed in -> 20th percentile still recovers ground z ~ 8.88
    eb.update_points(xs, ys, zs)
    gz = eb.ground_z(39.60, -0.35)
    assert gz is not None and abs(gz - 8.88) < 0.15
    assert sp.classify_frog_height(13.94, gz, 14.05, 0.8) == 'elevated'
    # Unobserved ground far below robot also conservatively classifies as 'elevated'
    assert sp.classify_frog_height(9.0, None, 14.05, 0.8) == 'elevated'

    g = sp.Grid(28.0, -6.0, 0.10, np.zeros((200, 200), dtype=np.int16))
    yy, xx = np.mgrid[0:g.height, 0:g.width]
    Y = g.origin_y + (yy + 0.5) * g.resolution
    g.data[(Y >= 2.0) & (Y < 4.6)] = 85   # steep 25-42 deg rollover
    g.data[Y < 2.0] = -1                  # occluded cliff face

    frog = (39.60, -0.35, 13.94)
    robot = (35.35, 8.15)
    cfg = dict(CFG, vantage_max_cost=55)

    # Close vantages around (39.6, -0.35) are all in -1 or cost=85 -> empty when allow_unknown=False
    assert sp.vantage_candidates(frog, robot, 'elevated', g, cfg, allow_unknown=False, max_cost=55) == []

    # Safe staging approaches plateau edge (y >= 4.8) without crossing into cost=85 or -1
    stage = sp.safe_staging_point(robot, frog[:2], g, cfg, min_standoff=2.8)
    assert stage is not None and stage[1] >= 4.75 and g.cost(*stage) == 0

    # Extended fallback stand-off finds a safe known-free ridge vantage on the plateau (y >= 4.8)
    fb = sp.vantage_candidates(
        frog, stage, 'elevated', g, cfg, allow_unknown=False, extra_radii=[3.0, 4.5, 6.0, 8.0], max_cost=55)
    assert fb
    vx, vy, _ = fb[0][1]
    assert vy >= 4.75 and g.cost(vx, vy) == 0


def test_elevated_perch_alternate_side_vantage_and_record_acceptance():
    """Park picnic-table / tree-trunk elevated perch scenario:
    1) `alternate_side_vantages` steps >= 100 deg around an elevated frog (preferring ~180 deg opposite)
       so a frog occluded by a tree trunk or near tabletop lip is photographed from the clear side.
    2) If an overhead branch/tabletop still occludes the camera even though ground cost underneath `(x, y)`
       is 0, `should_accept_record(..., height_class='elevated')` accepts a full triangulation + viewpoint
       hearing rather than falsely rejecting as `'photo_contradicts_open_ground'`, while ground frogs on
       free ground still reject empty photos."""
    g = world(size=20.0, origin=(-10.0, -10.0))
    # Two picnic-table leg assemblies at x = -1.1 and x = +1.1; ground under tabletop center (0, 0) is free (0)
    rect(g, -1.25, -0.95, -0.6, 0.6, val=100)
    rect(g, 0.95, 1.25, -0.6, 0.6, val=100)
    frog = [0.0, -0.3, 1.15]   # 1.15 m high on picnic tabletop (south rim)
    north_view = (0.0, 1.9)    # robot arrived on north side where tabletop lip occludes upward sightline

    alt = sp.alternate_side_vantages(frog, north_view, 'elevated', g, CFG, max_cost=55)
    assert alt, 'expected reachable opposite-side viewpoints around picnic table'
    best_vx, best_vy, _ = alt[0][1]
    # Opposite side of north_view (+Y) around frog (0, -0.3) is on the south (-Y) side!
    assert best_vy < -1.8, f'expected opposite south-side vantage, got ({best_vx:.2f}, {best_vy:.2f})'
    cur_ang = math.atan2(north_view[1] - frog[1], north_view[0] - frog[0])
    alt_ang = math.atan2(best_vy - frog[1], best_vx - frog[0])
    assert abs(sp.wrap(alt_ang - cur_ang)) >= 1.75

    tri = {
        'pos': frog, 'inliers': 9, 'n_origins': 3, 'rays_per_place': [3, 3, 3],
        'level_sd_db': 1.2, 'baseline_m': 2.5, 'parallax_deg': 28.0, 'uncertainty_m': 0.18,
    }
    # Ground frog at (0, -0.3) with free ground cost=0 and empty photo IS rejected
    ok_g, why_g = sp.should_accept_record(
        tri, visually_confirmed=False, vantage='reached', los_clear=True, grid=g, cfg=CFG,
        heard_near=True, height_class='ground')
    assert not ok_g and why_g == 'photo_contradicts_open_ground'

    # Elevated frog at z=1.15 m above free ground cost=0 is NOT falsely rejected as open ground
    ok_e, why_e = sp.should_accept_record(
        tri, visually_confirmed=False, vantage='reached', los_clear=True, grid=g, cfg=CFG,
        heard_near=True, height_class='elevated')
    assert ok_e and why_e == 'acoustic_only_occluded'


def test_next_home_waypoints_in_window_blocked_by_unknown_follows_breadcrumbs():
    """Regression for 2026-12-01 park homing failure (`survey_20261201_233749_bfa5`):
    `home = (47.0, 1.0)` lies inside the `56x50 m` rolling costmap window, YET the direct diagonal
    from `(31.0, -12.5)` to `(47.0, 1.0)` (and `home` itself) is `-1` unknown while an L-shaped
    corridor up to `y = 9.0` and east to `x = 47.0` is mapped (`cost = 0`).
    1) `next_home_waypoints` must NOT early-return `[(47.0, 1.0)]` only!
    2) Staging step-by-step with `GridPlanner(allow_unknown=True)` + `path_unknown_run_m <= 1.2 m`
       (revealing a 4.8 m LiDAR disc at each reached waypoint) brings the rover all the way back
       within `< 1.0 m` of `home` without ever crossing `> 1.2 m` of `-1` void!"""
    n_x, n_y = int(56.0 / 0.2), int(50.0 / 0.2)
    g = sp.Grid(3.0, -37.0, 0.2, np.full((n_y, n_x), -1, dtype=np.int16))
    yy, xx = np.mgrid[0:g.height, 0:g.width]
    X = g.origin_x + (xx + 0.5) * g.resolution
    Y = g.origin_y + (yy + 0.5) * g.resolution

    # Mapped L-shaped corridor: north corridor x in [29, 34], y in [-15, 11]; east corridor x in [29, 49], y in [7, 11]
    g.data[(X >= 29.0) & (X <= 34.0) & (Y >= -15.0) & (Y <= 11.0)] = 0
    g.data[(X >= 29.0) & (X <= 49.0) & (Y >= 7.0) & (Y <= 11.0)] = 0

    home = (47.0, 1.0)
    rx, ry = 31.0, -12.5
    breadcrumbs = [
        (47.0, 1.0), (45.0, 4.0), (42.8, 8.7), (38.2, 8.8),
        (33.1, 8.5), (32.2, 2.0), (32.0, -5.0), (31.5, -9.5),
    ]
    cfg = dict(CFG, max_unknown_path_m=1.2)

    # Stage 0 check: direct path to home cuts across >10 m of `-1` cells
    pl0 = sp.GridPlanner(g, cfg['clearance_m'], cfg['lethal_cost'], allow_unknown=True)
    _, pts_direct = pl0.plan_path((rx, ry), home)
    assert pts_direct is not None and sp.path_unknown_run_m(pts_direct, g) > 8.0

    cands0 = sp.next_home_waypoints((rx, ry), home, breadcrumbs, g, cfg)
    assert len(cands0) > 1, 'must include breadcrumbs & staging points even when home is inside costmap!'

    failed = []
    for _stage in range(12):
        if math.hypot(rx - home[0], ry - home[1]) <= 1.0:
            break
        pl = sp.GridPlanner(g, cfg['clearance_m'], cfg['lethal_cost'], allow_unknown=True)
        cands = sp.next_home_waypoints((rx, ry), home, breadcrumbs, g, cfg, failed=failed)
        chosen = None
        for cand in cands[:12]:
            L, pts = pl.plan_path((rx, ry), cand)
            if L is None:
                continue
            if sp.path_crosses_lethal(pts, g, cfg['lethal_cost']):
                continue
            if sp.path_unknown_run_m(pts, g) > 1.2:
                continue
            chosen = cand
            break
        assert chosen is not None, f'no valid safe home stage from ({rx:.2f}, {ry:.2f}); cands={cands[:6]}'
        rx, ry = chosen
        # Simulate 4.8 m 3D LiDAR clearing ground as the rover reaches `(rx, ry)`
        g.data[(X - rx) ** 2 + (Y - ry) ** 2 <= 4.8 ** 2] = 0

    assert math.hypot(rx - home[0], ry - home[1]) <= 1.0, f'ended at ({rx:.2f}, {ry:.2f}) instead of {home}'


# ------------------------------------------------------------------ resuming a frontier after a listening stop
def test_resume_first_keeps_the_frontier_it_was_driving_to():
    # robot half way across the map toward (30, 0); after its listening stop a frontier the other way scores best
    cands = [(0.0, 12.0, 'frontier'), (29.6, 0.5, 'frontier'), (20.0, -6.0, 'coverage')]
    out = sp.resume_first(cands, (15.0, 0.0), (30.0, 0.0))
    assert out[0] == (29.6, 0.5, 'frontier')
    assert sorted(out) == sorted(cands)


def test_resume_first_takes_a_frontier_that_opened_beside_the_route():
    cands = [(17.0, 2.0, 'frontier'), (29.6, 0.5, 'frontier')]
    assert sp.resume_first(cands, (15.0, 0.0), (30.0, 0.0))[0] == (17.0, 2.0, 'frontier')


def test_resume_first_without_the_old_frontier_changes_nothing():
    cands = [(0.0, 12.0, 'frontier'), (20.0, -6.0, 'coverage')]
    assert sp.resume_first(cands, (15.0, 0.0), (30.0, 0.0)) == cands
    assert sp.resume_first(cands, (15.0, 0.0), None) == cands
    # a coverage goal near the old frontier is not the frontier
    cov = [(0.0, 12.0, 'frontier'), (30.0, 0.5, 'coverage')]
    assert sp.resume_first(cov, (15.0, 0.0), (30.0, 0.0)) == cov


# ------------------------------------------------------------------ failed goals: growing cooldown, then dropped
def test_failure_book_backs_off_and_drops_a_place_that_keeps_failing():
    import math as _m
    fb = sp.FailureBook(base_sec=90.0, factor=3.0, max_attempts=3, radius=1.5, block_radius=1.0)
    hill = (33.25, 8.85)
    assert fb.mark(hill, 100.0) == 90.0
    assert fb.blocked(hill, 150.0) and not fb.blocked(hill, 191.0)
    # neighbouring frontiers refused in the same planning round count once
    assert fb.mark((32.45, 8.95), 101.0) == 90.0
    assert fb.mark((33.95, 9.75), 101.5) == 90.0
    # the same hilltop fails again later: 270 s, then dropped for good
    assert fb.mark((32.75, 8.25), 300.0) == 270.0
    assert fb.retryable(301.0)
    assert _m.isinf(fb.mark(hill, 700.0))
    assert fb.blocked(hill, 1e6)
    # a reset (nothing else left) gives cooling-down goals another try, but not dropped places
    far = (46.5, 0.3)
    fb.mark(far, 710.0)
    fb.reset()
    assert not fb.blocked(far, 711.0) and fb.blocked(hill, 711.0)
    assert not fb.retryable(711.0)
    # a different place starts from the base cooldown
    assert fb.mark((20.0, -10.0), 720.0) == 90.0


def test_frontier_candidates_splits_360_open_ring_and_skips_close_speckle():
    """Regression for 2026-12-06 hill startup early exit (`survey_20261206_232054_2a22`):
    At the open hill trailhead `(43.0, -13.0, yaw=-3.0)`, the 3.8 m 3D lidar disc forms ONE 165-cell
    360-deg frontier ring whose geometric centroid sits right on top of the robot, and a single unknown
    speckle at `(42.68, -11.77)` (`dist = 1.27 m < frontier_min_dist_m = 1.5 m`) won `best_pt` and threw
    away the entire ring, ending the mission in 4.0 s (`result: area covered`).
    Sub-clustering the ring and filtering cells before picking `best_pt` must offer directional frontiers
    around the ring and pick the west road ahead (`x < 40.5`)."""
    area = [-39.0, 48.0, -16.5, 16.5]
    res = 0.15
    g = sp.Grid(-6.90, -35.85, res, np.full((306, 666), -1, dtype=np.int16))
    yy, xx = np.mgrid[0:g.height, 0:g.width]
    X = g.origin_x + (xx + 0.5) * res
    Y = g.origin_y + (yy + 0.5) * res
    rx, ry, yaw = 43.0, -13.0, -3.0
    g.data[(X - rx) ** 2 + (Y - ry) ** 2 <= 3.8 ** 2] = 0
    # Steep south embankment beyond y = -15.6 and inner unknown speckle 1.27 m from robot
    g.data[(Y <= -15.6) & ((X - rx) ** 2 + (Y - ry) ** 2 <= 4.2 ** 2)] = 100
    scx, scy = g.cell(42.68, -11.77)
    g.data[scy, scx] = -1

    cfg = dict(CFG, frontier_min_dist_m=1.5, frontier_split_m=3.0, frontier_min_unheard_m2=4.0,
               frontier_heading_penalty_m=3.5, cover_radius_m=7.0)
    cov = sp.CoverageMap(area, 0.5)
    cov.update(g, cfg['lethal_cost'])
    cov.mark_heard((rx, ry), cfg['cover_radius_m'])

    cands = sp.frontier_candidates((rx, ry), yaw, area, g, [], cfg, coverage=cov, useful_radius=cfg['cover_radius_m'])
    assert len(cands) >= 3, f'expected multiple directional frontiers around open ring, got {cands}'
    best_xy = cands[0][1]
    assert best_xy[0] < 40.5 and abs(best_xy[1] - ry) < 2.5, f'expected west road frontier first, got {best_xy}'


def test_next_home_waypoints_retraces_switchback_hairpin_when_cliff_blocks_shortcut():
    """On a switchback mountain (`hill`), finishing on the upper east ridge `(25, 12)` above `home = (43, -13)`
    has `d_home = 30.8 m`, while a lethal cliff (`y in [-4, 4]`) blocks every straight-line shortcut and driving
    west around the hairpin (`x = -35`) temporarily increases Euclidean distance to ~80 m.
    Chronological trail-retrace breadcrumbs in `next_home_waypoints` must walk monotonically back around the
    hairpin to `home` without ever crossing the cliff."""
    g = sp.Grid(-45.0, -22.0, 0.25, np.full((176, 388), -1, dtype=np.int16))
    yy, xx = np.mgrid[0:g.height, 0:g.width]
    X = g.origin_x + (xx + 0.5) * g.resolution
    Y = g.origin_y + (yy + 0.5) * g.resolution

    # Lower road (y in [-15, -10]), west hairpin (x in [-37, -32]), upper road (y in [9, 14]), lethal cliff between
    g.data[(X >= -37.0) & (X <= 46.0) & (Y >= -15.0) & (Y <= -10.0)] = 0
    g.data[(X >= -37.0) & (X <= -32.0) & (Y >= -15.0) & (Y <= 14.0)] = 0
    g.data[(X >= -37.0) & (X <= 30.0) & (Y >= 9.0) & (Y <= 14.0)] = 0
    g.data[(X >= -31.5) & (X <= 46.0) & (Y >= -9.5) & (Y <= 8.5)] = 100

    home = (43.0, -13.0)
    breadcrumbs = [
        (43.0, -13.0), (28.0, -12.5), (12.0, -12.5), (-5.0, -12.5), (-22.0, -12.5),
        (-34.5, -11.5), (-34.5, 0.0), (-34.5, 11.5),
        (-20.0, 11.5), (-4.0, 11.5), (11.0, 11.5), (25.0, 11.5),
    ]
    rx, ry = 25.0, 11.5
    cfg = dict(CFG, max_unknown_path_m=1.2)
    failed = []
    pl = sp.GridPlanner(g, cfg['clearance_m'], cfg['lethal_cost'], allow_unknown=True)

    for _stage in range(20):
        if math.hypot(rx - home[0], ry - home[1]) <= 1.0:
            break
        cands = sp.next_home_waypoints((rx, ry), home, breadcrumbs, g, cfg, failed=failed)
        chosen = None
        for cand in cands[:14]:
            L, pts = pl.plan_path((rx, ry), cand)
            if L is None or sp.path_crosses_lethal(pts, g, cfg['lethal_cost']) or sp.path_unknown_run_m(pts, g) > 1.2:
                continue
            chosen = cand
            break
        assert chosen is not None, f'switchback homing stuck at ({rx:.2f}, {ry:.2f}); cands={cands[:8]}'
        rx, ry = chosen

    assert math.hypot(rx - home[0], ry - home[1]) <= 1.0, f'ended at ({rx:.2f}, {ry:.2f}) instead of {home}'


def test_unstick_escape_plan_backs_clear_when_front_bumper_is_against_tree():
    """Regression for 2026-12-07 forest run (`survey_20261207_024102_79b2`):
    Stopped at `(44.00, -0.50, yaw=-1.131)` with a tree cluster right in front (`(44.15..44.45, -0.55..-0.95)`)
    and open `cost = 0` ground behind (`NNW`), Nav2's `BackUp` aborted at `cycle_count = 0` because the front-left
    corner touched a lethal cell. `unstick_escape_plan` checks only the leading bumper, rejects forward motion,
    and chooses a 0.45 m reverse escape into `cost = 0` open ground (while refusing to back out of the geofence
    or into unknown/lethal obstacles behind)."""
    g = sp.Grid(40.0, -5.0, 0.10, np.zeros((100, 100), dtype=np.int16))
    yy, xx = np.mgrid[0:g.height, 0:g.width]
    X = g.origin_x + (xx + 0.5) * g.resolution
    Y = g.origin_y + (yy + 0.5) * g.resolution
    # Tree cluster right off the front-left bumper at (44.00, -0.50, yaw=-1.131)
    g.data[((X - 44.25) ** 2 + (Y - (-0.65)) ** 2) <= 0.22 ** 2] = 100
    g.data[(((X - 44.25) ** 2 + (Y - (-0.65)) ** 2) > 0.22 ** 2)
           & (((X - 44.25) ** 2 + (Y - (-0.65)) ** 2) <= 0.35 ** 2)] = 55

    pose = (44.00, -0.50, 2.76, -1.131)
    area = [18.0, 48.5, -15.0, 15.0]
    plan = sp.unstick_escape_plan(pose, g, area=area, target_xy=(42.96, 0.88))
    assert plan is not None and plan['vx'] < 0.0 and plan['dist_m'] >= 0.40
    assert g.cost(*plan['end_xy']) == 0

    # If a second tree ALSO blocks directly behind while forward is blocked, returns None instead of colliding
    g_boxed = sp.Grid(g.origin_x, g.origin_y, g.resolution, g.data.copy())
    g_boxed.data[((X - 43.80) ** 2 + (Y - (-0.15)) ** 2) <= 0.30 ** 2] = 100
    assert sp.unstick_escape_plan(pose, g_boxed, area=area) is None


# ----------------------------------------------- H12 frontier oscillation & stall tracker regressions
def test_h12_select_best_reachable_never_picks_far_foothill_over_near_and_commits():
    """Regression for hill run H12 (119 alternations between two 45 m foothill frontiers):
    Foothill frontiers carry a fixed steep-approach path penalty (+6 m). Previously `fast_accept`
    returned the first candidate with `L <= 1.25 * straight + 0.8` without comparing candidates, so
    from nearby the close frontier failed the ratio and the 45 m frontier behind the rover passed!
    With lower-bound `select_best_reachable` + `explore_goal_extra_cost` commitment hysteresis, the
    rover drives monotonically to its committed frontier across 8 m listening stops with 0 flips."""
    west = (-10.1, -7.4, 'frontier')
    east = (34.9, -7.1, 'frontier')
    cfg = dict(CFG, frontier_resume_radius_m=2.0, frontier_switch_ratio=0.5, frontier_commit_bonus_m=3.0)

    # Fixed +6.0 m foothill approach penalty on both frontiers (reproduces H12's exact geometry)
    def plan_from(robot_xy):
        calls = []

        def _plan(x, y):
            calls.append((x, y))
            return math.hypot(x - robot_xy[0], y - robot_xy[1]) + 6.0

        return _plan, calls

    # 1) Robot at (4.6, -12.7): west is 15.6 m away (L=21.6), east is 30.8 m away (L=36.8).
    #    Old ratio check: west 21.6 > 1.25*15.6+0.8=20.3 (FAIL), east 36.8 <= 1.25*30.8+0.8=39.3 (ACCEPT!).
    #    New lower-bound select_best_reachable MUST pick west in BOTH orderings, and early-accept in 1 RPC when rank 0!
    p_fn, calls = plan_from((4.6, -12.7))
    goal, L = sp.select_best_reachable([west, east], p_fn, robot_xy=(4.6, -12.7), fast_accept=True, max_checks=4)
    assert goal == west and L == pytest.approx(math.hypot(-10.1 - 4.6, -7.4 + 12.7) + 6.0)
    assert len(calls) == 1, 'rank 0 already beats lower bound of east (21.6 <= 30.2), so only 1 RPC needed'

    p_fn2, calls2 = plan_from((4.6, -12.7))
    goal2, _ = sp.select_best_reachable([east, west], p_fn2, robot_xy=(4.6, -12.7), fast_accept=True, max_checks=4)
    assert goal2 == west and len(calls2) == 2, 'must NOT early-accept far east when close west has lower bound 15.0'

    # 2) Simulate multi-stop drive from (12, -13) west toward `west = (-10.1, -7.4)` with 8 m LISTEN stops:
    #    even if `east` temporarily has a slightly lower raw path cost near the midpoint, goal commitment
    #    hysteresis keeps driving monotonically to `west` with ZERO alternations!
    rx, ry = 12.0, -13.0
    committed = None
    choices = []
    for _step in range(4):
        cands = [east, west]  # deliberately put opposite frontier first to test resume + hysteresis!
        resumed = committed is not None
        if resumed:
            cands = sp.resume_first(cands, (rx, ry), committed,
                                    cfg['frontier_resume_radius_m'], cfg['frontier_switch_ratio'])
        extra = (lambda c, rank, _com=committed, _res=resumed, _xy=(rx, ry):
                 sp.explore_goal_extra_cost(c, rank, _com, _xy, cfg, resumed=_res))
        p_fn_s, _ = plan_from((rx, ry))
        chosen, _ = sp.select_best_reachable(cands, p_fn_s, robot_xy=(rx, ry), extra_cost=extra,
                                             fast_accept=True, max_checks=4)
        assert chosen == west
        choices.append(chosen)
        committed = (chosen[0], chosen[1])
        # Drive 8 m toward `west`
        d = math.hypot(west[0] - rx, west[1] - ry)
        step_m = min(8.0, d)
        rx += (west[0] - rx) * step_m / max(d, 1e-6)
        ry += (west[1] - ry) * step_m / max(d, 1e-6)
        if math.hypot(west[0] - rx, west[1] - ry) <= 1.0:
            break
    assert all(c == west for c in choices) and math.hypot(west[0] - rx, west[1] - ry) <= 1.0


def test_frontier_stall_tracker_cools_down_no_gain_foothill_and_allows_transit():
    """H12 no-gain stall tracker:
    1) Legitimate multi-leg transit across already-mapped road toward a distant switchback frontier
       (each LISTEN leg advancing >= 2 m without switching) is NEVER penalized.
    2) Repeatedly approaching a foothill dead-end without adding mapped or heard area penalizes it on
       visit 1 and cools it down on visit 2, causing `frontier_candidates` to pivot cleanly onto the
       switchback road.
    3) Bouncing back to a previously left region with no gain is caught immediately; real gain resets."""
    tr = sp.FrontierStallTracker(region_radius=4.0, min_gain_m2=2.0, arrive_radius=3.5,
                                 progress_min_m=2.0, penalty_per_stall_m=8.0, max_stalls=2, cooldown_sec=180.0)
    switchback = (-22.0, -12.5)
    foothill = (3.0, -7.2)

    # 1) 4 consecutive mid-transit LISTEN legs (8 m each) across mapped ground toward switchback -> 0 stalls!
    x = 20.0
    for k in range(4):
        x_next = x - 8.0
        stalled, cooled = tr.record_attempt(switchback, (x, -12.5), (x_next, -12.5),
                                            'LISTEN', delta_mapped_m2=0.0, delta_heard_m2=0.0, now=10.0 * k)
        assert not stalled and not cooled
        assert tr.penalty(switchback, 10.0 * k) == 0.0
        x = x_next

    # 2) Arriving at foothill dead-end twice with < 2 m2 gain -> stall 1 adds +8 m, stall 2 cools it down!
    st1, cool1 = tr.record_attempt(foothill, (3.0, -11.5), (3.0, -8.5), 'HANDOFF', 0.4, 0.0, now=100.0)
    assert st1 and not cool1 and tr.penalty(foothill, 101.0) == pytest.approx(8.0)
    st2, cool2 = tr.record_attempt((3.2, -7.0), (3.0, -11.5), (3.1, -8.2), 'SUCCEEDED', 0.2, 0.0, now=120.0)
    assert st2 and cool2 and tr.is_cooled_down(foothill, 125.0)
    assert tr.retryable(125.0) and not tr.is_cooled_down(foothill, 305.0)

    # Verify frontier_candidates skips the cooled-down foothill and picks the open switchback frontier!
    g = sp.Grid(-26.0, -16.0, 0.2, np.full((80, 180), -1, dtype=np.int16))
    yy, xx = np.mgrid[0:g.height, 0:g.width]
    X = g.origin_x + (xx + 0.5) * g.resolution
    Y = g.origin_y + (yy + 0.5) * g.resolution
    # Mapped road along y in [-14, -10] from x=-12 to +6, plus foothill pocket north to y=-7 around x=3
    g.data[(X >= -12.0) & (X <= 6.0) & (Y >= -14.0) & (Y <= -10.0)] = 0
    g.data[(X >= 1.5) & (X <= 4.5) & (Y >= -10.5) & (Y <= -7.0)] = 0
    # Block north wall elsewhere so only the foothill at (3, -7) and west switchback at (-12, -12) are frontiers
    g.data[(X >= -12.0) & (X <= 1.4) & (Y >= -10.2) & (Y <= -9.6)] = 100
    g.data[(X >= 4.6) & (X <= 6.5) & (Y >= -14.5) & (Y <= -9.6)] = 100
    g.data[(X >= -12.5) & (X <= 6.5) & (Y >= -14.5) & (Y <= -13.8)] = 100
    area = [-25.0, 9.0, -15.5, -1.0]
    cfg = dict(CFG, frontier_min_dist_m=1.5, frontier_split_m=4.0, frontier_heading_penalty_m=1.0)
    # Without stall_tracker, robot at (2, -11) sees the closer foothill frontier first
    raw = sp.frontier_candidates((2.0, -11.0), math.pi / 2, area, g, [], cfg)
    assert raw and any(abs(xy[0] - 3.0) < 2.5 and xy[1] > -8.5 for _, xy, _ in raw)
    # With stall_tracker cooling down the foothill, frontier_candidates pivots cleanly to the west switchback!
    pivoted = sp.frontier_candidates((2.0, -11.0), math.pi / 2, area, g, [], cfg, stall_tracker=tr, now=130.0)
    assert pivoted and all(xy[0] < -5.0 for _, xy, _ in pivoted)

    # 3) Real gain resets stalls; bounce-back with no gain increments stalls immediately
    tr2 = sp.FrontierStallTracker(max_stalls=2)
    reg_a, reg_b = (-10.0, -7.0), (35.0, -7.0)
    assert tr2.record_attempt(reg_a, (10.0, -12.0), (2.0, -12.0), 'LISTEN', 0.0, 0.0, now=10.0) == (False, False)
    assert tr2.record_attempt(reg_b, (2.0, -12.0), (10.0, -12.0), 'LISTEN', 0.0, 0.0, now=20.0) == (False, False)
    # Bouncing back to reg_a with zero gain -> immediately flagged!
    assert tr2.record_attempt(reg_a, (10.0, -12.0), (2.0, -12.0), 'LISTEN', 0.0, 0.0, now=30.0) == (True, False)
    assert tr2.penalty(reg_a, 31.0) == pytest.approx(8.0)
    # Real gain clears the streak
    assert tr2.record_attempt(reg_a, (2.0, -12.0), (-8.0, -8.0), 'HANDOFF', 15.0, 4.0, now=40.0) == (False, False)
    assert tr2.penalty(reg_a, 41.0) == 0.0


# ----------------------------------------------- F16 postponed photo drop & homing priority regressions
def test_f16_pending_photo_book_never_drops_frog_across_failed_retries_or_aborts():
    """Regression for forest run F16 (`survey_20261211_113540_7e9b`):
    A bush frog was located 0.08 m from truth, deferred (attempt 1), retried mid-mission (attempt 2,
    viewpoint unreachable after geofence trip), and previously disappeared from `pending_photos`
    while staying masked in `known` so `finish_pending_photos` lost the 6th frog!
    `PendingPhotoBook` MUST keep the frog pending across any number of failed retries and aborts so
    it is guaranteed to be recorded by ear at mission end."""
    class _FakeTracker:
        def __init__(self, pos):
            self._tri = {
                'pos': list(pos), 'inliers': 9, 'n_obs': 12, 'n_origins': 3,
                'rays_per_place': [3, 3, 3], 'level_sd_db': 0.9, 'baseline_m': 2.8,
                'parallax_deg': 26.0, 'rms_deg': 0.4, 'uncertainty_m': 0.12, 'source_level_db': -1.0,
            }

        def triangulate(self):
            return self._tri

    book = sp.PendingPhotoBook()
    known = []
    trk = _FakeTracker([32.19, 11.31, 3.27])

    # Attempt 1: initial deferral after hunt
    e1 = book.defer(trk, steps=3, hunt_s=40.0, now=13012.4, pose_xy=(35.0, 9.0), known=known)
    assert e1['attempts'] == 1
    assert len(book.entries) == 1 and book.entries[0] is e1
    assert len(known) == 1 and known[0] is e1['known']

    # Attempt 2 (exact F16 failure sequence!): unmask for attempt -> viewpoint fails -> re-defer!
    book.unmask(e1, known)
    assert len(known) == 0
    assert len(book.entries) == 1  # stays tracked even while attempt is in progress!
    e2 = book.defer(trk, steps=3, hunt_s=40.0, now=13226.6, pose_xy=(44.06, 14.68), known=known, entry=e1)
    assert e2 is e1 and e1['attempts'] == 2
    assert len(book.entries) == 1 and book.entries[0] is e1, 'F16 bug: re-deferral dropped entry!'
    assert len(known) == 1 and known[0] is e1['known']

    # Even if a caller had released `entry` first (as the old visit_pending did) and then re-deferred:
    book.release(e1, known)
    assert len(book.entries) == 0
    book.defer(trk, steps=3, hunt_s=40.0, now=13300.0, pose_xy=(40.0, 12.0), known=known, entry=e1)
    assert len(book.entries) == 1 and book.entries[0] is e1
    assert len(known) == 1 and known[0] is e1['known']

    # Mid-attempt abort (e.g. MissionAbort during reach_viewpoint): ensure_masked preserves it for abort flush
    book.unmask(e1, known)
    book.ensure_masked(e1, known)
    assert len(book.entries) == 1 and len(known) == 1

    # End-of-mission ear-only flush: should_accept_record MUST accept complete acoustic fix when vantage not reached
    g = world(size=20.0, origin=(22.0, 2.0))
    ok, reason = sp.should_accept_record(
        trk.triangulate(), visually_confirmed=False,
        vantage='not reached (no viewpoint within 4.0 m reachable)', los_clear=False,
        grid=g, cfg=CFG, heard_near=None, height_class='ground')
    assert ok is True and reason == 'acoustic_only_occluded'


def test_select_best_reachable_first_reachable_respects_homing_priority_order():
    """Return-home staging orders candidates by priority (direct home -> farthest progressive breadcrumb
    -> near breadcrumb -> retrace). `first_reachable=True` must pick direct home or the farthest
    progressive breadcrumb instead of letting a 1.8 m nearby breadcrumb win by shortest path length."""
    home = (47.0, 1.0)
    far_bc = (42.8, 8.7)
    near_bc = (32.0, -11.0)
    robot = (31.0, -12.5)
    cands = [home, far_bc, near_bc]

    # Case 1: home itself is reachable (L=24 m) while near_bc is only 1.8 m away
    def plan_all(x, y):
        return math.hypot(x - robot[0], y - robot[1])

    # Without first_reachable, shortest-path selection hijacks homing to near_bc (1.8 m)!
    short_goal, _ = sp.select_best_reachable(cands, plan_all, max_checks=14, first_reachable=False)
    assert short_goal == near_bc
    # With first_reachable=True, direct home wins immediately!
    home_goal, _ = sp.select_best_reachable(cands, plan_all, max_checks=14, first_reachable=True)
    assert home_goal == home

    # Case 2: home blocked by unknown (-1) -> picks farthest progressive breadcrumb (42.8, 8.7), NOT near_bc!
    def plan_no_home(x, y):
        return None if (x, y) == home else math.hypot(x - robot[0], y - robot[1])

    stage_goal, _ = sp.select_best_reachable(cands, plan_no_home, max_checks=14, first_reachable=True)
    assert stage_goal == far_bc
