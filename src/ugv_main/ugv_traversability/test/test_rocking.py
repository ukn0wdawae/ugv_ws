"""Speed on uneven ground: slow over the trail edge, free everywhere else (pure numpy, no ROS needed).

Run:  python3 -m pytest -q src/ugv_main/ugv_traversability/test
"""
import os
import sys

import numpy as np
import pytest
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from ugv_traversability.features import TraversabilityParams, compute_traversability  # noqa: E402
from ugv_traversability.rocking import RockingParams, drive_ahead, govern, rocking_speed_limit  # noqa: E402

RES, N = 0.05, 170
ORIGIN = (-0.5 * N * RES, -0.5 * N * RES)
P = RockingParams()
_c = ORIGIN[0] + RES * (np.arange(N) + 0.5)
X, Y = np.meshgrid(_c, _c)
HERE = os.path.dirname(os.path.abspath(__file__))


def edge(d):
    """The trail edge of the forest world: 10 cm down, spread over 0.5 m, starting at d = 0."""
    return -0.10 * np.clip(d / 0.5, 0.0, 1.0)


def limit(h, vx=0.65, wz=0.0, pose=(0.0, 0.0, 0.0)):
    return rocking_speed_limit(h, ORIGIN, RES, pose, vx, wz, P)


def test_trail_edge_costs_nothing_but_is_crossed_slowly():
    """Regression (2026-12-10 forest runs): the edge is drivable, the map is green there, and the rover took it at 0.65 m/s:
    the nose tipped 18-20 deg and slammed back (50 deg/s)."""
    cost = compute_traversability(edge(X), TraversabilityParams())['cost']
    assert np.nanmax(cost[10:-10, 10:-10]) < 50                                     # still drivable: no wall on the map
    for h in (edge(X), edge(X)[:, ::-1]):                                           # down to the forest floor, up to the trail
        shift = 0.0 if h[0, 0] == 0.0 else -0.5
        at = [limit(h, pose=(shift - d, 0.0, 0.0)) for d in (1.5, 0.3, 0.1, 0.0)]
        assert at[0] == P.max_speed and max(at[1:]) < 0.25, at


def test_rover_can_slow_down_in_time():
    """Driving towards the edge with every command 0.35 s late and 1 m/s^2 braking, it arrives slowly."""
    x, v, dt, queue = -2.0, P.max_speed, 0.05, [P.max_speed] * 7
    while x < -0.19:                                                                # front wheels reach the edge
        queue.append(limit(edge(X), pose=(x, 0.0, 0.0)))
        v = max(queue.pop(0), v - 1.0 * dt)
        x += v * dt
    assert v < 0.30


def test_even_ground_is_free():
    assert limit(np.zeros_like(X)) == P.max_speed
    for wz in (0.0, 0.6, 1.5):                                                      # a turn on a slope is not uneven ground
        assert limit(np.tan(np.radians(15.0)) * X, 0.6, wz) == P.max_speed
    rng = np.random.default_rng(3)
    assert limit(rng.normal(0.0, 0.001, X.shape)) > 0.5                             # map noise
    assert limit(np.full_like(X, np.nan)) == P.max_speed                            # unmeasured: the planner decides


def test_the_driven_arc_decides():
    """Regression (run curb4): the plan ran clear of the edge, the rover cut over it on the way back to the plan."""
    beside = edge(Y - 0.35)                                                         # edge along the way, 0.35 m to the left
    assert limit(beside) == P.max_speed
    assert limit(beside, 0.6, 1.5) < 0.35
    assert limit(beside, 0.6, -1.5) == P.max_speed


def test_unwinding_turn_is_covered():
    """The commanded turn misses the edge, but the controller straightens out again and then drives over it."""
    assert limit(edge(X - 0.4), 0.6, 1.8) < 0.35


def test_no_forward_command_means_minimum():
    assert limit(np.zeros_like(X), 0.0, 1.0) == P.min_speed
    assert limit(np.zeros_like(X), -0.15, 0.0) == P.min_speed


def test_drive_ahead_is_the_arc():
    s, xy, yaw = drive_ahead((1.0, 2.0, np.pi / 2), 2.0, 1.2)
    i = int(np.argmin(np.abs(s)))
    assert np.allclose(xy[i], (1.0, 2.0)) and np.allclose(xy[0], (1.0, 2.0 - 0.45), atol=1e-6)
    assert yaw[-1] == pytest.approx(np.pi)                                          # ends after 90 deg
    j = int(np.argmin(np.abs(s - 0.75)))
    assert np.allclose(xy[j], (1.0 - 0.5 * (1 - np.cos(1.5)), 2.0 + 0.5 * np.sin(1.5)), atol=2e-3)


def test_governor_keeps_the_arc_and_the_turn_on_the_spot():
    """Nav2's own /speed_limit also cut the turning speed: 50 s of wiggling on the spot next to the edge."""
    vx, wz = govern(0.60, 0.90, 0.20)
    assert (vx, wz) == (pytest.approx(0.20), pytest.approx(0.30))
    assert govern(0.0, 1.2, 0.18) == (0.0, 1.2)
    assert govern(-0.15, 0.4, 0.18) == (-0.15, 0.4)
    assert govern(0.60, 0.90, None) == (0.60, 0.90)


def test_limits_match_the_controller():
    load = lambda p: yaml.safe_load(open(os.path.join(HERE, p), encoding='utf-8'))  # noqa: E731
    trav = load('../config/traversability.yaml')
    trav = next(iter(trav.values()))['ros__parameters']
    dwb = load('../../ugv_coqui_behavior/config/nav2_survey_base.yaml')['controller_server']['ros__parameters']['FollowPath']
    assert trav['rocking_max_speed'] == dwb['max_vel_x']                            # else it slows even ground, or never
    assert trav['rocking_max_rate_dps'] > 0.0
    assert trav['rocking_min_speed'] >= -dwb['min_vel_x']                           # reversing is never scaled
