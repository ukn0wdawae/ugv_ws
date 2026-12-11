"""Speed for uneven but drivable ground (pure numpy, ROS-free).

The trail of the forest world sits ~10 cm above the forest floor, the drop spread over half a metre. No single step there
reaches step_critical and the slope stays far below slope_critical_deg, so the cost is ~0 and the rover drove over the edge
at full speed: the nose tipped 18-20 deg and slammed back (50 deg/s) within a second. A long even slope of the same angle is
harmless. What rocks the body is how fast the ground's inclination changes along the way, and the rate at which it rocks is
that change (deg/m) times the speed. So the speed is limited, and the cost map is left alone.
"""

from dataclasses import dataclass

import numpy as np


@dataclass
class RockingParams:
    max_rate_dps: float = 6.0      # deg/s the body may pitch or roll at, from the change the map shows (it smooths edges:
    #                                the real rate at a curb is several times that)
    min_speed: float = 0.18        # m/s, never slower than this: the wheels still have to climb the edge
    max_speed: float = 0.65        # m/s, the controller's own top speed; at or above it there is no limit
    lookahead: float = 1.00        # m of path ahead that is checked
    margin: float = 0.45           # m before the uneven spot by which the speed has to be reached: the front wheels are
    #                                0.19 m ahead of it and the command needs ~0.35 s (0.23 m) to take effect
    decel: float = 1.0             # m/s^2, gentle braking towards it (velocity_smoother allows 1.5)
    wheel_base: float = 0.17       # m, front to rear axle
    track: float = 0.175           # m, left to right wheels
    window: float = 0.20           # m over which the change of inclination is measured


_DS = 0.05


def drive_ahead(pose, curvature, length, behind=0.45):
    """(s, xy, yaw) every 5 cm along the arc the robot drives with that curvature (1/m), until it has turned by 90 deg,
    and straight back behind it."""
    s = np.arange(-round(behind / _DS), round(length / _DS) + 1) * _DS
    yaw = pose[2] + np.clip(curvature * np.maximum(s, 0.0), -0.5 * np.pi, 0.5 * np.pi)
    step = _DS * np.stack([np.cos(yaw), np.sin(yaw)], axis=1)
    xy = np.vstack([[0.0, 0.0], np.cumsum(0.5 * (step[1:] + step[:-1]), axis=0)])
    return s, np.asarray(pose[:2], dtype=float) + xy - xy[int(round(behind / _DS))], yaw


def sample_heights(h, origin, res, xy):
    """Bilinear heights at `xy`; NaN where less than 40 % of the weight is measured."""
    u = (xy[..., 0] - origin[0]) / res - 0.5
    v = (xy[..., 1] - origin[1]) / res - 0.5
    ix, iy = np.floor(u).astype(int), np.floor(v).astype(int)
    u, v = u - ix, v - iy
    total, weight = np.zeros(u.shape), np.zeros(u.shape)
    for dx, dy, w in ((0, 0, (1 - u) * (1 - v)), (1, 0, u * (1 - v)), (0, 1, (1 - u) * v), (1, 1, u * v)):
        jx, jy = ix + dx, iy + dy
        inside = (jx >= 0) & (jy >= 0) & (jx < h.shape[1]) & (jy < h.shape[0])
        z = np.where(inside, h[np.clip(jy, 0, h.shape[0] - 1), np.clip(jx, 0, h.shape[1] - 1)], np.nan)
        ok = np.isfinite(z)
        total += np.where(ok, z * w, 0.0)
        weight += np.where(ok, w, 0.0)
    return np.where(weight > 0.4, total / np.maximum(weight, 1e-9), np.nan)


def inclination_change(h, origin, res, s, xy, heading, p: RockingParams):
    """(s_mid, deg_per_m): how fast the tilt of the ground under the body changes along the path. The tilt is compared in
    fixed axes: relative to the heading, every turn on an even slope would look like uneven ground."""
    half = 0.5 * p.track
    forward = np.stack([np.cos(heading), np.sin(heading)], axis=1)
    normal = np.stack([-forward[:, 1], forward[:, 0]], axis=1)
    left, centre, right = (sample_heights(h, origin, res, xy + o * normal) for o in (half, 0.0, -half))
    tracks = np.stack([left, centre, right])
    known = np.isfinite(tracks).sum(axis=0)
    ground = np.where(known > 0, np.nansum(tracks, axis=0) / np.maximum(known, 1), np.nan)
    w = max(1, int(round(p.window / _DS)))

    def at(z, q):
        ok = np.isfinite(z)
        return np.interp(q, s[ok], z[ok], left=np.nan, right=np.nan) if ok.sum() >= 2 else np.full(len(q), np.nan)

    if len(s) <= w:
        return np.empty(0), np.empty(0)
    along = (at(ground, s + 0.5 * p.wheel_base) - at(ground, s - 0.5 * p.wheel_base)) / p.wheel_base
    # the body rests on three wheels a side: its roll follows the side's mean height, not one wheel
    across = (left - right) / p.track
    across = (at(across, s - 0.5 * p.wheel_base) + at(across, s) + at(across, s + 0.5 * p.wheel_base)) / 3.0
    across = np.where(np.isfinite(across), across, 0.0)              # one side unmeasured: judge by the pitch alone
    tilt = along[:, None] * forward + across[:, None] * normal       # rise per metre towards +x and +y
    tilt *= (np.arctan(np.hypot(*tilt.T)) / np.maximum(np.hypot(*tilt.T), 1e-9))[:, None]
    return 0.5 * (s[w:] + s[:-w]), np.degrees(np.hypot(*(tilt[w:] - tilt[:-w]).T)) / (w * _DS)


def limit_along(h, origin, res, s, xy, heading, p: RockingParams):
    """Highest speed (m/s) now at which the robot (at s = 0) can still slow down in time for every uneven spot on that way,
    and the largest tilt change found (deg/m). Unmeasured ground does not limit it: the planner decides on that."""
    s, change = inclination_change(h, origin, res, s, xy, heading, p)
    ok = np.isfinite(change) & (s >= -0.25) & (s <= p.lookahead)     # -0.25: until the rear wheels are over it as well
    if not ok.any():
        return p.max_speed, 0.0
    s, change = s[ok], change[ok]
    there = np.clip(p.max_rate_dps / np.maximum(change, 1e-6), p.min_speed, p.max_speed)
    now = np.sqrt(there ** 2 + 2.0 * p.decel * np.maximum(s - p.margin, 0.0))
    return float(min(now.min(), p.max_speed)), float(change.max())


def rocking_speed_limit(h, origin, res, pose, vx, wz, p: RockingParams):
    """Speed limit (m/s) for a robot at `pose` that is told to drive (vx, wz).

    The way checked is the one the command drives, not the global plan: next to the trail the rover was often 0.2-0.5 m off
    the plan and cut over the edge on its way back to it while the plan itself ran clear of it. The controller straightens
    out again after a turn, so the ways with half the turn and with none are checked as well."""
    if vx <= 0.0:
        return p.min_speed
    length = p.lookahead + 0.5 * (p.window + p.wheel_base)
    return min(limit_along(h, origin, res, *drive_ahead(pose, share * wz / max(vx, 0.05), length), p)[0]
               for share in (1.0, 0.5, 0.0))


def govern(vx, wz, limit):
    """(vx, wz) on the same arc with |vx| <= limit; `limit` None = none. Turning on the spot passes unchanged."""
    if limit is None or abs(vx) <= limit:
        return vx, wz
    k = limit / abs(vx)
    return vx * k, wz * k
