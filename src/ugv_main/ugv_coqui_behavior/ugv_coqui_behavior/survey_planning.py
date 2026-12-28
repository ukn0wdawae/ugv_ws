"""Decision logic for the Coqui survey, free of ROS so it can be tested offline (test/test_survey_planning.py).

Everything here works on a `Grid` (a Nav2 costmap / OccupancyGrid: 0..100 cost, -1 unknown) and on
what the robot itself has measured (its poses, its acoustic rays). Nothing reads simulation truth.

The node turns each candidate list into Nav2 `ComputePathToPose` requests and only drives (via
`NavigateToPose`) to a candidate the planner can actually reach, so these functions only have to
rank candidates; reachability is decided by Nav2 (or by `GridPlanner` in the offline tests).
"""
import collections
import heapq
import math
from dataclasses import dataclass

import numpy as np


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


# --------------------------------------------------------------------------------------------- grid
@dataclass
class Grid:
    """Row-major costmap: data[row=y][col=x], cost 0..100, -1 = unknown."""
    origin_x: float
    origin_y: float
    resolution: float
    data: np.ndarray  # (height, width) int16

    @classmethod
    def from_msg(cls, msg):
        d = np.asarray(msg.data, dtype=np.int16).reshape(msg.info.height, msg.info.width)
        return cls(msg.info.origin.position.x, msg.info.origin.position.y, msg.info.resolution, d)

    @property
    def width(self):
        return self.data.shape[1]

    @property
    def height(self):
        return self.data.shape[0]

    def cell(self, x, y):
        return int(math.floor((x - self.origin_x) / self.resolution)), \
            int(math.floor((y - self.origin_y) / self.resolution))

    def world(self, cx, cy):
        return (self.origin_x + (int(cx) + 0.5) * self.resolution,
                self.origin_y + (int(cy) + 0.5) * self.resolution)

    def inside(self, x, y):
        cx, cy = self.cell(x, y)
        return 0 <= cx < self.width and 0 <= cy < self.height

    def cost(self, x, y):
        """Cost at a point; -1 when unknown or outside the grid."""
        cx, cy = self.cell(x, y)
        if 0 <= cx < self.width and 0 <= cy < self.height:
            return int(self.data[cy, cx])
        return -1

    def max_cost_disc(self, x, y, radius):
        """Highest known cost inside a disc (-1 if every cell is unknown/outside)."""
        cx, cy = self.cell(x, y)
        r = max(0, int(math.ceil(radius / self.resolution)))
        x0, x1 = max(cx - r, 0), min(cx + r + 1, self.width)
        y0, y1 = max(cy - r, 0), min(cy + r + 1, self.height)
        if x0 >= x1 or y0 >= y1:
            return -1
        sub = self.data[y0:y1, x0:x1]
        yy, xx = np.mgrid[y0:y1, x0:x1]
        disc = (xx - cx) ** 2 + (yy - cy) ** 2 <= r * r
        vals = sub[disc]
        return int(vals.max()) if vals.size else -1

    def has_unknown_disc(self, x, y, radius):
        """True if any cell inside `radius` around (x, y) is unknown (< 0) or outside the grid."""
        cx, cy = self.cell(x, y)
        r = max(0, int(math.ceil(radius / self.resolution)))
        if cx - r < 0 or cy - r < 0 or cx + r >= self.width or cy + r >= self.height:
            return True
        x0, x1 = cx - r, cx + r + 1
        y0, y1 = cy - r, cy + r + 1
        sub = self.data[y0:y1, x0:x1]
        yy, xx = np.mgrid[y0:y1, x0:x1]
        disc = (xx - cx) ** 2 + (yy - cy) ** 2 <= r * r
        return bool(np.any(sub[disc] < 0))

    def is_free(self, x, y, clearance, lethal, allow_unknown=True):
        if not allow_unknown and self.cost(x, y) < 0:
            return False
        return self.max_cost_disc(x, y, clearance) < lethal

    def line_blocked(self, a, b, lethal, skip_start=0.0, skip_end=0.0):
        """True if a lethal cell lies on segment a->b (ignoring the first/last metres given)."""
        ax, ay = a
        bx, by = b
        L = math.hypot(bx - ax, by - ay)
        if L <= skip_start + skip_end:
            return False
        n = max(2, int(L / (self.resolution * 0.5)))
        for t in np.linspace(skip_start / L, 1.0 - skip_end / L, n):
            if self.cost(ax + t * (bx - ax), ay + t * (by - ay)) >= lethal:
                return True
        return False

    def nearest_free(self, x, y, clearance, lethal, max_search=1.5, step=None, allow_unknown=True):
        """Closest free point to (x, y) within max_search, spiralling out; None if none."""
        if self.is_free(x, y, clearance, lethal, allow_unknown=allow_unknown):
            return x, y
        step = step or max(self.resolution * 2, 0.1)
        r = step
        while r <= max_search + 1e-9:
            n = max(8, int(2 * math.pi * r / step))
            best = None
            for k in range(n):
                a = 2 * math.pi * k / n
                px, py = x + r * math.cos(a), y + r * math.sin(a)
                if self.is_free(px, py, clearance, lethal, allow_unknown=allow_unknown):
                    best = (px, py)
                    break
            if best:
                return best
            r += step
        return None


def apply_hazards(grid, hazards, val=100):
    """Return a copy of `grid` with persistent tactile hazard discs `[(x, y, radius), ...]` stamped to `val`.

    Survives local/global costmap clears so once the IMU physically detects a rollover/turn-stall
    lip at `(x, y)`, neither frontier selection, vantage selection, nor ComputePathToPose validation
    will drive back onto that same lip.
    """
    if grid is None or not hazards:
        return grid
    out = grid.data.copy()
    res = grid.resolution
    for hx, hy, hr in hazards:
        cx, cy = grid.cell(float(hx), float(hy))
        r = max(1, int(math.ceil(float(hr) / res)))
        x0, x1 = max(0, cx - r), min(grid.width, cx + r + 1)
        y0, y1 = max(0, cy - r), min(grid.height, cy + r + 1)
        if x0 >= x1 or y0 >= y1:
            continue
        yy, xx = np.mgrid[y0:y1, x0:x1]
        wx = grid.origin_x + (xx + 0.5) * res
        wy = grid.origin_y + (yy + 0.5) * res
        disc = (wx - float(hx)) ** 2 + (wy - float(hy)) ** 2 <= float(hr) ** 2
        sub = out[y0:y1, x0:x1]
        sub[disc] = np.maximum(sub[disc], int(val))
    return Grid(grid.origin_x, grid.origin_y, res, out)


class ElevationBook:
    """Sparse persistent ground-elevation memory (`0.5 m` cells in `map` frame).

    Remembers the low-percentile terrain height of every ground patch observed during the mission
    so `ground_z(frog_x, frog_y)` remains available even when a triangulated frog is > 4 m away
    (outside the 8x8 m local elevation window) on a previously scanned trail or hillside.
    """

    def __init__(self, resolution=0.50, alpha=0.35):
        self.res = float(resolution)
        self.alpha = float(alpha)
        self.cells = {}  # (ix, iy) -> float ground_z

    def update_points(self, xs, ys, zs):
        xs = np.asarray(xs, dtype=np.float64)
        ys = np.asarray(ys, dtype=np.float64)
        zs = np.asarray(zs, dtype=np.float64)
        ok = np.isfinite(xs) & np.isfinite(ys) & np.isfinite(zs)
        if not ok.any():
            return 0
        xs, ys, zs = xs[ok], ys[ok], zs[ok]
        ix = np.floor(xs / self.res).astype(np.int64)
        iy = np.floor(ys / self.res).astype(np.int64)
        keys = ((ix + (1 << 29)) << 31) | ((iy + (1 << 29)) & ((1 << 31) - 1))
        order = np.lexsort((zs, keys))
        keys_s = keys[order]
        zs_s = zs[order]
        ix_s = ix[order]
        iy_s = iy[order]
        uniq, starts, counts = np.unique(keys_s, return_index=True, return_counts=True)
        p20_idx = starts + ((counts - 1) * 20) // 100
        a = self.alpha
        cells = self.cells
        for cx, cy, z_obs in zip(ix_s[starts], iy_s[starts], zs_s[p20_idx]):
            cell_key = (int(cx), int(cy))
            prev = cells.get(cell_key)
            cells[cell_key] = float(z_obs) if prev is None else float((1.0 - a) * prev + a * float(z_obs))
        return int(len(uniq))

    def ground_z(self, x, y, radius=1.0):
        if not self.cells:
            return None
        fx, fy = float(x), float(y)
        r = float(radius)
        k = max(1, int(math.ceil(r / self.res)))
        cx = int(math.floor(fx / self.res))
        cy = int(math.floor(fy / self.res))
        r2 = r * r
        vals = []
        for dx in range(-k, k + 1):
            for dy in range(-k, k + 1):
                z = self.cells.get((cx + dx, cy + dy))
                if z is not None:
                    wx = (cx + dx + 0.5) * self.res
                    wy = (cy + dy + 0.5) * self.res
                    if (wx - fx) ** 2 + (wy - fy) ** 2 <= r2:
                        vals.append(z)
        return float(np.median(vals)) if vals else None


# --------------------------------------------------------------------------------------- loudness
# A call fades 20 dB per decade of distance, so how loud it is says roughly how far away the frog is. That is
# what tells two frogs on the same bearing apart, and what exposes a "fix" that is really two frogs' bearings
# crossing: the crossing point is metres from where their loudness puts them.
def source_level_db(loudness_db, range_m):
    """Loudness the caller would have 1 m away, if it is `range_m` from where `loudness_db` was heard."""
    return float(loudness_db) + 20.0 * math.log10(max(float(range_m), 0.35))


def implied_range_m(loudness_db, cfg):
    """Distance at which a nominal caller (cfg['loudness_ref_db'] at 1 m) would be this loud."""
    return 10.0 ** ((float(cfg.get('loudness_ref_db', 0.0)) - float(loudness_db)) / 20.0)


def call_is_near(loudness_db, cfg):
    """Tier 2: is this call loud enough (close enough) to interrupt exploration and hunt it?"""
    return implied_range_m(loudness_db, cfg) <= float(cfg.get('hunt_trigger_range_m', 12.0))


# ------------------------------------------------------------------------------------ known frogs
def bearing_points_at_known(robot_xy, bearing, known, radius, margin_deg=5.0, max_cone_deg=22.0,
                            loudness=None, cfg=None):
    """Does an acoustic bearing from robot_xy point at an already-recorded frog?
    Returns that frog (dict with 'pos') or None. A bearing is attributed to a known frog when it passes
    within `radius` of it (plus an angular margin for DOA noise, capped at `max_cone_deg` beyond 2.5 m
    so one recorded frog cannot blind a wide sector of the survey area).
    With `loudness` (dB) and `cfg` the call must also be about as loud as that frog would be from here: a
    frog behind a recorded one (or in front of it) is a different, fainter (or louder) call."""
    for fr in known:
        fx, fy = fr['pos'][0], fr['pos'][1]
        d = math.hypot(fx - robot_xy[0], fy - robot_xy[1])
        if d < 1e-3:
            return fr
        tol = math.atan2(radius, d) + math.radians(margin_deg)
        if d >= 2.5 and max_cone_deg is not None:
            tol = min(tol, math.radians(max_cone_deg))
        if abs(wrap(math.atan2(fy - robot_xy[1], fx - robot_xy[0]) - bearing)) > tol:
            continue
        if loudness is not None and cfg is not None:
            ref = fr.get('source_level_db')
            gate = float(cfg.get('loudness_spread_db', 5.0)) + 1.0
            if ref is None:
                ref, gate = float(cfg.get('loudness_ref_db', 0.0)), float(cfg.get('loudness_gate_db', 10.0))
            if abs(source_level_db(loudness, d) - float(ref)) > gate:
                continue
        return fr
    return None


def near_known(xy, known, radius):
    for fr in known:
        if math.hypot(fr['pos'][0] - xy[0], fr['pos'][1] - xy[1]) < radius:
            return fr
    return None


def in_frog_keepout(xy, known, keepout_m):
    """True if (x, y) is closer than `keepout_m` to any already-recorded frog."""
    if not known or keepout_m <= 0.0:
        return False
    return near_known(xy, known, keepout_m) is not None


def heard_from_here(bearings, robot_xy, est_xy, cfg, tol_deg=20.0):
    """Which of these bearings [(t, origin, dir, loudness)] are the frog believed to be at est_xy, heard from robot_xy:
    in its direction, and as loud as a frog that near. tol_deg allows for a fix that is a few tenths of a metre off."""
    v = (est_xy[0] - robot_xy[0], est_xy[1] - robot_xy[1])
    d = max(math.hypot(*v), 0.35)
    tol = math.radians(tol_deg) + math.atan2(0.3, d)
    out = []
    for o in bearings:
        if abs(wrap(math.atan2(float(o[2][1]), float(o[2][0])) - math.atan2(v[1], v[0]))) <= tol and \
                abs(source_level_db(o[3], d) - float(cfg.get('loudness_ref_db', 0.0))) <= float(cfg.get('loudness_gate_db', 10.0)):
            out.append(o)
    return out


def pan_error(robot_xy, robot_yaw, pan, est_xy):
    """How far (rad, signed) the camera's pan (+ = right) is from pointing at est_xy with the robot at robot_xy / robot_yaw."""
    want = -wrap(math.atan2(est_xy[1] - robot_xy[1], est_xy[0] - robot_xy[0]) - robot_yaw)
    return wrap(pan - want)


def classify_height(frog_z, ground_z, elevated_threshold):
    """'elevated' (perched on a trunk/branch) or 'ground', from the triangulated height above the
    ground the robot is standing on."""
    return 'elevated' if (frog_z - ground_z) >= elevated_threshold else 'ground'


def classify_frog_height(frog_z, frog_ground_z, robot_z, elevated_threshold):
    """3D-terrain-aware frog height classification ('elevated' vs 'ground').

    Uses the measured terrain height `frog_ground_z` at `(frog_x, frog_y)` whenever available so an
    elevated tree frog down a hillside (whose Z happens to match the upper ridge `robot_z`) is never
    mistaken for a ground frog. When `frog_ground_z` has not been observed yet (`None`), any large
    vertical offset `|frog_z - robot_z| >= elevated_threshold` (either perched above or down an
    unmapped slope below) conservatively selects the wider `'elevated'` standoff until staged closer.
    """
    thresh = float(elevated_threshold)
    fz = float(frog_z)
    if frog_ground_z is not None and math.isfinite(float(frog_ground_z)):
        return classify_height(fz, float(frog_ground_z), thresh)
    if abs(fz - float(robot_z)) >= thresh:
        return 'elevated'
    return 'ground'


# ------------------------------------------------------------------ coverage of the drivable ground
class CoverageMap:
    """The survey area as the robot knows it: a coarse grid (`res`, 0.5 m) in the map frame that remembers what the
    rolling costmap forgets.

      state  UNKNOWN until the costmap has seen the patch, then DRIVABLE (enough of it drivable) or BLOCKED (seen, and
             nothing drivable in it); the latest look wins
      heard  the robot listened standing within cover_radius_m of it, or drove past within moving_cover_radius_m

    There are no stations: the survey is done when every drivable patch the robot can reach has been heard. Patches it
    has not seen are no goal in themselves (frontiers lead the robot to see them), and patches it cannot reach are
    retried after a cooldown and then left out (`unreachable_until`)."""
    UNKNOWN, DRIVABLE, BLOCKED = 0, 1, 2

    def __init__(self, area, res=0.5):
        self.x0, self.x1, self.y0, self.y1 = (float(v) for v in area)
        self.res = float(res)
        self.nx = max(1, int(math.ceil((self.x1 - self.x0) / self.res)))
        self.ny = max(1, int(math.ceil((self.y1 - self.y0) / self.res)))
        self.state = np.zeros((self.ny, self.nx), np.int8)
        self.heard = np.zeros((self.ny, self.nx), bool)
        self.unreachable_until = np.full((self.ny, self.nx), -np.inf)
        self.X = self.x0 + (np.arange(self.nx) + 0.5)[None, :] * self.res * np.ones((self.ny, 1))
        self.Y = self.y0 + (np.arange(self.ny) + 0.5)[:, None] * self.res * np.ones((1, self.nx))

    def cell(self, x, y):
        return int(math.floor((x - self.x0) / self.res)), int(math.floor((y - self.y0) / self.res))

    def center(self, ix, iy):
        return self.x0 + (ix + 0.5) * self.res, self.y0 + (iy + 0.5) * self.res

    def update(self, grid, lethal, min_free_share=0.3, seen_share=0.8):
        """Fold one costmap snapshot in. A patch with at least `min_free_share` of its costmap cells known drivable
        (0 <= cost < lethal) is DRIVABLE; one at least `seen_share` known with less drivable than that is BLOCKED.
        Patches the costmap does not see (enough of) keep their state."""
        if grid is None:
            return
        res = grid.resolution
        c0 = max(0, int(math.ceil((self.x0 - grid.origin_x) / res - 0.5)))
        c1 = min(grid.width, int(math.floor((self.x1 - grid.origin_x) / res - 0.5)) + 1)
        r0 = max(0, int(math.ceil((self.y0 - grid.origin_y) / res - 0.5)))
        r1 = min(grid.height, int(math.floor((self.y1 - grid.origin_y) / res - 0.5)) + 1)
        if c0 >= c1 or r0 >= r1:
            return
        sub = grid.data[r0:r1, c0:c1]
        xs = grid.origin_x + (np.arange(c0, c1) + 0.5) * res
        ys = grid.origin_y + (np.arange(r0, r1) + 0.5) * res
        ix = np.clip(np.floor((xs - self.x0) / self.res).astype(np.int64), 0, self.nx - 1)
        iy = np.clip(np.floor((ys - self.y0) / self.res).astype(np.int64), 0, self.ny - 1)
        flat = (iy[:, None] * self.nx + ix[None, :]).ravel()
        n = self.nx * self.ny
        total = np.bincount(flat, minlength=n)
        known = np.bincount(flat, weights=(sub >= 0).ravel().astype(float), minlength=n)
        free = np.bincount(flat, weights=((sub >= 0) & (sub < int(lethal))).ravel().astype(float), minlength=n)
        st = self.state.ravel()
        drivable = (total > 0) & (free >= min_free_share * total)
        blocked = (total > 0) & ~drivable & (known >= seen_share * total)
        st[drivable] = self.DRIVABLE
        st[blocked] = self.BLOCKED
        self.state = st.reshape(self.ny, self.nx)

    def mark_heard(self, xy, radius):
        """Everything within `radius` of a place the robot listened from has been heard."""
        x, y, r = float(xy[0]), float(xy[1]), float(radius)
        ix0, iy0 = self.cell(x - r, y - r)
        ix1, iy1 = self.cell(x + r, y + r)
        ix0, iy0 = max(ix0, 0), max(iy0, 0)
        ix1, iy1 = min(ix1, self.nx - 1), min(iy1, self.ny - 1)
        if ix0 > ix1 or iy0 > iy1:
            return
        X = self.X[iy0:iy1 + 1, ix0:ix1 + 1]
        Y = self.Y[iy0:iy1 + 1, ix0:ix1 + 1]
        self.heard[iy0:iy1 + 1, ix0:ix1 + 1] |= (X - x) ** 2 + (Y - y) ** 2 <= r * r

    def mark_unreachable(self, xy, radius, until):
        """Drivable patches near a goal Nav2 could not reach are left out until `until` (then tried again)."""
        x, y, r = float(xy[0]), float(xy[1]), float(radius)
        m = (self.X - x) ** 2 + (self.Y - y) ** 2 <= r * r
        self.unreachable_until[m] = np.maximum(self.unreachable_until[m], float(until))

    def clear_unreachable(self):
        self.unreachable_until.fill(-np.inf)

    def open_mask(self, now):
        """Drivable patches not heard yet that are not waiting out an unreachable cooldown."""
        return (self.state == self.DRIVABLE) & ~self.heard & (self.unreachable_until <= float(now))

    def any_unreachable(self, now):
        return bool(np.any((self.state == self.DRIVABLE) & ~self.heard & (self.unreachable_until > float(now))))

    def unheard_near(self, xy, radius):
        """True when ground within `radius` of xy that is not known blocked has not been heard yet (exploring there
        can still add to the survey)."""
        x, y, r = float(xy[0]), float(xy[1]), float(radius)
        m = ((self.X - x) ** 2 + (self.Y - y) ** 2 <= r * r) & (self.state != self.BLOCKED) & ~self.heard
        return bool(m.any())

    def unheard_area_near(self, xy, radius):
        """m2 of ground within `radius` of xy that is not known blocked and has not been heard yet."""
        x, y, r = float(xy[0]), float(xy[1]), float(radius)
        ix0, iy0 = self.cell(x - r, y - r)
        ix1, iy1 = self.cell(x + r, y + r)
        ix0, iy0 = max(ix0, 0), max(iy0, 0)
        ix1, iy1 = min(ix1, self.nx - 1), min(iy1, self.ny - 1)
        if ix0 > ix1 or iy0 > iy1:
            return 0.0
        sl = (slice(iy0, iy1 + 1), slice(ix0, ix1 + 1))
        m = (((self.X[sl] - x) ** 2 + (self.Y[sl] - y) ** 2 <= r * r) & (self.state[sl] != self.BLOCKED)
             & ~self.heard[sl])
        return float(m.sum()) * self.res * self.res

    def stats(self):
        """(drivable m2, heard drivable m2)."""
        d = self.state == self.DRIVABLE
        a = self.res * self.res
        return float(d.sum()) * a, float((d & self.heard).sum()) * a

    def known_area_m2(self):
        """Total area (m2) already mapped as either DRIVABLE or BLOCKED."""
        return float((self.state != self.UNKNOWN).sum()) * self.res * self.res

    def heard_area_m2(self):
        """Total area (m2) inside the survey box marked heard."""
        return float(self.heard.sum()) * self.res * self.res

    def heard_pct(self):
        d, h = self.stats()
        return 0.0 if d <= 0 else 100.0 * h / d

    def clusters(self, now, min_cells=2):
        """Connected (8-neighbour) groups of open patches (open_mask), as lists of (ix, iy)."""
        open_ = self.open_mask(now)
        seen = np.zeros_like(open_)
        out = []
        for iy0, ix0 in zip(*np.nonzero(open_)):
            if seen[iy0, ix0]:
                continue
            seen[iy0, ix0] = True
            comp, q = [], collections.deque([(int(ix0), int(iy0))])
            while q:
                ix, iy = q.popleft()
                comp.append((ix, iy))
                for dx in (-1, 0, 1):
                    for dy in (-1, 0, 1):
                        jx, jy = ix + dx, iy + dy
                        if 0 <= jx < self.nx and 0 <= jy < self.ny and open_[jy, jx] and not seen[jy, jx]:
                            seen[jy, jx] = True
                            q.append((jx, jy))
            if len(comp) >= min_cells:
                out.append(comp)
        return out

    def patches(self, now):
        """RViz: drivable patches [(x, y, 'heard' | 'open' | 'unreachable')]."""
        out = []
        drv = self.state == self.DRIVABLE
        for iy, ix in zip(*np.nonzero(drv)):
            if self.heard[iy, ix]:
                status = 'heard'
            elif self.unreachable_until[iy, ix] > now:
                status = 'unreachable'
            else:
                status = 'open'
            out.append((float(self.X[iy, ix]), float(self.Y[iy, ix]), status))
        return out


def _trail_stage_toward(rx, ry, tx, ty, breadcrumbs, grid, clearance, lethal, keepout_known=None, keepout_r=0.0):
    """Farthest known-free in-window breadcrumb stepping along `breadcrumbs` from `(rx, ry)` toward `(tx, ty)`."""
    if not breadcrumbs or len(breadcrumbs) < 2:
        return None
    i_cur = min(range(len(breadcrumbs)),
                key=lambda i: math.hypot(float(breadcrumbs[i][0]) - rx, float(breadcrumbs[i][1]) - ry))
    i_tgt = min(range(len(breadcrumbs)),
                key=lambda i: math.hypot(float(breadcrumbs[i][0]) - tx, float(breadcrumbs[i][1]) - ty))
    if i_cur == i_tgt:
        return None
    indices = range(i_tgt, i_cur, 1 if i_tgt < i_cur else -1)
    for i in indices:
        bx, by = float(breadcrumbs[i][0]), float(breadcrumbs[i][1])
        if math.hypot(bx - rx, by - ry) < 2.0:
            continue
        if grid is None:
            pt = (bx, by)
        elif grid.inside(bx, by):
            pt = grid.nearest_free(bx, by, clearance, lethal, 2.0, allow_unknown=False)
        else:
            continue
        if pt is not None and not in_frog_keepout(pt, keepout_known, keepout_r):
            return pt
    return None


def coverage_goals(robot_xy, robot_yaw, cov, grid, now, cfg, known=None, per_cluster=1, breadcrumbs=None):
    """Goals that bring unheard drivable ground into earshot, best first: [(score, (x, y), n_patches)].

    For every connected group of open patches (CoverageMap.clusters) the goal is its patch nearest to the robot,
    put on ground the costmap shows free (never on unseen ground). A group outside the rolling costmap gets a goal on
    the window edge toward it (plus a trail-breadcrumb stage when `breadcrumbs` is given so switchback cliffs do not
    strand distant patches). Score: distance + heading change - a bonus for bigger groups."""
    if cov is None:
        return []
    rx, ry = float(robot_xy[0]), float(robot_xy[1])
    clearance, lethal = float(cfg['clearance_m']), int(cfg['lethal_cost'])
    head_w = float(cfg.get('frontier_heading_penalty_m', 2.0))
    size_w = float(cfg.get('coverage_size_weight_m', 0.3))
    keepout = float(cfg.get('frog_keepout_m', 0.9))
    snap_r = float(cfg.get('coverage_snap_m', 1.0))
    out = []
    for comp in cov.clusters(now, int(cfg.get('coverage_min_patches', 2))):
        pts = sorted((cov.center(ix, iy) for ix, iy in comp), key=lambda c: (c[0] - rx) ** 2 + (c[1] - ry) ** 2)
        area = len(comp) * cov.res * cov.res
        added = 0
        staged_bc = False
        for cx, cy in pts[:8]:
            goal = None
            outside_win = grid is not None and not grid.inside(cx, cy)
            if grid is None:
                goal = (cx, cy)
            elif not outside_win:
                goal = grid.nearest_free(cx, cy, clearance, lethal, snap_r, allow_unknown=False)
            else:   # beyond the rolling window: aim for its edge toward the patch
                d = math.hypot(cx - rx, cy - ry)
                step = min(d, 0.4 * min(grid.width, grid.height) * grid.resolution)
                gx, gy = rx + (cx - rx) * step / max(d, 1e-6), ry + (cy - ry) * step / max(d, 1e-6)
                goal = grid.nearest_free(gx, gy, clearance, lethal, 3.0, allow_unknown=False)
            if goal is not None and not in_frog_keepout(goal, known, keepout):
                dist = math.hypot(goal[0] - rx, goal[1] - ry)
                heading = abs(wrap(math.atan2(goal[1] - ry, goal[0] - rx) - float(robot_yaw))) / math.pi
                out.append((dist + head_w * heading - size_w * min(area, 10.0), (float(goal[0]), float(goal[1])), len(comp)))
                added += 1
            if (outside_win or math.hypot(cx - rx, cy - ry) > 18.0) and breadcrumbs and not staged_bc:
                bc_pt = _trail_stage_toward(rx, ry, cx, cy, breadcrumbs, grid, clearance, lethal, known, keepout)
                if bc_pt is not None and (goal is None or math.hypot(bc_pt[0] - goal[0], bc_pt[1] - goal[1]) > 2.0):
                    staged_bc = True
                    d_full = math.hypot(cx - rx, cy - ry)
                    heading = abs(wrap(math.atan2(bc_pt[1] - ry, bc_pt[0] - rx) - float(robot_yaw))) / math.pi
                    out.append((d_full + 2.0 + head_w * heading - size_w * min(area, 10.0),
                                (float(bc_pt[0]), float(bc_pt[1])), len(comp)))
            if added >= per_cluster:
                break
    out.sort(key=lambda t: t[0])
    return out


# -------------------------------------------------------------------------- frontier exploration
def frontier_handoff(dist_goal, driven_m, age_s, still_unknown, cfg, dist_start=None):
    """Should exploration leave its current frontier for the next one? Yes when nearly there, or when the sensors have
    already seen past it AND the robot has committed to it for a while. Without the commitment a frontier is
    "seen" a second after it is chosen, and the robot picks a new one (often behind it) about once a second.
    "Nearly there" is frontier_handoff_m, but never more than 40 % of the distance the drive started with: a frontier
    2.4 m away is not nearly there at 2.0 m."""
    near = float(cfg['frontier_handoff_m'])
    if dist_start is not None:
        near = min(near, 0.4 * float(dist_start))
    if dist_goal <= near:
        return True
    if still_unknown:
        return False
    return driven_m >= float(cfg.get('frontier_commit_m', 2.5)) or age_s >= float(cfg.get('frontier_commit_sec', 8.0))


def _split_frontier_cluster(comp, res, max_span_m, min_cells):
    """Subdivide wide/looping frontier contours (e.g. a 360-deg lidar horizon ring in open hill/park terrain) into
    contiguous ~`max_span_m` segments so a ring's centroid never lands on top of the robot inside the ring and long
    frontiers offer directional candidates along their full perimeter."""
    if max_span_m <= 0.0 or len(comp) <= max(min_cells * 2, 8):
        return [comp]
    xs = [p[0] for p in comp]
    ys = [p[1] for p in comp]
    if math.hypot(max(xs) - min(xs), max(ys) - min(ys)) * res <= max_span_m:
        return [comp]
    r2 = max(2.0, 0.65 * max_span_m / res) ** 2
    rem = set(comp)
    subs, leftovers = [], []
    while rem:
        cx = sum(p[0] for p in rem) / len(rem)
        cy = sum(p[1] for p in rem) / len(rem)
        seed = max(rem, key=lambda p: ((p[0] - cx) ** 2 + (p[1] - cy) ** 2, p[0], p[1]))
        rem.remove(seed)
        q = collections.deque([seed])
        part = [seed]
        while q:
            ux, uy = q.popleft()
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    nb = (ux + dx, uy + dy)
                    if nb in rem and (nb[0] - seed[0]) ** 2 + (nb[1] - seed[1]) ** 2 <= r2:
                        rem.remove(nb)
                        q.append(nb)
                        part.append(nb)
        if len(part) >= min_cells:
            subs.append(part)
        else:
            leftovers.extend(part)
    if not subs:
        return [comp]
    if leftovers:
        centers = [(sum(p[0] for p in s) / len(s), sum(p[1] for p in s) / len(s)) for s in subs]
        for pt in leftovers:
            j = min(range(len(subs)), key=lambda i: (pt[0] - centers[i][0]) ** 2 + (pt[1] - centers[i][1]) ** 2)
            subs[j].append(pt)
    return subs


def frontier_candidates(robot_xy, robot_yaw, area, grid, failed, cfg, weak_rays=None,
                        coverage=None, useful_radius=None, known=None, prev_goal=None, attractors=None,
                        stall_tracker=None, now=0.0):
    """Industry-standard frontier detection inside `area` [xmin, xmax, ymin, ymax]: clusters of
    known-free cells bordering unknown (-1) cells. Ranked lowest-cost first combining travel distance,
    cluster size (information gain), heading continuity (avoid oscillating), and optional Tier-1
    acoustic whisper rays [(origin_xy, bearing_rad, snr)] that pull exploration toward faint frogs.
    With a CoverageMap `coverage` (and `useful_radius`), a frontier is worth driving to only for the ground not heard
    yet within useful_radius of it: one with less than frontier_min_unheard_m2 (a tree shadow in ground already heard,
    a sliver at the edge of a listening circle) is skipped, and frontiers that bring more unheard ground into earshot
    score up to frontier_gain_weight_m better (full bonus from 30 m2).
    `attractors`: places to pull exploration toward (frogs located but not photographed yet, whose surroundings
    must be mapped before a camera viewpoint can be reached); frontiers within 6 m of one score
    frontier_attract_bonus_m better.
    `prev_goal`: the frontier being driven to; frontiers near it get a bonus (frontier_commit_bonus_m) so a small
    change in the scores does not turn the robot around.
    Returns [(score, (x, y), cluster_size)]."""
    if grid is None:
        return []
    H, W = grid.height, grid.width
    if H < 3 or W < 3:
        return []
    xmin, xmax, ymin, ymax = (float(v) for v in area)
    margin = float(cfg.get('area_margin_m', 1.0))
    if xmax - xmin > 2 * margin:
        xmin, xmax = xmin + margin, xmax - margin
    if ymax - ymin > 2 * margin:
        ymin, ymax = ymin + margin, ymax - margin
    c0x = max(1, int(math.floor((xmin - grid.origin_x) / grid.resolution)))
    c1x = min(W - 1, int(math.ceil((xmax - grid.origin_x) / grid.resolution)))
    c0y = max(1, int(math.floor((ymin - grid.origin_y) / grid.resolution)))
    c1y = min(H - 1, int(math.ceil((ymax - grid.origin_y) / grid.resolution)))
    if c0x >= c1x or c0y >= c1y:
        return []

    sub = grid.data[c0y:c1y, c0x:c1x]
    free = (sub >= 0) & (sub < cfg['lethal_cost'])
    unk = grid.data < 0
    has_unk = (unk[c0y - 1:c1y - 1, c0x:c1x] | unk[c0y + 1:c1y + 1, c0x:c1x]
               | unk[c0y:c1y, c0x - 1:c1x - 1] | unk[c0y:c1y, c0x + 1:c1x + 1])
    fmask = free & has_unk
    fy, fx = np.nonzero(fmask)
    if len(fx) == 0:
        return []

    # 8-connected clustering of frontier cells
    fset = set(zip(fx.tolist(), fy.tolist()))
    min_cells = int(cfg.get('min_frontier_cells', 4))
    min_dist = float(cfg.get('frontier_min_dist_m', 1.2))
    size_w = float(cfg.get('frontier_size_weight', 0.15))
    head_w = float(cfg.get('frontier_heading_penalty_m', 2.0))
    whisper_w = float(cfg.get('whisper_bias_m', 5.0))
    clearance = float(cfg['clearance_m'])
    f_clear = max(clearance, float(cfg.get('frontier_clearance_m', 0.0)), 2.0 * grid.resolution)
    lethal = int(cfg['lethal_cost'])
    f_lethal = min(lethal, int(cfg.get('frontier_max_cost', 55)))
    failed_r = float(cfg['failed_radius_m'])

    split_m = float(cfg.get('frontier_split_m', 3.0))
    frog_ko = float(cfg.get('frog_keepout_m', 0.9))
    clusters = []
    while fset:
        seed = fset.pop()
        q = collections.deque([seed])
        comp = [seed]
        while q:
            ux, uy = q.popleft()
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    nb = (ux + dx, uy + dy)
                    if nb in fset:
                        fset.remove(nb)
                        q.append(nb)
                        comp.append(nb)
        if len(comp) >= min_cells:
            clusters.extend(_split_frontier_cluster(comp, grid.resolution, split_m, min_cells))

    out = []
    rx, ry = float(robot_xy[0]), float(robot_xy[1])
    for comp in clusters:
        mx = grid.origin_x + (c0x + sum(p[0] for p in comp) / len(comp) + 0.5) * grid.resolution
        my = grid.origin_y + (c0y + sum(p[1] for p in comp) / len(comp) + 0.5) * grid.resolution
        # pick the valid, free, low-slope frontier cell closest to the sub-cluster centroid (fall back to nearest_free)
        best_pt = None
        best_d2 = 1e18
        for px_i, py_i in comp:
            wx = grid.origin_x + (c0x + px_i + 0.5) * grid.resolution
            wy = grid.origin_y + (c0y + py_i + 0.5) * grid.resolution
            if math.hypot(wx - rx, wy - ry) < min_dist:
                continue
            if in_frog_keepout((wx, wy), known, frog_ko):
                continue
            if any(math.hypot(wx - f[0], wy - f[1]) < failed_r for f in failed):
                continue
            d2 = (wx - mx) ** 2 + (wy - my) ** 2
            if d2 < best_d2 and grid.is_free(wx, wy, f_clear, f_lethal, allow_unknown=False):
                best_d2, best_pt = d2, (wx, wy)
        if best_pt is None:
            cand_pt = grid.nearest_free(mx, my, f_clear, f_lethal, max_search=1.0, allow_unknown=False)
            if (cand_pt is None or grid.cost(*cand_pt) < 0
                    or math.hypot(cand_pt[0] - rx, cand_pt[1] - ry) < min_dist
                    or in_frog_keepout(cand_pt, known, frog_ko)
                    or any(math.hypot(cand_pt[0] - f[0], cand_pt[1] - f[1]) < failed_r for f in failed)):
                continue
            best_pt = cand_pt
        gx, gy = best_pt
        if stall_tracker is not None and stall_tracker.is_cooled_down((gx, gy), now):
            continue
        gain = None
        if coverage is not None and useful_radius is not None:
            gain = coverage.unheard_area_near((gx, gy), useful_radius)
            if gain < float(cfg.get('frontier_min_unheard_m2', 4.0)):
                continue
        dist = math.hypot(gx - rx, gy - ry)
        heading_err = abs(wrap(math.atan2(gy - ry, gx - rx) - float(robot_yaw))) / math.pi
        terrain_w = float(cfg.get('terrain_cost_weight', 0.08))
        near_cost = max(0, grid.cost(gx, gy), grid.max_cost_disc(gx, gy, f_clear))
        score = dist - size_w * min(len(comp), 40) + head_w * heading_err + terrain_w * near_cost
        if stall_tracker is not None:
            score += stall_tracker.penalty((gx, gy), now)
        if gain is not None:
            score -= float(cfg.get('frontier_gain_weight_m', 3.0)) * min(gain, 30.0) / 30.0
        if prev_goal is not None and math.hypot(gx - prev_goal[0], gy - prev_goal[1]) <= 3.0:
            score -= float(cfg.get('frontier_commit_bonus_m', 3.0))
        if attractors and any(math.hypot(gx - ax, gy - ay) <= 6.0 for ax, ay in attractors):
            score -= float(cfg.get('frontier_attract_bonus_m', 4.0))
        if weak_rays:
            for (ox, oy), br, _ in weak_rays:
                vx, vy = gx - ox, gy - oy
                if math.hypot(vx, vy) > 0.5 and abs(wrap(math.atan2(vy, vx) - br)) < math.radians(25.0):
                    score -= whisper_w
                    break
        out.append((score, (float(gx), float(gy)), len(comp)))
    out.sort(key=lambda t: t[0])
    return out


def frontier_still_unknown(goal_xy, grid, radius_m=1.2):
    """True if there are still unknown (-1) cells within `radius_m` of a frontier goal."""
    if grid is None or not grid.inside(*goal_xy):
        return False
    cx, cy = grid.cell(*goal_xy)
    r = max(1, int(math.ceil(radius_m / grid.resolution)))
    x0, x1 = max(cx - r, 0), min(cx + r + 1, grid.width)
    y0, y1 = max(cy - r, 0), min(cy + r + 1, grid.height)
    sub = grid.data[y0:y1, x0:x1]
    return bool(np.any(sub < 0))


class FailureBook:
    """Goals Nav2 could not plan to or reach, with a cooldown that grows each time the same place fails again.

    Regression (2026-12-02 forest runs 4 and 5): frontiers on the edge of a steep hilltop failed as unreachable, came
    back after a flat 90 s, and pulled the robot across the map (20-30 m trips, one 88 s detour) only to fail again;
    after the last frog that was most of the ~300 s exploration tail.
    The n-th failure near a place (within `radius`) waits base_sec * factor**(n-1): 90 s, 270 s, ... and after
    `max_attempts` failures the place is dropped for the rest of the mission. Failures marked within
    `same_round_sec` of an earlier one nearby (several neighbouring frontiers refused in one planning round) count
    once."""

    def __init__(self, base_sec=90.0, factor=3.0, max_attempts=3, radius=1.5, block_radius=1.0, same_round_sec=5.0):
        self.base_sec = float(base_sec)
        self.factor = float(factor)
        self.max_attempts = int(max_attempts)
        self.radius = float(radius)
        self.block_radius = float(block_radius)
        self.same_round_sec = float(same_round_sec)
        self.marks = []     # [(x, y, until)] goals left out until `until` (inf: dropped)
        self.history = []   # [(x, y, t)] one entry per failure round and place

    def failures_near(self, xy):
        return sum(1 for hx, hy, _ in self.history if math.hypot(hx - xy[0], hy - xy[1]) <= self.radius)

    def mark(self, xy, now):
        """Record a failure at xy; returns the cooldown (s), math.inf once the place is dropped."""
        x, y, now = float(xy[0]), float(xy[1]), float(now)
        same_round = any(math.hypot(hx - x, hy - y) <= self.radius and now - ht < self.same_round_sec
                         for hx, hy, ht in self.history)
        if not same_round:
            self.history.append((x, y, now))
        n = max(1, self.failures_near((x, y)))
        cool = math.inf if n >= self.max_attempts else self.base_sec * self.factor ** (n - 1)
        self.marks.append((x, y, now + cool))
        return cool

    def active(self, now):
        """[(x, y)] of the goals left out right now (cooling down or dropped)."""
        return [(x, y) for x, y, until in self.marks if now < until]

    def blocked(self, xy, now):
        return any(math.hypot(x - xy[0], y - xy[1]) < self.block_radius for x, y in self.active(now))

    def retryable(self, now):
        """True when some goals are only cooling down (not dropped): worth another look once nothing else is left."""
        return any(now < until < math.inf for _, _, until in self.marks)

    def reset(self):
        """Give the cooling-down goals another chance now (the costmap may have changed); dropped places stay out."""
        self.marks = [m for m in self.marks if math.isinf(m[2])]


class FrontierStallTracker:
    """Tracks repeated frontier approaches that add no newly mapped or newly heard area (H12).

    Prevents exploration from looping indefinitely at foothill dead-ends (whose far side stays
    slightly unseen behind a steep lip) while never penalizing legitimate multi-leg transit across
    already-mapped ground toward a distant frontier (e.g., driving across the lower road to climb
    the switchback).

    Each tracked region (`region_radius` m) accumulates `no_gain_count` when:
      - an attempt finishes near the frontier (`SUCCEEDED` / `HANDOFF` or `d_end <= arrive_radius`)
        with `delta_mapped_m2 + delta_heard_m2 < min_gain_m2`,
      - an attempt stalls/fails without making forward progress (`d_start - d_end < progress_min_m`)
        and without gain, or
      - the rover bounces back to a region after switching away to another region without gain.
    Any real gain (`>= min_gain_m2`) resets the region's streak. After `max_stalls` no-gain visits,
    the region enters cooldown (`cooldown_sec`, escalating by `backoff_factor`, dropped after
    `max_cycles` cooldown rounds).
    """

    def __init__(self, region_radius=4.0, min_gain_m2=2.0, arrive_radius=3.5, progress_min_m=2.0,
                 penalty_per_stall_m=8.0, max_stalls=2, cooldown_sec=180.0, backoff_factor=3.0,
                 max_cycles=2):
        self.region_radius = float(region_radius)
        self.min_gain_m2 = float(min_gain_m2)
        self.arrive_radius = float(arrive_radius)
        self.progress_min_m = float(progress_min_m)
        self.penalty_per_stall_m = float(penalty_per_stall_m)
        self.max_stalls = max(1, int(max_stalls))
        self.cooldown_sec = float(cooldown_sec)
        self.backoff_factor = float(backoff_factor)
        self.max_cycles = max(1, int(max_cycles))
        self.regions = []      # [{'x', 'y', 'stalls', 'cycles', 'until', 'id'}]
        self._next_id = 1
        self._active_region_id = None
        self._visited_ids = set()

    def _find_region(self, xy):
        x, y = float(xy[0]), float(xy[1])
        best, best_d = None, self.region_radius
        for r in self.regions:
            d = math.hypot(r['x'] - x, r['y'] - y)
            if d <= best_d:
                best, best_d = r, d
        return best

    def _get_or_create(self, xy):
        reg = self._find_region(xy)
        if reg is None:
            reg = {'id': self._next_id, 'x': float(xy[0]), 'y': float(xy[1]),
                   'stalls': 0, 'cycles': 0, 'until': -math.inf}
            self._next_id += 1
            self.regions.append(reg)
        return reg

    def record_attempt(self, goal_xy, start_xy, end_xy, res, delta_mapped_m2, delta_heard_m2, now):
        """Record one completed frontier leg. Returns `(stalled: bool, cooled_down: bool)`."""
        if res == 'CALL':
            return False, False
        reg = self._get_or_create(goal_xy)
        prev_active = self._active_region_id
        switched_back = (prev_active is not None and prev_active != reg['id']
                         and reg['id'] in self._visited_ids)
        self._active_region_id = reg['id']
        self._visited_ids.add(reg['id'])

        gain = max(0.0, float(delta_mapped_m2)) + max(0.0, float(delta_heard_m2))
        if gain >= self.min_gain_m2:
            reg['stalls'] = 0
            reg['until'] = -math.inf
            return False, False

        d_start = math.hypot(float(goal_xy[0]) - float(start_xy[0]), float(goal_xy[1]) - float(start_xy[1]))
        d_end = math.hypot(float(goal_xy[0]) - float(end_xy[0]), float(goal_xy[1]) - float(end_xy[1]))
        approached = d_start - d_end
        arrived = (res in ('SUCCEEDED', 'HANDOFF')) or (d_end <= self.arrive_radius)
        # Forward mid-transit LISTEN leg toward a frontier (first visit or continued transit): never penalize!
        if res == 'LISTEN' and not arrived and approached >= self.progress_min_m and not switched_back:
            return False, False

        # Count a no-gain stall when arriving/handing off without gain, failing/stalling, or bouncing back
        stalled = arrived or (approached < self.progress_min_m) or switched_back or (res not in ('LISTEN',))
        if not stalled:
            return False, False

        reg['stalls'] += 1
        reg['x'] = 0.5 * (reg['x'] + float(goal_xy[0]))
        reg['y'] = 0.5 * (reg['y'] + float(goal_xy[1]))
        cooled = False
        if reg['stalls'] >= self.max_stalls:
            reg['cycles'] += 1
            if reg['cycles'] >= self.max_cycles:
                reg['until'] = math.inf
            else:
                cool = self.cooldown_sec * (self.backoff_factor ** (reg['cycles'] - 1))
                reg['until'] = float(now) + cool
            reg['stalls'] = 0
            cooled = True
        return True, cooled

    def is_cooled_down(self, xy, now):
        now = float(now)
        return any(now < r['until'] and math.hypot(r['x'] - float(xy[0]), r['y'] - float(xy[1])) <= self.region_radius
                   for r in self.regions)

    def penalty(self, xy, now):
        now = float(now)
        pen = 0.0
        for r in self.regions:
            if math.hypot(r['x'] - float(xy[0]), r['y'] - float(xy[1])) <= self.region_radius:
                if now < r['until']:
                    return math.inf
                pen = max(pen, r['stalls'] * self.penalty_per_stall_m)
        return pen

    def retryable(self, now):
        now = float(now)
        return any(now < r['until'] < math.inf for r in self.regions)

    def reset(self):
        """Release temporary cooldowns (e.g. end-of-mission cooldown reset) while keeping dropped regions out."""
        for r in self.regions:
            if not math.isinf(r['until']):
                r['until'] = -math.inf
                r['stalls'] = 0


def select_best_reachable(candidates, plan_fn, robot_xy=None, extra_cost=None, fast_accept=False,
                          max_checks=4, endpoint_tol_m=0.6, first_reachable=False):
    """Evaluate `plan_fn(x, y)` across up to `max_checks` candidates and pick the best reachable one.

    - When `first_reachable=True` (priority-ordered staged homing): returns the first candidate for
      which `plan_fn` succeeds, preserving priority order instead of letting nearby breadcrumbs hijack
      farther progressive goals.
    - Otherwise: compares true weighted path cost `L + extra_cost(cand, rank)` across up to
      `max_checks` candidates. When `fast_accept=True` and `robot_xy` is provided, early-return is
      ONLY allowed once `best_cost <= min(lb_j for j > rank)` where
      `lb_j = max(0, straight_dist(j) - endpoint_tol_m) + extra_cost(cand_j, j)` is a rigorous
      admissible lower bound on every remaining candidate's total cost. This guarantees the exact
      same optimum as full top-K evaluation and eliminates H12's straight-line-ratio ping-ponging.
    """
    checked = list(candidates[:int(max_checks)])
    if not checked:
        return None, None
    if first_reachable:
        for cand in checked:
            L = plan_fn(cand[0], cand[1])
            if L is not None:
                return cand, float(L)
        return None, None

    extras = [float(extra_cost(c, i)) if extra_cost is not None else 0.0 for i, c in enumerate(checked)]
    lbs = None
    if fast_accept and robot_xy is not None:
        rx, ry = float(robot_xy[0]), float(robot_xy[1])
        tol = float(endpoint_tol_m)
        lbs = [max(0.0, math.hypot(float(c[0]) - rx, float(c[1]) - ry) - tol) + extras[i]
               for i, c in enumerate(checked)]

    best, best_cost = None, None
    for rank, cand in enumerate(checked):
        L = plan_fn(cand[0], cand[1])
        if L is None:
            continue
        cost = float(L) + extras[rank]
        if best_cost is None or cost < best_cost:
            best, best_cost = (cand, float(L)), cost
        if lbs is not None and rank + 1 < len(checked):
            if best_cost <= min(lbs[rank + 1:]):
                return best
    return best if best is not None else (None, None)


def explore_goal_extra_cost(cand, rank, committed_goal, robot_xy, cfg, resumed=False,
                            stall_tracker=None, now=0.0):
    """Extra cost term for `select_best_reachable` during exploration:
    - Applies goal-commitment hysteresis to `committed_goal` so listening stops and small path-cost
      fluctuations do not reverse direction mid-trip.
    - Adds any regional no-gain stall penalty from `stall_tracker`.
    """
    cost = 0.0
    if len(cand) >= 3 and cand[2] == 'frontier':
        if committed_goal is not None:
            radius = float(cfg.get('frontier_resume_radius_m', 2.0)) if resumed else 3.0
            if math.hypot(float(cand[0]) - float(committed_goal[0]),
                          float(cand[1]) - float(committed_goal[1])) <= radius:
                base_bonus = float(cfg.get('frontier_commit_bonus_m', 3.0))
                if resumed:
                    d_cand = 0.0 if robot_xy is None else math.hypot(
                        float(cand[0]) - float(robot_xy[0]), float(cand[1]) - float(robot_xy[1]))
                    cost -= max(2.0 * base_bonus, min(12.0, 0.35 * d_cand))
                else:
                    cost -= base_bonus
        if stall_tracker is not None:
            pen = stall_tracker.penalty((cand[0], cand[1]), now)
            if math.isfinite(pen):
                cost += pen
    return cost


class PendingPhotoBook:
    """Tracks acoustically located frogs waiting for a reachable camera viewpoint (F16 regression).

    Guarantees two invariants across repeated photo attempts and abort/end-of-mission flushes:
      1. Any deferred frog stays in `self.entries` AND masked in `known` until it is explicitly
         finalized (recorded or rejected at a reached viewpoint). Re-deferring an existing entry
         after a failed second attempt NEVER drops it from `self.entries`.
      2. While a viewpoint attempt is in progress, `begin_attempt` unmasks `entry['known']` so the
         frog's calls reach viewpoint listening, while keeping `entry` recoverable if the attempt
         fails or raises (`finish_attempt(..., resolved=False)` restores both `entries` and `known`).
    """

    def __init__(self):
        self.entries = []
        self._seq = 0

    def defer(self, tracker, steps, hunt_s, now, pose_xy, known, entry=None):
        """Add or update a pending-photo entry and ensure it is in BOTH `self.entries` and `known`."""
        tri = tracker.triangulate()
        pos = list(tri['pos'])
        if entry is None:
            self._seq += 1
            entry = {
                'tracker': tracker,
                'steps': steps,
                'hunt_s': hunt_s,
                'attempts': 0,
                'known': {
                    'id': f'photo_pending_{self._seq}',
                    'pos': list(pos),
                    'source_level_db': tri.get('source_level_db'),
                    'visually_confirmed': False,
                    'photo_pending': True,
                },
            }
        entry['pos'] = list(pos)
        entry['known']['pos'] = list(pos)
        entry['attempts'] += 1
        entry['t_try'] = float(now)
        entry['xy_try'] = (float(pose_xy[0]), float(pose_xy[1])) if pose_xy is not None else (float('nan'), float('nan'))
        if all(e is not entry for e in self.entries):
            self.entries.append(entry)
        if known is not None and all(k is not entry['known'] for k in known):
            known.append(entry['known'])
        return entry

    def release(self, entry, known):
        """Remove `entry` from `self.entries` and its mask from `known`."""
        if known is not None:
            known[:] = [k for k in known if k is not entry['known']]
        self.entries[:] = [e for e in self.entries if e is not entry]

    def unmask(self, entry, known):
        """Temporarily unmask `entry['known']` during a viewpoint attempt without dropping `entry`."""
        if known is not None:
            known[:] = [k for k in known if k is not entry['known']]

    def ensure_masked(self, entry, known):
        """Restore `entry` in `self.entries` and its mask in `known` (e.g. on aborted attempt)."""
        if all(e is not entry for e in self.entries):
            self.entries.append(entry)
        if known is not None and all(k is not entry['known'] for k in known):
            known.append(entry['known'])


def resume_first(cands, robot_xy, resume_xy, radius=2.0, switch_ratio=0.5):
    """Exploration goals [(x, y, kind)] reordered so the frontier the robot was driving to before it stopped to listen
    comes first again (the first frontier within `radius` of `resume_xy`). Without this every listening stop scores
    all frontiers afresh, and on a long drive a far frontier on the other side of the map can win by a metre of
    heading or cluster size: the robot turns around half way and crosses the map twice.
    The robot still switches when the best other goal is less than `switch_ratio` times as far as the resumed one
    (a frontier that opened up beside its route). Unchanged when resume_xy is None or the frontier is gone."""
    if resume_xy is None or not cands:
        return list(cands)
    rx, ry = float(robot_xy[0]), float(robot_xy[1])
    hit = next((i for i, c in enumerate(cands) if c[2] == 'frontier'
                and math.hypot(c[0] - resume_xy[0], c[1] - resume_xy[1]) <= radius), None)
    if hit is None or hit == 0:
        return list(cands)
    d_resume = math.hypot(cands[hit][0] - rx, cands[hit][1] - ry)
    d_best = math.hypot(cands[0][0] - rx, cands[0][1] - ry)
    if d_best < switch_ratio * d_resume:
        return list(cands)
    return [cands[hit]] + list(cands[:hit]) + list(cands[hit + 1:])


def check_passive_triangulation(passive_obs, known, cfg):
    """Check whether passive bearings [(t, origin xyz, dir xyz, loudness)] collected while exploring
    already cross-triangulate an unrecorded frog. Anchors on the newest bearing.
    Returns (tri_dict, anchor_obs) or (None, None). Only a fix that could be recorded (triangulation_done)
    starts a hunt this way: anything weaker is better served by listening to the next call."""
    if len(passive_obs) < 4:
        return None, None
    anchor_obs = passive_obs[-1]
    a_o, a_d = anchor_obs[1], anchor_obs[2]
    a_bearing = math.atan2(float(a_d[1]), float(a_d[0]))
    use_loud = 'loudness_spread_db' in cfg
    if bearing_points_at_known((float(a_o[0]), float(a_o[1])), a_bearing, known, cfg['known_frog_radius_m'],
                               loudness=anchor_obs[3] if use_loud else None, cfg=cfg if use_loud else None):
        return None, None
    times = [o[0] for o in passive_obs]
    origins = [o[1] for o in passive_obs]
    dirs = [o[2] for o in passive_obs]
    groups = bout_ids(times, cfg.get('bout_gap_s', 1.2))
    tri = robust_triangulate(origins, dirs, (a_o, a_d), cfg, groups=groups,
                             loudness=[o[3] for o in passive_obs] if use_loud else None)
    if tri is None:
        return None, None
    if use_loud:
        if not triangulation_done(tri, cfg):
            return None, None
    elif tri['n_origins'] < 2 or tri['parallax_deg'] < 12.0 or tri['inliers'] < 4:
        return None, None
    if near_known(tri['pos'], known, cfg['known_frog_radius_m']):
        return None, None
    return tri, anchor_obs


# ------------------------------------------------------------------------------ triangulation
def parallax_deg(frog_xy, origins, cand_xy):
    """Smallest angle (deg) at the frog between the candidate and any existing ray origin: how much
    new geometry a bearing from cand_xy adds to the triangulation."""
    if not origins:
        return 90.0
    a = math.atan2(cand_xy[1] - frog_xy[1], cand_xy[0] - frog_xy[0])
    best = 180.0
    for o in origins:
        b = math.atan2(o[1] - frog_xy[1], o[0] - frog_xy[0])
        best = min(best, abs(math.degrees(wrap(a - b))))
    return min(best, 90.0)


def baseline_step_candidates(robot_xy, frog_xy, origins, grid, cfg, allow_unknown=False, known=None):
    """Places to move to for the next bearing, best first: free, outside the frog keep-out (and any
    recorded frog's keep-out), adding parallax, and (while the frog is still far) getting closer.
    Returns [(score, (x, y))].
    allow_unknown=False only offers ground already seen to be free (steps toward a frog in a bush
    otherwise lead under the bush edge before the sensors have mapped it, and the robot gets boxed in)."""
    d_now = math.hypot(frog_xy[0] - robot_xy[0], frog_xy[1] - robot_xy[1])
    if cfg.get('adaptive_steps', False):
        r_min = max(0.45, min(cfg['step_min_m'], 0.15 * d_now))
        r_max = max(cfg['step_max_m'], min(3.0, 0.35 * d_now))
        radii = np.linspace(r_min, r_max, 4)
    else:
        radii = np.linspace(cfg['step_min_m'], cfg['step_max_m'], 3)
    area = cfg.get('survey_area')
    margin = float(cfg.get('area_margin_m', 1.2))
    frog_ko = float(cfg.get('frog_keepout_m', 0.9))
    out = []
    for r in radii:
        for k in range(cfg['step_angles']):
            a = 2 * math.pi * k / cfg['step_angles']
            c = (robot_xy[0] + r * math.cos(a), robot_xy[1] + r * math.sin(a))
            if area is not None:
                xmin, xmax, ymin, ymax = (float(v) for v in area)
                if not (xmin + margin <= c[0] <= xmax - margin and ymin + margin <= c[1] <= ymax - margin):
                    continue
            d_c = math.hypot(frog_xy[0] - c[0], frog_xy[1] - c[1])
            if d_c < cfg['keepout_m']:
                continue
            if in_frog_keepout(c, known, frog_ko):
                continue
            if grid is not None and not grid.is_free(c[0], c[1], cfg['clearance_m'], cfg['lethal_cost'],
                                                     allow_unknown=allow_unknown):
                continue
            score = parallax_deg(frog_xy, origins, c)
            if d_now > cfg['approach_until_m']:
                score += cfg['approach_gain_deg_per_m'] * (d_now - d_c)
            score -= cfg['step_cost_deg_per_m'] * r
            if grid is not None:
                score -= 0.20 * max(0, grid.cost(c[0], c[1]))
            out.append((score, c))
    out.sort(key=lambda t: -t[0])
    return out


def triangulation_done(tri, cfg):
    """Convergence test on a robust_triangulate() result. A place only counts when the frog was heard there at least
    min_rays_per_place times: single stray bearings from three places line up by chance in a dense chorus."""
    if tri is None:
        return False
    solid = sum(1 for n in tri.get('rays_per_place', [99] * tri['n_origins']) if n >= int(cfg.get('min_rays_per_place', 1)))
    return (tri['inliers'] >= cfg['min_rays']
            and solid >= cfg.get('min_places', 3)
            and tri.get('level_sd_db', 0.0) <= float(cfg.get('max_level_sd_db', 99.0))
            and tri['baseline_m'] >= cfg['min_baseline_m']
            and tri['parallax_deg'] >= cfg['min_parallax_deg']
            and tri['uncertainty_m'] <= cfg['max_uncertainty_m'])


def accept_partial_triangulation(tri, cfg):
    """Stricter acceptance gate when a hunt ends early (frog went quiet, step limit, or robot stuck).

    Keeps genuinely tight fixes (e.g. 4 cm error from 2+ places with low RMS and uncertainty <=
    max_uncertainty_m) while rejecting loose/unbounded fixes (e.g. 4.8 m off at 8 deg parallax).
    """
    if tri is None:
        return False
    min_inliers = max(4, int(cfg.get('min_rays', 6)) - 2)
    min_par = float(cfg.get('partial_min_parallax_deg', 12.0))
    max_unc = float(cfg['max_uncertainty_m'])
    max_rms = float(cfg.get('ray_inlier_deg', 2.0))
    return (tri['n_origins'] >= 2
            and tri['inliers'] >= min_inliers
            and tri['baseline_m'] >= 0.7 * float(cfg.get('min_baseline_m', 1.0))
            and tri['parallax_deg'] >= min_par
            and tri['uncertainty_m'] <= max_unc
            and tri['rms_deg'] <= max_rms)


def should_accept_record(tri, visually_confirmed, vantage, los_clear, grid, cfg,
                         heard_near=None, height_class='ground'):
    """Decide whether a photographed frog estimate should be saved into the survey record.

    Prevents recording a false frog (e.g. 5 m off in open ground with an empty photo) which would
    otherwise poison `known` and blind bearings in a wide cone around the false position.
    A frog in the photo is recorded. A frog that is NOT in the photo is recorded only on a complete fix
    (triangulation_done: three or more listening places, agreeing bearings and loudness); "the view was blocked" is
    never enough on its own. Anything else stays a lead to come back to.
    heard_near: whether the frog was heard from the viewpoint in the direction of the fix (None: not at a viewpoint). At a
    few metres a real frog is loud; an unseen one that is never heard there is not there.
    height_class: 'ground' or 'elevated'. Because `grid` only measures ground-level (<= 0.45 m) obstacles,
    free ground beneath an elevated branch/crown/tabletop (`height_class == 'elevated'`) does NOT mean
    the elevated perch itself is unoccluded open ground.
    Returns (accept: bool, reason: str).
    """
    if visually_confirmed:
        return True, 'visually_confirmed'
    if tri is None or 'pos' not in tri:
        return False, 'no_triangulation'
    est = tri['pos']
    reject_open = bool(cfg.get('reject_empty_open_photo', True))
    open_ground = False
    if height_class != 'elevated' and grid is not None and grid.inside(est[0], est[1]):
        cell_cost = grid.cost(est[0], est[1])
        open_ground = (0 <= cell_cost < int(cfg['lethal_cost']))
    if reject_open and vantage == 'reached' and los_clear and open_ground:
        return False, 'photo_contradicts_open_ground'
    if heard_near is False:
        return False, 'unseen_and_not_heard_at_the_viewpoint'
    if triangulation_done(tri, cfg):
        return True, 'acoustic_only_occluded'
    return False, 'unseen_and_not_enough_places'


def _angles_to(x, origins, dirs):
    """Horizontal angle between each ray direction and the direction from its origin to x (rad), and
    the horizontal range to x."""
    v = x[None, :2] - origins[:, :2]
    rng = np.linalg.norm(v, axis=1)
    a_ray = np.arctan2(dirs[:, 1], dirs[:, 0])
    a_x = np.arctan2(v[:, 1], v[:, 0])
    return np.abs(np.arctan2(np.sin(a_ray - a_x), np.cos(a_ray - a_x))), rng


def bout_ids(times, gap_s):
    """Split bearings into calling bouts: a new bout starts after a silence longer than gap_s.
    Only meaningful when frogs take turns; a real chorus interleaves them (see ray_groups)."""
    ids, b = [], 0
    for i, t in enumerate(times):
        if i and t - times[i - 1] > gap_s:
            b += 1
        ids.append(b)
    return np.asarray(ids)


def ray_groups(origins, dirs, loudness=None, link_deg=3.0, place_m=0.3, loud_db=6.0):
    """Group bearings that are one frog heard from one listening place: origins within place_m of each other,
    bearings chained within link_deg, and (when given) loudness within loud_db. Does not need frogs to take turns
    the way bout_ids does, so it works in a chorus."""
    origins = np.asarray(origins, float)
    dirs = np.asarray(dirs, float)
    n = len(origins)
    br = np.arctan2(dirs[:, 1], dirs[:, 0]) if n else np.zeros(0)
    ids = -np.ones(n, int)
    cur = 0
    for i in range(n):
        if ids[i] >= 0:
            continue
        ids[i] = cur
        stack = [i]
        while stack:
            k = stack.pop()
            near = (ids < 0) & (np.hypot(origins[:, 0] - origins[k, 0], origins[:, 1] - origins[k, 1]) <= place_m)
            near &= np.abs(np.arctan2(np.sin(br - br[k]), np.cos(br - br[k]))) <= math.radians(link_deg)
            if loudness is not None:
                near &= np.abs(np.asarray(loudness, float) - float(loudness[k])) <= loud_db
            for j in np.nonzero(near)[0]:
                ids[j] = cur
                stack.append(int(j))
        cur += 1
    return ids


def _inlier_mask(ang, r, tol, max_r, groups, loud_ok=None):
    ok = (r <= max_r) & (r > 0.2)
    if loud_ok is not None:
        ok &= loud_ok
    if groups is None:
        return (ang <= tol) & ok
    m = np.zeros(len(ang), bool)
    for g in np.unique(groups):
        sel = groups == g
        if np.median(ang[sel]) <= tol:          # the group as a whole points at x
            m |= sel & (ang <= 2.5 * tol) & ok
    return m


def fix_sigma_m(x, places, sigma_rad, pose_sigma=0.05):
    """1-sigma position error (m) along the worst direction of a fix at x from one bearing per listening place,
    each `sigma_rad` noisy and taken from a place known to `pose_sigma` m. One row per place, not per bearing:
    the bearings heard at one place share their errors, so hearing more calls there does not buy accuracy.
    Grows without bound when the places see x from (nearly) the same or exactly opposite directions."""
    H = np.zeros((2, 2))
    for p in places:
        v = np.asarray(x[:2], float) - np.asarray(p[:2], float)
        r2 = max(float(v @ v), 1e-4)
        j = np.array([-v[1], v[0]]) / r2
        H += np.outer(j, j) / (sigma_rad ** 2 + pose_sigma ** 2 / r2)
    lam = float(np.linalg.eigvalsh(H)[0])
    return float('inf') if lam <= 1e-9 else 1.0 / math.sqrt(lam)


def robust_triangulate(origins, dirs, anchor, cfg, rng_seed=0, groups=None, loudness=None, anchor_loudness=None):
    """Locate ONE frog from bearings that may include calls of other frogs.

    origins (N,3), dirs (N,3 unit): every acoustic bearing heard during the hunt (map frame).
    groups (N,) optional group ids (ray_groups, or bout_ids when frogs take turns): a group is one frog, so it is
            accepted or rejected as a whole by its median angle (a neighbouring frog's calls a few degrees off
            are dropped).
    anchor: (origin, dir) of the call that started the hunt; the frog must lie along it (within
            cfg['anchor_tol_deg']), which is what ties the hunt to that frog.
    loudness (N,) optional, dB (cfg['loudness_ref_db'] = a nominal call heard at 1 m): every bearing used must be as
            loud as a single frog at that spot would be from its listening place (within loudness_spread_db),
            and that frog must be about as loud as a coqui (within loudness_gate_db). Without this, bearings of
            two frogs on opposite sides of the robot cross next to it and look like a perfect fix.
    Hypotheses are pairwise intersections of rays from different places, anchor rays first; the one most bearings
    agree with (within cfg['ray_inlier_deg']) wins and is refined by least squares on its inliers. Height is
    the median of the inliers' elevation rays at their range.
    Returns None until bearings from two places intersect along the anchor, else a dict:
      pos [x,y,z], inliers, n_origins, baseline_m, parallax_deg, rms_deg, uncertainty_m, source_level_db, level_sd_db
      (spread of the distance-corrected level between places), places, rays_per_place, inlier_mask."""
    origins = np.asarray(origins, float)
    dirs = np.asarray(dirs, float)
    n = len(origins)
    if n < 2:
        return None
    loud = None if loudness is None else np.asarray(loudness, float)
    spread = float(cfg.get('loudness_spread_db', 5.0))
    gate = float(cfg.get('loudness_gate_db', 10.0))
    ref = float(cfg.get('loudness_ref_db', 0.0))
    min_range = float(cfg.get('min_fix_range_m', 0.6))
    tol = math.radians(cfg['ray_inlier_deg'])
    a_o, a_d = np.asarray(anchor[0], float), np.asarray(anchor[1], float)
    a_tol = math.radians(cfg['anchor_tol_deg'])
    max_r = cfg['max_range_m']
    rng = np.random.default_rng(rng_seed)
    # candidate pairs: different places (>= 0.3 m apart), non-parallel
    I, J = np.triu_indices(n, 1)
    sep = np.linalg.norm(origins[I, :2] - origins[J, :2], axis=1)
    keep = sep >= 0.3
    I, J, sep = I[keep], J[keep], sep[keep]
    if len(I) == 0:
        return None
    if groups is not None:   # pairs from different groups, or same group once robot moved >= 1.0 m
        keep = (np.asarray(groups)[I] != np.asarray(groups)[J]) | (sep >= 1.0)
        I, J = I[keep], J[keep]
        if len(I) == 0:
            return None
    if len(I) > 900:   # keep every pair with a bearing of the anchoring call, sample the rest
        a_b = math.atan2(a_d[1], a_d[0])
        br = np.arctan2(dirs[:, 1], dirs[:, 0])
        is_a = (np.hypot(origins[:, 0] - a_o[0], origins[:, 1] - a_o[1]) < 0.3) & \
            (np.abs(np.arctan2(np.sin(br - a_b), np.cos(br - a_b))) <= a_tol)
        with_a = np.nonzero(is_a[I] | is_a[J])[0]
        rest = np.nonzero(~(is_a[I] | is_a[J]))[0]
        if len(with_a) > 600:
            with_a = rng.choice(with_a, 600, replace=False)
        if len(rest) > 300:
            rest = rng.choice(rest, 300, replace=False)
        sel = np.concatenate([with_a, rest])
        I, J = I[sel], J[sel]

    def _on_anchor(pt):
        va = pt - a_o[:2]
        dist = float(np.linalg.norm(va))
        if dist > max_r or dist < min_range or float(np.dot(va, a_d[:2])) <= 0:
            return False
        # half a metre of slack for pose error, but never a cone so wide it stops meaning "on this bearing"
        slack = min(math.atan2(0.5, dist), math.radians(float(cfg.get('anchor_slack_max_deg', 8.0))))
        return abs(wrap(math.atan2(va[1], va[0]) - math.atan2(a_d[1], a_d[0]))) <= a_tol + slack

    def _levels(r):
        return loud + 20.0 * np.log10(np.maximum(r, 0.35))

    def _loud_ok(r, sl):
        return np.abs(_levels(r) - sl) <= spread

    def _level_plausible(sl):
        return abs(sl - ref) <= gate

    # Two frogs on one bearing explain the bearings equally well; the one that would be about as loud as a frog wins.
    # In units of the MSAC cost: a caller prior_sd away from nominal weighs as much as one bearing that does not fit.
    prior_sd = float(cfg.get('loudness_prior_sd_db', 4.0))

    def _level_cost(sl):
        return 0.0 if sl is None else (tol * (sl - ref) / prior_sd) ** 2

    scored = []
    for i, j in zip(I, J):
        x = _intersect2d(origins[i], dirs[i], origins[j], dirs[j])
        if x is None:
            continue
        # in front of both rays and within audible range
        if np.dot(x - origins[i, :2], dirs[i, :2]) <= 0 or np.dot(x - origins[j, :2], dirs[j, :2]) <= 0:
            continue
        # on the anchor bearing
        if not _on_anchor(x):
            continue
        ang, r = _angles_to(np.r_[x, 0.0], origins, dirs)
        lok = None
        if loud is not None:
            lv = _levels(r)[[i, j]]
            if abs(lv[0] - lv[1]) > spread or not _level_plausible(float(lv.mean())):
                continue   # these two bearings cannot be the same frog at their crossing
            if anchor_loudness is not None and \
                    abs(source_level_db(anchor_loudness, np.linalg.norm(x - a_o[:2])) - lv.mean()) > spread + 1.0:
                continue
            lok = _loud_ok(r, float(lv.mean()))
        inl = _inlier_mask(ang, r, tol, max_r, groups, lok)
        # MSAC score: squared angle error, capped at the tolerance (lower is better). Unlike counting
        # inliers it prefers the point most bearings agree with tightly over one that many bearings
        # (including a neighbouring frog's) agree with loosely.
        use = r <= max_r if lok is None else (r <= max_r) & lok
        cost = float(np.sum(np.minimum(np.where(use, ang, tol), tol) ** 2))
        if loud is not None:
            cost += _level_cost(float(lv.mean()))
        if inl.sum() >= 2:
            scored.append((cost, x, inl))
    if not scored:
        return None
    # Deduplicate top pairwise seeds (>= 0.5 m apart) and refine each while enforcing the anchor
    # constraint: a distant collinear frog's rays can pass near the anchor and score well before
    # refinement, only to pull the least-squares solution off (or behind) the anchor bearing.
    scored.sort(key=lambda t: t[0])
    seeds = []
    for cost, x0, inl0 in scored:
        if all(float(np.linalg.norm(x0 - s[1])) > 0.5 for s in seeds):
            seeds.append((cost, x0, inl0))
            if len(seeds) >= 8:
                break
    best = None
    for _, x0, inl0 in seeds:
        x, inl, lok, sl = x0, inl0, None, None
        ok = True
        for _ in range(3):   # refine on inliers (angular least squares), re-select inliers
            x = _refine_angular(_ls2d(origins[inl], dirs[inl]), origins[inl], dirs[inl])
            if not _on_anchor(x):
                ok = False
                break
            ang, r = _angles_to(np.r_[x, 0.0], origins, dirs)
            if loud is not None:
                sl = float(np.median(_levels(r)[inl]))
                if not _level_plausible(sl):
                    ok = False
                    break
                if anchor_loudness is not None and \
                        abs(source_level_db(anchor_loudness, np.linalg.norm(x - a_o[:2])) - sl) > spread + 1.0:
                    ok = False
                    break
                lok = _loud_ok(r, sl)
            inl = _inlier_mask(ang, r, tol, max_r, groups, lok)
            if inl.sum() < 2:
                ok = False
                break
        if not ok or len(_distinct_places(origins[inl])) < 2:
            continue
        use = r <= max_r if lok is None else (r <= max_r) & lok
        rcost = float(np.sum(np.minimum(np.where(use, ang, tol), tol) ** 2)) + _level_cost(sl)
        if best is None or rcost < best[0]:
            best = (rcost, x, inl, ang, sl)
    if best is None:
        return None
    _, x, inl, ang, sl = best
    o_in, d_in = origins[inl], dirs[inl]
    hr = np.linalg.norm(x[None, :] - o_in[:, :2], axis=1)
    horiz = np.linalg.norm(d_in[:, :2], axis=1)
    z_rays = o_in[:, 2] + hr * d_in[:, 2] / np.maximum(horiz, 1e-6)
    # a nearly flat array measures elevation badly: only the nearest bearings say how high the frog sits
    near = hr <= max(1.5 * float(np.min(hr)), float(np.sort(hr)[min(2, len(hr) - 1)]))
    z = float(np.median(z_rays[near]))
    places = _distinct_places(o_in)
    which = [min(range(len(places)), key=lambda k: math.hypot(o[0] - places[k][0], o[1] - places[k][1])) for o in o_in]
    per_place = [which.count(k) for k in range(len(places))]
    level_sd = 0.0     # how differently loud (distance-corrected) the caller was at the places
    if loud is not None and len(places) >= 2:
        lv = _levels(np.linalg.norm(x[None, :] - origins[:, :2], axis=1))[inl]
        level_sd = float(np.std([np.mean(lv[np.asarray(which) == k]) for k in range(len(places))]))
    base = max((math.hypot(a[0] - b[0], a[1] - b[1]) for a in places for b in places), default=0.0)
    par = 0.0
    for a in places:
        for b in places:
            ua = math.atan2(a[1] - x[1], a[0] - x[0])
            ub = math.atan2(b[1] - x[1], b[0] - x[0])
            d_ab = abs(math.degrees(wrap(ua - ub)))
            # seen from exactly opposite sides the two bearings are the same line: no better than one place
            par = max(par, min(d_ab, 180.0 - d_ab))
    rms = float(np.degrees(np.sqrt(np.mean(ang[inl] ** 2))))
    sigma = math.radians(max(rms, cfg['doa_sigma_deg']))
    pose_sigma = float(cfg.get('pose_sigma_m', 0.05))
    unc = math.hypot(fix_sigma_m(x, places, sigma, pose_sigma), pose_sigma)
    return {'pos': [float(x[0]), float(x[1]), z], 'inliers': int(inl.sum()), 'n_obs': int(n),
            'n_origins': len(places), 'baseline_m': round(base, 3), 'parallax_deg': round(par, 1),
            'rms_deg': round(rms, 2), 'uncertainty_m': round(min(unc, 99.0), 3),
            'source_level_db': None if sl is None else round(sl, 1), 'level_sd_db': round(level_sd, 2),
            'rays_per_place': per_place,
            'places': [(float(p[0]), float(p[1])) for p in places], 'inlier_mask': inl}


def _distinct_places(origins, sep=0.3):
    """Distinct listening places among ray origins (first of each cluster)."""
    places = []
    for o in origins:
        if all(math.hypot(o[0] - p[0], o[1] - p[1]) > sep for p in places):
            places.append(o)
    return places


def _intersect2d(o1, d1, o2, d2):
    a = np.array([[d1[0], -d2[0]], [d1[1], -d2[1]]], float)
    det = np.linalg.det(a)
    if abs(det) < math.sin(math.radians(2.0)) * np.linalg.norm(d1[:2]) * np.linalg.norm(d2[:2]):
        return None
    t = np.linalg.solve(a, np.array([o2[0] - o1[0], o2[1] - o1[1]], float))
    return np.array([o1[0] + t[0] * d1[0], o1[1] + t[0] * d1[1]])


def _refine_angular(x, origins, dirs, iters=8):
    """Gauss-Newton on bearing-angle residuals (the quantity the microphones actually measure).
    Perpendicular-distance least squares (_ls2d) is biased toward the listeners when parallax is small;
    this removes most of that bias."""
    a_meas = np.arctan2(dirs[:, 1], dirs[:, 0])
    x = np.array(x, float)
    for _ in range(iters):
        v = x[None, :] - origins[:, :2]
        d2 = np.maximum((v ** 2).sum(1), 1e-6)
        res = np.arctan2(np.sin(np.arctan2(v[:, 1], v[:, 0]) - a_meas), np.cos(np.arctan2(v[:, 1], v[:, 0]) - a_meas))
        J = np.stack([-v[:, 1] / d2, v[:, 0] / d2], axis=1)
        H = J.T @ J + 1e-9 * np.eye(2)
        step = np.linalg.solve(H, -J.T @ res)
        x = x + step
        if np.linalg.norm(step) < 1e-4:
            break
    return x


def _ls2d(origins, dirs):
    A = np.zeros((2, 2))
    b = np.zeros(2)
    for o, d in zip(origins, dirs):
        dd = d[:2] / max(np.linalg.norm(d[:2]), 1e-9)
        P = np.eye(2) - np.outer(dd, dd)
        A += P
        b += P @ o[:2]
    return np.linalg.solve(A + 1e-9 * np.eye(2), b)


# ------------------------------------------------------------------------------- vantage point
def vantage_candidates(frog_xyz, robot_xy, kind, grid, cfg, allow_unknown=False, known=None,
                       extra_radii=None, max_cost=None):
    """Camera viewpoints around a frog, best first: [(score, (x, y, yaw_to_frog), standoff, los_clear)].
    `kind` is 'ground' or 'elevated' (from classify_height / classify_frog_height). Viewpoints farther from the frog
    than photo_max_range_m are never offered: at 640 px and 62 deg a 4.4 cm frog is ~8 px wide at 3 m. Line of sight is
    checked on the costmap (lethal cells between viewpoint and frog block the view of a frog on the
    ground); for an elevated frog low obstacles do not block, so only the trunk itself (skipped) is near it.
    allow_unknown=False keeps only viewpoints the robot has already seen to be free: next to a bush or
    cliff edge the unseen cells usually turn out to be bush or steep drop-off once the robot gets close."""
    fx, fy = frog_xyz[0], frog_xyz[1]
    standoff = cfg['standoff_elevated_m'] if kind == 'elevated' else cfg['standoff_ground_m']
    area = cfg.get('survey_area')
    margin = float(cfg.get('area_margin_m', 1.0))
    frog_ko = float(cfg.get('frog_keepout_m', 0.9))
    radii_list = cfg['vantage_extra_radii_m'] if extra_radii is None else extra_radii
    v_lethal = int(cfg['lethal_cost']) if max_cost is None else min(int(cfg['lethal_cost']), int(max_cost))
    max_range = float(cfg.get('photo_max_range_m', float('inf')))
    out = []
    for extra in radii_list:
        r = standoff + extra
        if r > max_range + 1e-6:     # a frog a few pixels wide is no photo
            continue
        for k in range(cfg['vantage_angles']):
            a = 2 * math.pi * k / cfg['vantage_angles']
            vx, vy = fx + r * math.cos(a), fy + r * math.sin(a)
            if area is not None:
                xmin, xmax, ymin, ymax = (float(v) for v in area)
                if not (xmin + margin <= vx <= xmax - margin and ymin + margin <= vy <= ymax - margin):
                    continue
            if in_frog_keepout((vx, vy), known, frog_ko):
                continue
            if grid is not None and not grid.is_free(vx, vy, cfg['clearance_m'], v_lethal,
                                                     allow_unknown=allow_unknown):
                continue
            los = True
            if grid is not None and kind == 'ground':   # only real obstacles hide a frog, not the cost around them
                los = not grid.line_blocked((vx, vy), (fx, fy), int(cfg.get('los_cost', cfg['lethal_cost'])),
                                            skip_start=cfg['clearance_m'], skip_end=cfg['los_skip_end_m'])
            yaw = math.atan2(fy - vy, fx - vx)
            terrain_w = float(cfg.get('terrain_cost_weight', 0.08))
            cell_cost = max(0, grid.cost(vx, vy)) if grid is not None else 0
            score = (0.0 if los else cfg['no_los_penalty']) + cfg['extra_radius_penalty'] * extra \
                + 0.3 * math.hypot(vx - robot_xy[0], vy - robot_xy[1]) + terrain_w * cell_cost
            out.append((score, (vx, vy, yaw), r, los))
    out.sort(key=lambda t: t[0])
    return out


def alternate_side_vantages(frog_xyz, current_xy, kind, grid, cfg, known=None, max_cost=None,
                            min_angle_sep_rad=1.75):
    """Candidate viewpoints on the opposite/orthogonal side of `frog_xyz` from `current_xy`.

    When an elevated frog (on a tree trunk bark perch or on top of an elevated platform/picnic table)
    is heard clearly at `current_xy` yet occluded in the upward camera frame by the trunk or near table
    lip, stepping around `frog_xyz` by >= `min_angle_sep_rad` (~100 deg, preferring ~180 deg opposite)
    exposes the unoccluded face of the perch.
    """
    fx, fy = float(frog_xyz[0]), float(frog_xyz[1])
    cur_ang = math.atan2(float(current_xy[1]) - fy, float(current_xy[0]) - fx)
    base = vantage_candidates(frog_xyz, current_xy, kind, grid, cfg,
                              allow_unknown=False, known=known, max_cost=max_cost)
    alt = []
    for base_score, (vx, vy, yaw), r, los in base:
        ang = math.atan2(vy - fy, vx - fx)
        sep = abs(wrap(ang - cur_ang))
        if sep < float(min_angle_sep_rad):
            continue
        # Prefer opposing azimuths (~pi rad) while still respecting standoff, LOS, and terrain cost
        opp_bonus = 1.5 * (math.pi - sep)
        alt.append((base_score + opp_bonus, (vx, vy, yaw), r, los))
    alt.sort(key=lambda t: t[0])
    return alt


def approach_points(frog_xy, robot_xy, grid, cfg, known=None, sectors=8, per_sector=3):
    """Places to drive to when no camera viewpoint around a frog is reachable yet, so the sensors map its
    surroundings: in each of `sectors` directions around the frog, up to `per_sector` seen-free spots (lattice 0.5 m,
    >= 1 m apart) within approach_max_m and outside keepout_m, nearest to the frog first (when the nearest one is a
    pocket enclosed by bush, a farther one may still be reachable). All of them nearest to the frog first. [(x, y)]"""
    if grid is None:
        return []
    fx, fy = float(frog_xy[0]), float(frog_xy[1])
    max_r = float(cfg.get('approach_max_m', 8.0))
    min_r = max(float(cfg.get('keepout_m', 1.2)), float(cfg.get('standoff_ground_m', 1.4)))
    clearance = float(cfg['clearance_m'])
    lethal = min(int(cfg['lethal_cost']), int(cfg.get('vantage_max_cost', cfg['lethal_cost'])))
    area = cfg.get('survey_area')
    margin = float(cfg.get('area_margin_m', 1.0))
    frog_ko = float(cfg.get('frog_keepout_m', 0.9))
    by_sector = collections.defaultdict(list)
    for dx in np.arange(-max_r, max_r + 1e-6, 0.5):
        for dy in np.arange(-max_r, max_r + 1e-6, 0.5):
            r = math.hypot(dx, dy)
            if r < min_r or r > max_r:
                continue
            px, py = fx + float(dx), fy + float(dy)
            if area is not None:
                xmin, xmax, ymin, ymax = (float(v) for v in area)
                if not (xmin + margin <= px <= xmax - margin and ymin + margin <= py <= ymax - margin):
                    continue
            sec = int(((math.atan2(dy, dx) + math.pi) / (2 * math.pi)) * sectors) % sectors
            by_sector[sec].append((r, (px, py)))
    out = []
    for cands in by_sector.values():
        picked = []
        for r, (px, py) in sorted(cands):
            if len(picked) >= per_sector:
                break
            if any(math.hypot(px - q[0], py - q[1]) < 1.0 for _, q in picked):
                continue
            if not grid.is_free(px, py, clearance, lethal, allow_unknown=False):
                continue
            if in_frog_keepout((px, py), known, frog_ko):
                continue
            picked.append((r, (px, py)))
        out += picked
    return [pt for _, pt in sorted(out)]


# ------------------------------------------------------------------------- staged return-home
def next_home_waypoints(robot_xy, home_xy, breadcrumbs, grid, cfg, failed=None):
    """Compute intermediate return-home waypoints inside the current rolling costmap window.

    When `home_xy` lies outside the rolling `global_costmap` window (e.g. 57 m away on the hill),
    Nav2 cannot plan directly to `home_xy`. This returns an ordered list of reachable in-window
    staging candidates [(x, y), ...] stepping along previously visited `breadcrumbs` (`good_spots`)
    that make progress toward home, plus direct rolling-window projections toward `home_xy`.
    """
    rx, ry = float(robot_xy[0]), float(robot_xy[1])
    hx, hy = float(home_xy[0]), float(home_xy[1])
    failed = failed or []
    failed_r = float(cfg.get('failed_radius_m', 1.0))
    clearance = float(cfg['clearance_m'])
    lethal = int(cfg['lethal_cost'])

    def _inside_margin(px, py, pad=1.0):
        if grid is None:
            return True
        x0 = grid.origin_x + pad
        x1 = grid.origin_x + grid.width * grid.resolution - pad
        y0 = grid.origin_y + pad
        y1 = grid.origin_y + grid.height * grid.resolution - pad
        return x0 <= px <= x1 and y0 <= py <= y1

    if _inside_margin(hx, hy, pad=0.5):
        # Try direct home first, YET still include known-free breadcrumbs and staging steps below!
        # Otherwise, if `home` is inside a large costmap (e.g. 56x50 m park) behind >1.2 m of `-1`
        # unknown cells, NavfnPlanner cuts straight across the `-1` void, `plan_length` rejects it,
        # and an early return here leaves zero fallback waypoints!
        pass

    d_home = math.hypot(hx - rx, hy - ry)
    cands = []

    def _add_cand(pt, sep=1.2):
        if any(math.hypot(pt[0] - fx, pt[1] - fy) < failed_r for fx, fy in failed):
            return False
        if all(math.hypot(pt[0] - c[0], pt[1] - c[1]) > sep for c in cands):
            cands.append((float(pt[0]), float(pt[1])))
            return True
        return False

    # 0) Direct home candidate when inside the rolling costmap window
    if _inside_margin(hx, hy, pad=0.5):
        if grid is None:
            _add_cand((hx, hy), sep=0.5)
        else:
            snapped_h = grid.nearest_free(hx, hy, clearance, lethal, max_search=1.5, allow_unknown=True)
            if snapped_h is not None:
                _add_cand(snapped_h, sep=0.5)

    # 1) Recorded breadcrumbs (`good_spots`) on known-free ground (`allow_unknown=False`) that advance toward home.
    #    When `breadcrumbs` is chronological from `home` (`breadcrumbs[0]` near `home`), cap at `idx_limit` (the
    #    earliest breadcrumb near the robot) so dead-end branches beyond the robot (e.g. an upper switchback ridge tip
    #    that happens to have smaller Euclidean `d_rem` across a cliff) can never pull the robot back into the dead end.
    if breadcrumbs:
        ordered_from_home = math.hypot(float(breadcrumbs[0][0]) - hx, float(breadcrumbs[0][1]) - hy) <= 3.0
        near_idx = [i for i, (bx, by) in enumerate(breadcrumbs)
                    if math.hypot(float(bx) - rx, float(by) - ry) <= 1.8]
        if near_idx:
            idx_limit = min(near_idx)
        else:
            idx_limit = min(range(len(breadcrumbs)),
                            key=lambda i: math.hypot(float(breadcrumbs[i][0]) - rx, float(breadcrumbs[i][1]) - ry)) + 1
        bc_pool = breadcrumbs[:idx_limit] if ordered_from_home else breadcrumbs

        bc_valid = []
        for bx, by in bc_pool:
            bx, by = float(bx), float(by)
            if not _inside_margin(bx, by, pad=1.0):
                continue
            d_step = math.hypot(bx - rx, by - ry)
            d_rem = math.hypot(hx - bx, hy - by)
            if d_step < 1.5 or d_rem >= d_home - 1.5:
                continue
            if any(math.hypot(bx - fx, by - fy) < failed_r for fx, fy in failed):
                continue
            pt = (bx, by)
            if grid is not None:
                snapped = grid.nearest_free(bx, by, clearance, lethal, max_search=2.0, allow_unknown=False)
                if snapped is None:
                    continue
                pt = snapped
            bc_valid.append((d_rem, d_step, pt))
        # 1a) Farthest along route (closest to home)
        for _, _, pt in sorted(bc_valid, key=lambda t: t[0]):
            _add_cand(pt, sep=1.5)
            if len(cands) >= 5:
                break
        # 1b) Nearest progressive step from current robot pose (follows mapped L-corridors)
        added_near = 0
        for _, _, pt in sorted(bc_valid, key=lambda t: t[1]):
            if _add_cand(pt, sep=1.5):
                added_near += 1
                if added_near >= 2:
                    break
        # 1c) Chronological trail-retrace fallback (switchbacks / U-canyons where routing back to home
        #     temporarily increases Euclidean distance `d_rem` around a hairpin while direct shortcuts cross cliffs).
        retrace_pts = []
        for i in range(min(idx_limit, len(breadcrumbs)) - 1, -1, -1):
            bx, by = float(breadcrumbs[i][0]), float(breadcrumbs[i][1])
            if not _inside_margin(bx, by, pad=1.0) or math.hypot(bx - rx, by - ry) < 1.8:
                continue
            if any(math.hypot(bx - fx, by - fy) < failed_r for fx, fy in failed):
                continue
            pt = (bx, by)
            if grid is not None:
                snapped = grid.nearest_free(bx, by, clearance, lethal, max_search=2.0, allow_unknown=False)
                if snapped is None:
                    continue
                pt = snapped
            retrace_pts.append(pt)
        # Prefer farther steps back along the driven trail first (fewer stages around a long switchback),
        # keeping immediate steps right behind them as fallback if a long jump is blocked.
        added_far_ret = 0
        for pt in reversed(retrace_pts):
            if _add_cand(pt, sep=3.0):
                added_far_ret += 1
                if added_far_ret >= 2:
                    break
        added_ret = 0
        for pt in retrace_pts:
            if _add_cand(pt, sep=2.5):
                added_ret += 1
                if added_ret >= 3:
                    break

    # 2) Known-free frontier staging point along ray toward home (bridges `-1` gaps ~4.5 m at a time)
    if grid is not None and d_home > 1.8:
        stage_pt = safe_staging_point((rx, ry), (hx, hy), grid, dict(cfg, survey_area=None), min_standoff=0.0)
        if stage_pt is not None:
            if (math.hypot(stage_pt[0] - rx, stage_pt[1] - ry) >= 1.0
                    and math.hypot(hx - stage_pt[0], hy - stage_pt[1]) < d_home - 0.8):
                _add_cand(stage_pt, sep=1.0)

    # 3) Multi-range projections toward home snapped onto known-free ground first
    if grid is not None:
        max_r = max(2.0, 0.38 * min(grid.width, grid.height) * grid.resolution)
    else:
        max_r = 15.0
    base_ang = math.atan2(hy - ry, hx - rx)
    radii = []
    for r_raw in (min(d_home, max_r), min(d_home, 9.0), min(d_home, 4.5)):
        if r_raw >= 1.5 and all(abs(r_raw - prev) > 1.2 for prev in radii):
            radii.append(r_raw)
    for step_r in radii:
        for da_deg in (0.0, 20.0, -20.0, 40.0, -40.0):
            a = base_ang + math.radians(da_deg)
            px, py = rx + step_r * math.cos(a), ry + step_r * math.sin(a)
            pt = (px, py)
            if grid is not None:
                snapped = grid.nearest_free(px, py, clearance, lethal, max_search=3.5, allow_unknown=False)
                if snapped is None:
                    continue
                pt = snapped
            _add_cand(pt, sep=1.0)

    # Last-resort fallback when entire local window is unknown (`-1`)
    if not cands:
        step_r = min(d_home, max_r)
        for da_deg in (0.0, 20.0, -20.0, 40.0, -40.0):
            a = base_ang + math.radians(da_deg)
            px, py = rx + step_r * math.cos(a), ry + step_r * math.sin(a)
            pt = (px, py)
            if grid is not None:
                snapped = grid.nearest_free(px, py, clearance, lethal, max_search=3.5, allow_unknown=True)
                if snapped is None:
                    continue
                pt = snapped
            _add_cand(pt, sep=1.0)
    return cands


# ------------------------------------------------------------------------- offline path planner
class GridPlanner:
    """8-connected A* on a Grid (lethal cells inflated by `clearance`), standing in for Nav2's planner
    in offline tests. plan() returns the path length in metres or None."""

    def __init__(self, grid, clearance, lethal, allow_unknown=True):
        self.g = grid
        blocked = grid.data >= lethal
        if not allow_unknown:
            blocked |= grid.data < 0
        r = int(math.ceil(clearance / grid.resolution))
        infl = blocked.copy()
        yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
        for dy, dx in zip(*np.nonzero(xx ** 2 + yy ** 2 <= r * r)):
            dy, dx = dy - r, dx - r
            infl |= np.roll(np.roll(blocked, dy, 0), dx, 1)
        self.blocked = infl

    def plan_path(self, start, goal):
        """Return `(length_m, [(x, y), ...])` for 8-connected A* path, or `(None, None)`."""
        g = self.g
        s, t = g.cell(*start), g.cell(*goal)
        H, W = self.blocked.shape
        if not (0 <= t[0] < W and 0 <= t[1] < H) or self.blocked[t[1], t[0]]:
            return None, None
        if not (0 <= s[0] < W and 0 <= s[1] < H):
            return None, None
        openq = [(0.0, 0.0, s)]
        best = {s: 0.0}
        parent = {}
        steps = [(1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
                 (1, 1, 1.414), (1, -1, 1.414), (-1, 1, 1.414), (-1, -1, 1.414)]
        while openq:
            _, cost, c = heapq.heappop(openq)
            if c == t:
                pts = []
                cur = c
                while cur in parent:
                    pts.append(g.world(*cur))
                    cur = parent[cur]
                pts.append(g.world(*s))
                pts.reverse()
                return cost * g.resolution, pts
            if cost > best.get(c, 1e18):
                continue
            for dx, dy, w in steps:
                n = (c[0] + dx, c[1] + dy)
                if not (0 <= n[0] < W and 0 <= n[1] < H) or self.blocked[n[1], n[0]]:
                    continue
                nc = cost + w
                if nc < best.get(n, 1e18):
                    best[n] = nc
                    parent[n] = c
                    heapq.heappush(openq, (nc + math.hypot(t[0] - n[0], t[1] - n[1]), nc, n))
        return None, None

    def plan(self, start, goal):
        length_m, _ = self.plan_path(start, goal)
        return length_m


def path_length(points):
    return float(sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(points, points[1:])))


def safe_staging_point(robot_xy, target_xy, grid, cfg, known=None, min_standoff=2.8):
    """Closest already-seen low-slope spot along `target -> robot` so sensors can map near `target`
    without ever stepping into unseen (`-1`) cliff/bush cells."""
    rx, ry = float(robot_xy[0]), float(robot_xy[1])
    tx, ty = float(target_xy[0]), float(target_xy[1])
    d = math.hypot(rx - tx, ry - ty)
    if d <= float(min_standoff) + 0.4:
        return None
    if grid is None:
        sx = tx + float(min_standoff) * (rx - tx) / d
        sy = ty + float(min_standoff) * (ry - ty) / d
        return (sx, sy)
    ux, uy = (rx - tx) / d, (ry - ty) / d
    clearance = float(cfg['clearance_m'])
    s_lethal = min(int(cfg['lethal_cost']), int(cfg.get('vantage_max_cost', 55)))
    frog_ko = float(cfg.get('frog_keepout_m', 0.9))
    area = cfg.get('survey_area')
    margin = float(cfg.get('area_margin_m', 1.0))
    for r in np.arange(float(min_standoff), d - 0.6, 0.5):
        sx, sy = tx + float(r) * ux, ty + float(r) * uy
        snap = grid.nearest_free(sx, sy, clearance, s_lethal, max_search=1.0, allow_unknown=False)
        if snap is None:
            continue
        if area is not None:
            xmin, xmax, ymin, ymax = (float(v) for v in area)
            if not (xmin + margin <= snap[0] <= xmax - margin and ymin + margin <= snap[1] <= ymax - margin):
                continue
        if in_frog_keepout(snap, known, frog_ko):
            continue
        if math.hypot(snap[0] - rx, snap[1] - ry) >= 0.6:
            return snap
    return None


def path_crosses_lethal(points, grid, lethal_cost, skip_start_m=0.45):
    """True if a planned path steps onto known cells with cost >= lethal_cost (e.g. NavfnPlanner
    cutting across non-lethal cost 65..90 red slopes in global_costmap). Skips the first
    `skip_start_m` so a robot already standing on a sloped cell can still plan out to flatter ground."""
    if grid is None or len(points) < 2:
        return False
    traveled = 0.0
    step = max(grid.resolution * 0.5, 0.05)
    for a, b in zip(points, points[1:]):
        seg = math.hypot(b[0] - a[0], b[1] - a[1])
        if traveled + seg <= skip_start_m:
            traveled += seg
            continue
        t0 = max(0.0, (skip_start_m - traveled) / max(seg, 1e-9))
        n = max(2, int(math.ceil(seg * (1.0 - t0) / step)) + 1)
        for t in np.linspace(t0, 1.0, n):
            if grid.cost(a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])) >= lethal_cost:
                return True
        traveled += seg
    return False


def path_unknown_run_m(points, grid, skip_start_m=0.35):
    """Longest contiguous stretch (metres) of unknown (`cost < 0`) cells along `points`.

    Because `NavfnPlanner` runs with `allow_unknown: true`, without this check it will plan a
    straight shortcut off an upper hill plateau across 10-20 m of unmapped (`-1`) cliff air to
    reach a station or frog on a lower trail instead of following the mapped switchback road.
    """
    if grid is None or len(points) < 2:
        return 0.0
    step = max(grid.resolution * 0.5, 0.05)
    traveled = 0.0
    cur_run = 0.0
    max_run = 0.0
    for a, b in zip(points, points[1:]):
        seg = math.hypot(b[0] - a[0], b[1] - a[1])
        if seg < 1e-6:
            continue
        n = max(1, int(math.ceil(seg / step)))
        ds = seg / n
        for k in range(n):
            u = (k + 0.5) / n
            traveled += ds
            if traveled <= skip_start_m:
                continue
            c = grid.cost(a[0] + u * (b[0] - a[0]), a[1] + u * (b[1] - a[1]))
            if c < 0:
                cur_run += ds
                if cur_run > max_run:
                    max_run = cur_run
            else:
                cur_run = 0.0
    return float(max_run)


def outside_area_m(xy, area):
    """How far (m) a point lies outside the survey area [xmin, xmax, ymin, ymax]; 0 inside it."""
    xmin, xmax, ymin, ymax = (float(v) for v in area)
    dx = max(xmin - float(xy[0]), 0.0, float(xy[0]) - xmax)
    dy = max(ymin - float(xy[1]), 0.0, float(xy[1]) - ymax)
    return math.hypot(dx, dy)


def path_leaves_area(points, area, margin, start_out=0.0):
    """True when a path goes farther than `margin` outside the survey area (or, from a start already outside, farther
    out than it started). The operator's area is a geofence: beyond it the ground may not exist at all (a void the
    sensors get no return from and the costmap only knows as unknown)."""
    limit = max(float(margin), float(start_out) + 0.05)
    return any(outside_area_m(p, area) > limit for p in points)


def inside_depth_m(xy, area):
    """How far (m) a point lies inside the survey area from its nearest edge; negative outside it."""
    xmin, xmax, ymin, ymax = (float(v) for v in area)
    x, y = float(xy[0]), float(xy[1])
    d = min(x - xmin, xmax - x, y - ymin, ymax - y)
    return d if d >= 0.0 else -outside_area_m(xy, area)


def fence_return_cmd(pose, area, inset=0.5, done_depth=0.3, speed=0.12, max_wz=0.6, k_wz=1.5):
    """Velocity (vx, wz, done) that brings a robot at or beyond the geofence back into the survey area, without Nav2.

    Regression (2026-12-02 forest run 4): homing from the east edge, each new Nav2 goal started from outside the
    fence first carried the robot a little farther out before it turned, and the runtime fence allowed each new goal
    to start 0.1 m farther out than the last; four goals later it fell off the terrain edge.
    Here the robot heads for the nearest point `inset` m inside the area, forward or in reverse, whichever needs less
    turning (reversing retraces the way it most likely came in and never makes it spin a half turn on the edge).
    Translation fades with the heading error (cos), so a large error turns it nearly on the spot first.
    `pose` is (x, y, ..., yaw) with yaw last; done once it is `done_depth` m inside."""
    x, y, yaw = float(pose[0]), float(pose[1]), float(pose[-1])
    if inside_depth_m((x, y), area) >= float(done_depth):
        return 0.0, 0.0, True
    xmin, xmax, ymin, ymax = (float(v) for v in area)
    tx = min(max(x, xmin + inset), xmax - inset) if xmax - xmin > 2 * inset else 0.5 * (xmin + xmax)
    ty = min(max(y, ymin + inset), ymax - inset) if ymax - ymin > 2 * inset else 0.5 * (ymin + ymax)
    a = math.atan2(ty - y, tx - x)
    err_f = wrap(a - yaw)
    err_r = wrap(a - yaw - math.pi)
    sign, err = (1.0, err_f) if abs(err_f) <= abs(err_r) else (-1.0, err_r)
    wz = max(-float(max_wz), min(float(max_wz), float(k_wz) * err))
    vx = sign * float(speed) * max(0.0, math.cos(err))
    return vx, wz, False


def unstick_escape_plan(pose, grid, area=None, target_xy=None, speed=0.14, max_dist=0.45,
                        min_dist=0.18, obs_cost=85, clearance=0.18):
    """Short direct-velocity escape arc `{'vx', 'wz', 'dist_m', 'end_xy'}` (or `None`) when Nav2 is
    footprint-locked against an obstacle (e.g. front bumper stopped in front of a tree so Nav2's BackUp
    and DWB reject `t = 0` even though the ground behind the robot is clear).

    Checks ONLY the *leading* bumper along each candidate reverse/forward arc so an obstacle touching
    the opposite bumper never blocks backing away into known-free (`0 <= cost < obs_cost`), inside-fence
    ground."""
    x0, y0, yaw0 = float(pose[0]), float(pose[1]), float(pose[-1])
    spd = float(speed)
    ds = 0.05
    n_steps = max(1, int(round(float(max_dist) / ds)))
    best = None
    for sign in (-1.0, 1.0):
        for wz in (0.0, 0.35, -0.35):
            xc, yc, yawc = x0, y0, yaw0
            free_d = 0.0
            end_xy = (x0, y0)
            for k in range(1, n_steps + 1):
                dt = ds / max(spd, 1e-3)
                yaw_mid = wrap(yawc + 0.5 * wz * dt)
                xc += sign * ds * math.cos(yaw_mid)
                yc += sign * ds * math.sin(yaw_mid)
                yawc = wrap(yawc + wz * dt)
                bx = xc + sign * 0.16 * math.cos(yawc)
                by = yc + sign * 0.16 * math.sin(yawc)
                if area is not None and inside_depth_m((bx, by), area) < 0.20:
                    break
                if grid is not None:
                    if grid.cost(bx, by) < 0:
                        break
                    if grid.max_cost_disc(bx, by, 0.13) >= int(obs_cost):
                        break
                free_d = k * ds
                end_xy = (xc, yc)
            if free_d < float(min_dist):
                continue
            end_cost = 0 if grid is None else max(0, grid.max_cost_disc(end_xy[0], end_xy[1], float(clearance)))
            score = 4.0 * free_d - 0.04 * end_cost + (0.25 if sign < 0 else 0.0) - 0.08 * abs(wz)
            if target_xy is not None:
                d0 = math.hypot(float(target_xy[0]) - x0, float(target_xy[1]) - y0)
                d1 = math.hypot(float(target_xy[0]) - end_xy[0], float(target_xy[1]) - end_xy[1])
                score += 0.5 * (d0 - d1)
            cand = {'vx': float(sign * spd), 'wz': float(wz), 'dist_m': round(free_d, 3),
                    'end_xy': (float(end_xy[0]), float(end_xy[1]))}
            if best is None or score > best[0]:
                best = (score, cand)
    return None if best is None else best[1]


def path_terrain_cost(points, grid, slope_weight=3.0):
    """Cost-weighted path length (metres equivalent): free flat ground (cost 0) weighs 1.0x,
    cells with cost (graded slopes, inflation around obstacles, unconfirmed steep slopes) up to (1 + slope_weight)x."""
    if grid is None or slope_weight <= 0.0:
        return path_length(points)
    total = 0.0
    for a, b in zip(points, points[1:]):
        ds = math.hypot(b[0] - a[0], b[1] - a[1])
        c = grid.cost(0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1]))
        mult = 1.0 + (slope_weight * c / 100.0 if c > 0 else 0.0)
        total += ds * mult
    return float(total)


# ----------------------------------------------------------------------------------- geodesy
EARTH_R = 6378137.0


def parse_geo_ref(text):
    """'lat,lon,map_x,map_y[,heading_deg]' of a point the operator surveyed before the mission -> tuple, '' -> None.
    This is the only source of lat/lon: the robot itself works without GPS."""
    if not text or not str(text).strip():
        return None
    v = [float(x) for x in str(text).split(',')]
    if len(v) not in (4, 5):
        raise ValueError("geo_ref must be 'lat,lon,map_x,map_y[,heading_deg]'")
    return tuple(v) if len(v) == 5 else tuple(v) + (0.0,)


def local_to_latlon(ref_lat, ref_lon, ref_xy, xy, heading_deg=0.0):
    """Map point -> WGS84, from one reference pair (a map xy whose lat/lon is known).
    Assumes map x = east, y = north rotated by heading_deg (0 in Gazebo ENU worlds). Good to cm over a
    few hundred metres."""
    dx, dy = xy[0] - ref_xy[0], xy[1] - ref_xy[1]
    h = math.radians(heading_deg)
    e = dx * math.cos(h) - dy * math.sin(h)
    n = dx * math.sin(h) + dy * math.cos(h)
    lat = ref_lat + math.degrees(n / EARTH_R)
    lon = ref_lon + math.degrees(e / (EARTH_R * math.cos(math.radians(ref_lat))))
    return lat, lon
