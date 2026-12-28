"""Robot-centric rolling 2.5D elevation map (pure numpy, ROS-free)."""

import numpy as np


class RollingElevationMap:
    """Square height grid that follows the robot in a fixed (odom) frame.

    * arrays are ``[iy, ix]``; cell (ix, iy) centre is
      ``origin + (ix + 0.5, iy + 0.5) * resolution``
    * each scan contributes the **max** height of its points per cell (so
      trunks/walls show their top) which is then fused into the map with an
      exponential filter (``alpha``) to suppress sensor noise
    * cells not refreshed for ``max_age`` seconds are forgotten
    """

    def __init__(self, length=8.0, resolution=0.05, alpha=0.4, max_age=20.0, recenter_dist=0.5):
        self.res = float(resolution)
        self.n = int(round(length / resolution))
        if self.n % 2:
            self.n += 1
        self.alpha = float(alpha)
        self.max_age = float(max_age)
        self.recenter_dist = float(recenter_dist)
        self.h = np.full((self.n, self.n), np.nan, dtype=np.float64)
        self.stamp = np.full((self.n, self.n), -np.inf, dtype=np.float64)
        self.hits = np.zeros((self.n, self.n), dtype=np.int32)
        self.origin = None  # (x, y) of the lower-left corner

    # ------------------------------------------------------------------ geometry
    @property
    def length(self):
        return self.n * self.res

    def center(self):
        return self.origin + self.length / 2.0

    def reset(self):
        self.h.fill(np.nan)
        self.stamp.fill(-np.inf)
        self.hits.fill(0)
        self.origin = None

    def cell_centers(self):
        ix = np.arange(self.n)
        xs = self.origin[0] + (ix + 0.5) * self.res
        ys = self.origin[1] + (ix + 0.5) * self.res
        return np.meshgrid(xs, ys)  # X[iy, ix], Y[iy, ix]

    def world_to_index(self, x, y):
        ix = np.floor((x - self.origin[0]) / self.res).astype(np.int64)
        iy = np.floor((y - self.origin[1]) / self.res).astype(np.int64)
        return ix, iy

    # ------------------------------------------------------------------ rolling
    def move_to(self, x, y):
        """Re-centre on (x, y) if the robot moved more than ``recenter_dist``."""
        snap = lambda v: np.floor(v / self.res) * self.res  # noqa: E731
        new_origin = np.array([snap(x) - self.length / 2.0, snap(y) - self.length / 2.0])
        if self.origin is None:
            self.origin = new_origin
            return
        if np.hypot(*(self.center() - (x, y))) < self.recenter_dist:
            return
        d = np.round((new_origin - self.origin) / self.res).astype(int)  # cells moved (dx, dy)
        self.h = self._shift(self.h, d, np.nan)
        self.stamp = self._shift(self.stamp, d, -np.inf)
        self.hits = self._shift(self.hits, d, 0)
        self.origin = self.origin + d * self.res

    def apply_frame_delta(self, T_new_from_old, rot_thresh_rad=0.015):
        """Compensate stored odom-frame cells when `global_frame <- fixed_frame` (`map <- odom`) shifts.

        `T_new_from_old = inv(T_gm_curr) @ T_gm_ref` maps pre-slip odom coordinates into current odom
        coordinates so stationary world obstacles/hillsides stay pinned to their true world positions
        (eliminating 1-2 m wheel-slip ghost walls across open corridors and pre/post-slip ground step tears).
        Pure/near-pure translation updates `self.origin` continuously in O(1) with zero resampling blur;
        accumulated yaw >= `rot_thresh_rad` (~0.86 deg) applies a nearest-cell rigid 2D warp so crisp
        step edges are preserved without ramp-blurring.
        Returns `(mode, dx, dy)` where `mode` is `'none'`, `'translated'`, or `'warped'`.
        """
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

        new_h = np.full_like(self.h, np.nan)
        new_stamp = np.full_like(self.stamp, -np.inf)
        new_hits = np.zeros_like(self.hits)
        if inb.any():
            sy = iy_src[inb]
            sx = ix_src[inb]
            new_h[inb] = self.h[sy, sx]
            new_stamp[inb] = self.stamp[sy, sx]
            new_hits[inb] = self.hits[sy, sx]
        self.h = new_h
        self.stamp = new_stamp
        self.hits = new_hits
        return 'warped', dx, dy

    def _shift(self, a, d, fill):
        dx, dy = int(d[0]), int(d[1])
        out = np.full_like(a, fill)
        n = self.n
        if abs(dx) >= n or abs(dy) >= n:
            return out
        # new[iy, ix] = old[iy + dy, ix + dx]
        out[max(0, -dy):n - max(0, dy), max(0, -dx):n - max(0, dx)] = \
            a[max(0, dy):n - max(0, -dy), max(0, dx):n - max(0, -dx)]
        return out

    # ------------------------------------------------------------------ update
    @staticmethod
    def _estimate_scan_tilt(ux, uy, dz, sx, sy, max_tilt_rad=0.055, max_dz=0.05):
        """Estimate rigid scan-to-map attitude/height offset (a*dx + b*dy + c) via 2-pass Huber IRLS.

        Cancels per-scan IMU roll/pitch jitter (0.5-1.5 deg) that otherwise creates multi-centimetre
        washboard steps between adjacent lidar rings, while ignoring local curbs/boulders/trunks.
        """
        dx = ux - float(sx)
        dy = uy - float(sy)
        # Keep plausible ground overlaps (exclude walls/trunks > 8 cm above ground)
        m = np.abs(dz) < 0.08
        if int(m.sum()) < 20:
            return 0.0, 0.0, 0.0
        # Require 2D spatial spread (reject narrow front-only depth-camera wedges where dx and 1 are collinear)
        dxm, dym = dx[m], dy[m]
        cov = np.cov(dxm, dym)
        if cov.shape != (2, 2) or float(np.linalg.eigvalsh(cov)[0]) < 0.15:
            return 0.0, 0.0, 0.0
        X = np.stack([dxm, dym, np.ones(int(m.sum()), dtype=np.float64)], axis=1)
        y = dz[m]
        w = np.ones_like(y)
        sol = np.zeros(3, dtype=np.float64)
        for _ in range(3):
            Xw = X * w[:, None]
            H = Xw.T @ X
            if abs(np.linalg.det(H)) < 1e-6:
                return 0.0, 0.0, 0.0
            sol = np.linalg.solve(H, Xw.T @ y)
            res = np.abs(y - X @ sol)
            # Huber weight with 1.5 cm transition so a real 4-5 cm curb has minimal leverage
            w = np.where(res <= 0.015, 1.0, 0.015 / np.maximum(res, 1e-6))
        a = float(np.clip(sol[0], -max_tilt_rad, max_tilt_rad))
        b = float(np.clip(sol[1], -max_tilt_rad, max_tilt_rad))
        c = float(np.clip(sol[2], -max_dz, max_dz))
        return a, b, c

    def insert(self, pts, stamp, sensor_xy=None, range_weight_scale=0.0, stabilize_attitude=False):
        """Fuse an (N, 3) array of points expressed in the map frame.

        When `sensor_xy` and `stabilize_attitude=True` are given, estimates and removes the rigid
        per-scan roll/pitch/z offset against overlapping map cells before fusing (suppresses IMU
        attitude noise without blurring curbs, trunks, or true terrain slope).
        When `range_weight_scale > 0`, per-cell fusion weight decays with horizontal distance `r`.
        """
        if self.origin is None or len(pts) == 0:
            return 0
        ix, iy = self.world_to_index(pts[:, 0], pts[:, 1])
        ok = (ix >= 0) & (iy >= 0) & (ix < self.n) & (iy < self.n) & np.isfinite(pts[:, 2])
        if not ok.any():
            return 0
        flat = iy[ok] * self.n + ix[ok]
        z = pts[ok, 2]
        order = np.argsort(flat, kind='stable')
        flat, z = flat[order], z[order]
        uniq, start = np.unique(flat, return_index=True)
        zmax = np.maximum.reduceat(z, start)
        cnt = np.diff(np.append(start, len(flat)))

        hv = self.h.ravel()
        cur = hv[uniq]
        ux = uy = None
        if sensor_xy is not None and (stabilize_attitude or range_weight_scale > 0.0):
            ux = self.origin[0] + ((uniq % self.n) + 0.5) * self.res
            uy = self.origin[1] + ((uniq // self.n) + 0.5) * self.res

        if stabilize_attitude and sensor_xy is not None:
            ov = np.isfinite(cur)
            if int(ov.sum()) >= 20:
                a, b, c = self._estimate_scan_tilt(ux[ov], uy[ov], zmax[ov] - cur[ov], sensor_xy[0], sensor_xy[1])
                zmax = zmax - (a * (ux - float(sensor_xy[0])) + b * (uy - float(sensor_xy[1])) + c)

        if sensor_xy is not None and range_weight_scale > 0.0:
            r2 = (ux - float(sensor_xy[0])) ** 2 + (uy - float(sensor_xy[1])) ** 2
            alpha_eff = self.alpha / (1.0 + r2 / (float(range_weight_scale) ** 2))
            alpha_eff = np.maximum(alpha_eff, min(self.alpha, 0.08))
        else:
            alpha_eff = self.alpha
        new = np.where(np.isfinite(cur), cur + alpha_eff * (zmax - cur), zmax)
        hv[uniq] = new
        self.stamp.ravel()[uniq] = stamp
        self.hits.ravel()[uniq] += cnt.astype(np.int32)
        return len(uniq)

    def ground_height_at(self, x, y, normal=None, r_min=0.18, r_max=0.65, min_cells=15):
        """Robustly estimate the map's ground elevation directly under (x, y) from a nearby ring.

        Projects surrounding known map heights back to (x, y) along the robot's ground plane and
        takes the median (immune to adjacent trunks/bushes), allowing 2D-odometry z_est to stay
        anchored to the elevation map without open-loop drift on rolling terrain and side-slopes.
        """
        if self.origin is None:
            return None
        X, Y = self.cell_centers()
        r2 = (X - float(x)) ** 2 + (Y - float(y)) ** 2
        m = np.isfinite(self.h) & (r2 >= float(r_min) ** 2) & (r2 <= float(r_max) ** 2)
        if int(m.sum()) < int(min_cells):
            return None
        z_proj = self.h[m]
        if normal is not None and float(normal[2]) > 0.5:
            z_proj = z_proj + (float(normal[0]) * (X[m] - float(x)) +
                               float(normal[1]) * (Y[m] - float(y))) / float(normal[2])
        return float(np.median(z_proj))

    def set_footprint(self, x, y, z, radius, stamp, normal=None):
        """Mark cells under the robot as ground: the plane the robot stands on, through (x, y, z) with
        the robot's up axis `normal` (flat if None). A flat disc on a side slope is centimetres off the
        real ground at its rim, which reads as a step ring and left a lethal trail behind the robot."""
        if self.origin is None:
            return
        X, Y = self.cell_centers()
        m = (X - x) ** 2 + (Y - y) ** 2 <= radius ** 2
        zp = np.full(int(m.sum()), z, dtype=float)
        if normal is not None and normal[2] > 0.5:
            zp = z - (normal[0] * (X[m] - x) + normal[1] * (Y[m] - y)) / normal[2]
        # Only fill unknown (NaN) cells or LOWER impossible obstacles sticking > 3 cm ABOVE the
        # robot's underside; never RAISE clean measured ground into a fake step plateau when z_est drifts.
        cur = self.h[m]
        keep = np.isfinite(cur) & (cur <= zp + 0.03) & (cur >= zp - 0.15)
        self.h[m] = np.where(keep, cur, zp)
        self.stamp[m] = stamp

    def expire(self, now):
        old = (now - self.stamp) > self.max_age
        self.h[old] = np.nan
        self.hits[old] = 0


class MotionClock:
    """Monotonic clock that advances only while the robot translates or rotates.

    A 16-ring lidar standing still only refreshes cells along its discrete rings (>= 0.85 m) and the
    depth camera only sees a forward wedge, so expiring `RollingElevationMap` against wall/sim time
    erased 85-95% of known terrain and real obstacles around the robot during 15-45 s acoustic listening
    stops. Because static terrain in `odom` only goes stale from odometry drift accumulated during motion,
    aging cells against `MotionClock` preserves the full local map while stationary and expires transient
    artifacts normally once the robot drives or turns."""

    def __init__(self, min_dist=0.01, min_yaw=0.015, max_step=0.5):
        self.min_dist = float(min_dist)
        self.min_yaw = float(min_yaw)
        self.max_step = float(max_step)
        self.time = 0.0
        self._anchor = None   # (x, y, yaw, stamp)

    def update(self, x, y, yaw, stamp):
        x, y, yaw, stamp = float(x), float(y), float(yaw), float(stamp)
        if self._anchor is None or stamp < self._anchor[3] - 2.0:
            self._anchor = (x, y, yaw, stamp)
            return self.time
        ax, ay, ayaw, at = self._anchor
        if stamp <= at:
            return self.time
        dyaw = abs(float(np.arctan2(np.sin(yaw - ayaw), np.cos(yaw - ayaw))))
        if np.hypot(x - ax, y - ay) >= self.min_dist or dyaw >= self.min_yaw:
            self.time += min(stamp - at, self.max_step)
            self._anchor = (x, y, yaw, stamp)
        elif stamp - at > self.max_step:
            self._anchor = (ax, ay, ayaw, stamp - self.max_step)
        return self.time


class RollingCostGrid:
    """Coarse persistent rolling cost grid (int8, -1 unknown, 0..max_cost or 100) for Nav2 global_costmap.

    Accumulates untraversable-slope / drop-off costs across a wide area (e.g. 110 m @ 0.20 m) so Nav2's
    global planner remembers steep hillsides it has left behind. Single-scan observations are
    capped at `max_cost` (90, non-lethal) to reject transient flicker, while persistently confirmed
    lethal slopes/drop-offs (`lethal_mask` seen >= `lethal_confirm_hits` updates) graduate to 100 so
    NavfnPlanner routes around cliffs instead of planning straight across them; re-observing moderate
    terrain automatically clears `lethal_hits` back below `max_cost`.

    Driven-road provenance (`driven_ok`): cells the rover physically drove/stood over while safely
    grounded (`mark_driven`) cannot be graduated to lethal `100` by noisy far-range slope scans and
    stay capped at `<= min(max_cost, driven_max_cost)` so already-driven ~20 deg shelves stay passable
    for exploration and `HOME` return (real rigid obstacles still mark via Nav2 ObstacleLayer / tactile
    hazards).
    """

    def __init__(self, length=110.0, resolution=0.20, recenter_dist=5.0, alpha=0.5, max_cost=90,
                 lethal_confirm_hits=4, driven_max_cost=78):
        self.res = float(resolution)
        self.n = int(round(length / resolution))
        if self.n % 2:
            self.n += 1
        self.recenter_dist = float(recenter_dist)
        self.alpha = float(alpha)
        self.max_cost = int(np.clip(max_cost, 1, 95))
        self.lethal_confirm_hits = max(0, int(lethal_confirm_hits))
        self.driven_max_cost = int(np.clip(driven_max_cost, 1, self.max_cost))
        self.data = np.full((self.n, self.n), -1, dtype=np.int8)
        self.lethal_hits = np.zeros((self.n, self.n), dtype=np.uint8)
        self.driven_ok = np.zeros((self.n, self.n), dtype=bool)
        self.origin = None

    @property
    def length(self):
        return self.n * self.res

    def center(self):
        return self.origin + self.length / 2.0

    def reset(self):
        self.data.fill(-1)
        self.lethal_hits.fill(0)
        self.driven_ok.fill(False)
        self.origin = None

    def clear_lethals(self, keep_below=65):
        """Clear confirmed/unconfirmed lethal & high-slope marks (`>= keep_below`) back to `-1` unknown
        and zero `lethal_hits`, while preserving mapped low-slope drivable trail memory (`< keep_below`)
        and persistent `driven_ok` road provenance."""
        self.lethal_hits.fill(0)
        if keep_below <= 0:
            self.data.fill(-1)
        else:
            self.data[self.data >= int(keep_below)] = -1

    def mark_driven(self, rx, ry, radius=0.22):
        """Mark cells within `radius` of `(rx, ry)` as physically driven while safely grounded.

        Prevents noisy far-range slope scans from graduating the already-driven corridor to lethal
        `100` (H7/H8/H10/H11 red-box trap) and immediately lowers any existing slope cost in those
        cells to `<= driven_max_cost` (unknown `-1` cells are left untouched until observed).
        Returns the number of cells marked.
        """
        if self.origin is None:
            return 0
        rx, ry, r = float(rx), float(ry), float(radius)
        if r <= 0.0:
            return 0
        ix = int(np.floor((rx - self.origin[0]) / self.res))
        iy = int(np.floor((ry - self.origin[1]) / self.res))
        k = max(0, int(np.ceil(r / self.res)))
        x0, x1 = max(0, ix - k), min(self.n, ix + k + 1)
        y0, y1 = max(0, iy - k), min(self.n, iy + k + 1)
        if x0 >= x1 or y0 >= y1:
            return 0
        yy, xx = np.mgrid[y0:y1, x0:x1]
        cx = self.origin[0] + (xx + 0.5) * self.res
        cy = self.origin[1] + (yy + 0.5) * self.res
        disc = (cx - rx) ** 2 + (cy - ry) ** 2 <= r * r
        cap = np.int8(min(self.max_cost, self.driven_max_cost))
        if not disc.any():
            if 0 <= ix < self.n and 0 <= iy < self.n:
                self.driven_ok[iy, ix] = True
                self.lethal_hits[iy, ix] = 0
                if self.data[iy, ix] > cap:
                    self.data[iy, ix] = cap
                return 1
            return 0
        sub_drv = self.driven_ok[y0:y1, x0:x1]
        sub_hits = self.lethal_hits[y0:y1, x0:x1]
        sub_data = self.data[y0:y1, x0:x1]
        sub_drv[disc] = True
        sub_hits[disc] = 0
        high = disc & (sub_data > cap)
        sub_data[high] = cap
        return int(disc.sum())

    def move_to(self, x, y):
        snap = lambda v: np.floor(v / self.res) * self.res  # noqa: E731
        new_origin = np.array([snap(x) - self.length / 2.0, snap(y) - self.length / 2.0])
        if self.origin is None:
            self.origin = new_origin
            return
        if np.hypot(*(self.center() - (x, y))) < self.recenter_dist:
            return
        d = np.round((new_origin - self.origin) / self.res).astype(int)
        dx, dy = int(d[0]), int(d[1])
        n = self.n
        out = np.full((n, n), -1, dtype=np.int8)
        out_hits = np.zeros((n, n), dtype=np.uint8)
        out_drv = np.zeros((n, n), dtype=bool)
        if abs(dx) < n and abs(dy) < n:
            sl_dst = (slice(max(0, -dy), n - max(0, dy)), slice(max(0, -dx), n - max(0, dx)))
            sl_src = (slice(max(0, dy), n - max(0, -dy)), slice(max(0, dx), n - max(0, -dx)))
            out[sl_dst] = self.data[sl_src]
            out_hits[sl_dst] = self.lethal_hits[sl_src]
            out_drv[sl_dst] = self.driven_ok[sl_src]
        self.data = out
        self.lethal_hits = out_hits
        self.driven_ok = out_drv
        self.origin = self.origin + d * self.res

    def update_from_local(self, X, Y, local_cost, lethal_mask=None, hard_lethal_mask=None):
        """Fuse known cells of a local cost grid into the coarse persistent cost grid.

        When ``hard_lethal_mask`` is provided (e.g. confirmed semantic ``water_hazard``),
        those cells bypass ``driven_ok`` protection so water can still graduate to permanent
        global ``100`` lethal, while safely driven dry roads keep ``driven_ok`` protection.
        """
        if self.origin is None:
            return 0
        known = local_cost >= 0
        if not known.any():
            return 0
        xs = X[known]
        ys = Y[known]
        vals = np.clip(local_cost[known].astype(np.float32), 0.0, float(self.max_cost))
        l_vals = lethal_mask[known].astype(np.float32) if lethal_mask is not None else None
        hl_vals = hard_lethal_mask[known].astype(np.float32) if hard_lethal_mask is not None else None
        ix = np.floor((xs - self.origin[0]) / self.res).astype(np.int64)
        iy = np.floor((ys - self.origin[1]) / self.res).astype(np.int64)
        ok = (ix >= 0) & (iy >= 0) & (ix < self.n) & (iy < self.n)
        if not ok.any():
            return 0
        flat = iy[ok] * self.n + ix[ok]
        vals = vals[ok]
        uniq, inv = np.unique(flat, return_inverse=True)
        sums = np.bincount(inv, weights=vals)
        cnts = np.bincount(inv)
        mean_v = sums / np.maximum(cnts, 1)
        dv = self.data.ravel()
        hv = self.lethal_hits.ravel()
        drv_v = self.driven_ok.ravel()
        drv_u = drv_v[uniq]
        hard_lethal_u = np.zeros(len(uniq), dtype=bool)
        if hl_vals is not None:
            hl_frac = np.bincount(inv, weights=hl_vals[ok]) / np.maximum(cnts, 1)
            hard_lethal_u = hl_frac >= 0.5
        effective_drv = drv_u & (~hard_lethal_u)

        cur = dv[uniq]
        # When previously graduated to 100, blend from max_cost once non-lethal ground is observed
        cur_base = np.minimum(cur.astype(np.float32), float(self.max_cost))
        blended = np.where(cur >= 0, cur_base + self.alpha * (mean_v - cur_base), mean_v)
        out_cost = np.clip(np.round(blended), 0, self.max_cost).astype(np.int8)

        if self.lethal_confirm_hits > 0:
            clear_m = mean_v < max(float(self.max_cost) - 10.0, 50.0)
            hits_u = hv[uniq].astype(np.int32)
            hits_u = np.where(clear_m, 0, hits_u)
            if l_vals is not None:
                l_frac = np.bincount(inv, weights=l_vals[ok]) / np.maximum(cnts, 1)
                hits_u = np.where(l_frac >= 0.5, np.minimum(hits_u + 1, 255), hits_u)
            # Driven-road provenance protects dry roads from noisy slope scans, but NOT confirmed hard lethals (water)
            cap_hits = max(0, self.lethal_confirm_hits - 1)
            hits_u = np.where(effective_drv, np.minimum(hits_u, cap_hits), hits_u)
            hv[uniq] = hits_u.astype(np.uint8)
            graduated = hv[uniq] >= self.lethal_confirm_hits
            out_cost = np.where(graduated, np.int8(100), out_cost)
            # Once confirmed hard-lethal (e.g. water), clear stale driven_ok provenance on those cells
            revoke = hard_lethal_u & graduated
            if revoke.any():
                drv_v[uniq[revoke]] = False

        cap_cost = np.int8(min(self.max_cost, self.driven_max_cost))
        out_cost = np.where(effective_drv & (out_cost > cap_cost), cap_cost, out_cost)
        dv[uniq] = out_cost
        return len(uniq)


def robot_tilt_deg(T_fr=None, imu_rp=None):
    """Conservative total inclination (deg) from a 3D pose matrix `T_fr` and/or `(roll, pitch)` rad.

    Returns the maximum available tilt across inputs, or `None` when neither attitude source is present.
    """
    tilts = []
    if T_fr is not None:
        uz = float(np.clip(T_fr[2, 2], -1.0, 1.0))
        tilts.append(float(np.degrees(np.arccos(uz))))
    if imu_rp is not None:
        r, p = float(imu_rp[0]), float(imu_rp[1])
        uz_imu = float(np.clip(np.cos(r) * np.cos(p), -1.0, 1.0))
        tilts.append(float(np.degrees(np.arccos(uz_imu))))
    return max(tilts) if tilts else None


def transform_xy_grid(T_gm, X, Y, rx, ry):
    """Transform 2D cell-center grids `(X, Y)` and robot `(rx, ry)` from `fixed_frame` (`odom`)
    into `global_frame` (`map`) via 4x4 homogeneous transform `T_gm` (`map <- odom`).

    Pinning `RollingCostGrid` in `map` frame while keeping the high-resolution `RollingElevationMap`
    in smooth `odom` frame prevents wheel-odometry drift corrections (`map -> odom`) from rotating
    or shifting previously explored global cells away from their true world coordinates.
    """
    if T_gm is None:
        return X, Y, float(rx), float(ry)
    c00, c01, tx = float(T_gm[0, 0]), float(T_gm[0, 1]), float(T_gm[0, 3])
    c10, c11, ty = float(T_gm[1, 0]), float(T_gm[1, 1]), float(T_gm[1, 3])
    Xg = c00 * X + c01 * Y + tx
    Yg = c10 * X + c11 * Y + ty
    rx_g = c00 * float(rx) + c01 * float(ry) + tx
    ry_g = c10 * float(rx) + c11 * float(ry) + ty
    return Xg, Yg, rx_g, ry_g


def anchor_height_step(z_map, zr, max_step=0.02, gain=0.25, max_mismatch=3.0,
                       fast_thresh=None, fast_gain=0.85, fast_max_step=0.35):
    """Compute bounded per-scan height-anchor correction `dz` toward surrounding ground `z_map`.

    Unlike a hard `< 0.20 m` gate (which permanently unhooks `z_fix` if a steep slip or map
    expiry creates a >= 20 cm offset), this smoothly reconverges up to `max_mismatch` while
    clamping normal ripple to `+-max_step`. When `fast_thresh` is set and `|z_map - zr| >= fast_thresh`
    (e.g. rapid 3D EKF `odom.z` climb during uphill wheelspin), uses `(fast_gain, fast_max_step)` so
    incoming scans are re-anchored before stamping fake >4.5 cm steps onto open ground.
    """
    if z_map is None or not np.isfinite(z_map) or not np.isfinite(zr):
        return 0.0
    err = float(z_map) - float(zr)
    if abs(err) >= float(max_mismatch):
        return 0.0
    if fast_thresh is not None and abs(err) >= float(fast_thresh):
        return float(np.clip(float(fast_gain) * err, -float(fast_max_step), float(fast_max_step)))
    return float(np.clip(float(gain) * err, -float(max_step), float(max_step)))


def height_shift(T_fr, T_tf, odom_2d):
    """How much lower the published terrain must be than the internal map, so that it fits the TF the viewer and Nav2 see.
    With 3D odometry the map keeps its own (drift-free) height and the difference is the odometry's drift. With 2D odometry
    (flat TF) there is no height in the TF to fit; the map is published as it is."""
    return 0.0 if odom_2d else float(T_fr[2, 3] - T_tf[2, 3])
