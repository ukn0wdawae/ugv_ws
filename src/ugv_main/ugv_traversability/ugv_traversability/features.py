"""Pure-numpy terrain feature extraction on a 2.5D elevation grid.

Everything here is ROS-free so it can be unit-tested on any machine.

Grid convention: arrays are indexed ``[iy, ix]`` (row = y), exactly like
``nav_msgs/OccupancyGrid.data`` reshaped to ``(height, width)``.  Unknown cells
are ``NaN``.
"""

from dataclasses import dataclass

import numpy as np

try:
    import cv2
except ImportError:
    cv2 = None

try:
    from . import _terrain_native
except ImportError:  # Pure NumPy remains available before a colcon build.
    _terrain_native = None


@dataclass
class TraversabilityParams:
    """Thresholds default to the Waveshare UGV Rover / ugv_pro_audio geometry.

    wheel radius 0.040 m, chassis clearance 0.060 m, wheel base 0.171 m,
    track 0.175 m, mu(rubber/ground) ~0.75.

    Only elevation counts; surface texture (roughness) and small dents are never scored. An elevation change the
    robot cannot drive (a slope at or above ``slope_critical_deg``, a step at or above ``step_critical``, a
    drop-off) is lethal (100). Drivable ground costs 0 up to ``slope_safe_deg`` and then ramps with the slope up to
    ``slope_max_cost``, so plans and goals keep off the foothill border instead of hugging the lethal edge.
    """

    resolution: float = 0.05          # m / cell
    plane_radius: float = 0.15        # half window for the slope plane fit (m)
    step_radius: float = 0.10         # half window for step detection (m)
    step_outlier_trim: int = 0        # trim k highest/lowest cells in step window when >= 2k+3 cells valid
    min_valid_ratio: float = 0.30     # fraction of window cells needed for a plane fit
    # A window whose measured cells lie along one line (a single lidar ring at 2-4 m) cannot tell a slope or a
    # step from the ring's own noise: the slope across the ring is undetermined and a few cells along the arc
    # decide the "step". Such windows are not evaluated (the cell stays unknown until more of it is seen).
    min_step_cells: int = 6           # measured cells needed in the step window before a step is evaluated
    min_support_spread_m: float = 0.035  # std (m) of the measured cells across their main direction

    slope_safe_deg: float = 12.0      # up to here: drivable, cost 0
    slope_critical_deg: float = 25.0  # at/above: lethal
    slope_max_cost: int = 82          # cost reached just below slope_critical_deg (graded from slope_safe_deg)
    step_critical: float = 0.045      # m (~ wheel radius) at/above: lethal; below: drivable, cost 0

    # Far-field multi-ring 3D lidar plane fit & collinear ring-gap bridging (2.0..4.5 m beyond depth camera)
    far_plane_radius: float = 0.55        # coarse plane half-window bridging adjacent lidar rings (0 disables)
    far_min_cells: int = 12               # minimum valid cells in coarse multi-ring window
    far_min_spread_m: float = 0.09        # minimum 2D minor-axis std (m) so single 1D rings stay unknown (-1)
    far_max_residual_m: float = 0.030     # max residual std (m) of the coarse fit: the rings must lie on one plane
    ring_bridge_max_gap_m: float = 1.60   # max unobstructed radial gap (m) between collinear smooth ground rings

    # Negative-obstacle / downhill drop-off & convex-rollover detection
    dropoff_min_depth: float = 0.12       # minimum height drop across an occluded gap to flag a drop-off (m)
    dropoff_max_range: float = 4.5        # max sensor radius for radial gap-bridging drop checks (m)
    convex_horizon_range: float = 1.8     # near-field radius where convex downhill occlusion rims are extrapolated (m)
    convex_min_slope_deg: float = 12.0    # minimum inward downhill radial slope before extrapolating convex rollover


def _box_sum(a, k):
    """Sum of ``a`` over a (2k+1)x(2k+1) window centred on every cell (zero padded)."""
    w = 2 * k + 1
    if cv2 is not None and a.dtype == np.float64:
        # Match the NumPy vertical-then-horizontal summation order.
        padded = cv2.copyMakeBorder(a.T, k, k, k, k, cv2.BORDER_CONSTANT, value=0)
        c = cv2.integral(padded, sdepth=cv2.CV_64F).T
    else:
        c = np.zeros((a.shape[0] + w, a.shape[1] + w))
        c[k + 1:k + 1 + a.shape[0], k + 1:k + 1 + a.shape[1]] = a
        np.cumsum(c, axis=0, out=c)
        np.cumsum(c, axis=1, out=c)
    return c[w:, w:] - c[:-w, w:] - c[w:, :-w] + c[:-w, :-w]


def _shift(a, dy, dx, fill=np.nan):
    """out[y, x] = a[y + dy, x + dx] (NaN outside)."""
    out = np.full_like(a, fill)
    ny, nx = a.shape
    ys = slice(max(0, -dy), min(ny, ny - dy))
    xs = slice(max(0, -dx), min(nx, nx - dx))
    ys2 = slice(max(0, dy), min(ny, ny + dy))
    xs2 = slice(max(0, dx), min(nx, nx + dx))
    out[ys, xs] = a[ys2, xs2]
    return out


def _min_spread(S1, Sx, Sy, Sxx, Syy, Sxy):
    """Std of the measured cells' coordinates across their main direction (smallest eigenvalue of the 2x2
    coordinate covariance, square-rooted), from window sums. ~0 when the cells lie along one line."""
    n = np.maximum(S1, 1.0)
    cxx = Sxx / n - (Sx / n) ** 2
    cyy = Syy / n - (Sy / n) ** 2
    cxy = Sxy / n - (Sx / n) * (Sy / n)
    half_tr = 0.5 * (cxx + cyy)
    det = cxx * cyy - cxy * cxy
    lam = half_tr - np.sqrt(np.maximum(half_tr * half_tr - det, 0.0))
    return np.sqrt(np.maximum(lam, 0.0))


def _cell_coords(shape, res):
    ny, nx = shape
    X = (np.arange(nx) - nx / 2.0)[None, :] * res * np.ones((ny, 1))
    Y = (np.arange(ny) - ny / 2.0)[:, None] * res * np.ones((1, nx))
    return X, Y


def window_support(h, res, radius):
    """(count, spread_m) of the measured cells in the (2k+1)^2 window around every cell (see _min_spread)."""
    k = max(1, int(round(radius / res)))
    V = np.isfinite(h).astype(np.float64)
    X, Y = _cell_coords(h.shape, res)
    S1 = _box_sum(V, k)
    return S1, _min_spread(S1, _box_sum(V * X, k), _box_sum(V * Y, k), _box_sum(V * X * X, k),
                           _box_sum(V * Y * Y, k), _box_sum(V * X * Y, k))


def fit_planes(h, res, radius, min_valid_ratio, min_spread=0.0, min_cells=4, with_residual=False, only=None):
    """Least-squares plane z = a*x + b*y + c around every cell.

    Returns (a, b, z_fit_at_centre, ok_mask). Uses integral images so cost is O(N) regardless of window size.
    A cell is ok when its window holds enough measured cells (min_valid_ratio) and they spread at least
    `min_spread` metres across their main direction (cells along one line leave the slope across it undetermined).
    With `with_residual` the std of the plane residual is returned as a fifth value (a check that a coarse window
    really is one plane; it is never scored as surface roughness). `only` limits the fit to a mask of cells.
    """
    k = max(1, int(round(radius / res)))
    V = np.isfinite(h).astype(np.float64)
    Z = np.where(V > 0, h, 0.0).astype(np.float64)
    # local metric coordinates; the plane solve is translation-invariant so use
    # coordinates relative to the grid centre for conditioning
    X, Y = _cell_coords(h.shape, res)
    S1 = _box_sum(V, k)
    Sx = _box_sum(V * X, k)
    Sy = _box_sum(V * Y, k)
    Sxx = _box_sum(V * X * X, k)
    Syy = _box_sum(V * Y * Y, k)
    Sxy = _box_sum(V * X * Y, k)

    need = min_valid_ratio * (2 * k + 1) ** 2
    ok = (S1 >= max(need, float(min_cells))) & (V > 0)
    if only is not None:
        ok &= only
    if min_spread > 0.0:
        ok &= _min_spread(S1, Sx, Sy, Sxx, Syy, Sxy) >= float(min_spread)
    a = np.full(h.shape, np.nan)
    b = np.full(h.shape, np.nan)
    zc = np.full(h.shape, np.nan)
    resid = np.full(h.shape, np.nan)
    idx = np.nonzero(ok)
    if idx[0].size:
        Sz = _box_sum(Z, k)[idx]
        Sxz = _box_sum(X * Z, k)[idx]
        Syz = _box_sum(Y * Z, k)[idx]
        n, sx, sy = S1[idx], Sx[idx], Sy[idx]
        mx, my, mz = sx / n, sy / n, Sz / n
        # Normal equations centred on the window mean: a 2x2 system with a closed-form solution
        cxx, cyy, cxy = Sxx[idx] - sx * mx, Syy[idx] - sy * my, Sxy[idx] - sx * my
        cxz, cyz = Sxz - sx * mz, Syz - sy * mz
        det = cxx * cyy - cxy * cxy
        good = np.abs(n * det) > 1e-12
        d = np.where(good, det, 1.0)
        ai = np.where(good, (cyy * cxz - cxy * cyz) / d, np.nan)
        bi = np.where(good, (cxx * cyz - cxy * cxz) / d, np.nan)
        a[idx], b[idx] = ai, bi
        zc[idx] = mz + ai * (X[idx] - mx) + bi * (Y[idx] - my)
        if with_residual:
            czz = _box_sum(Z * Z, k)[idx] - Sz * mz
            resid[idx] = np.sqrt(np.clip(czz - ai * cxz - bi * cyz, 0, None) / n)
        bad = ~good
        if bad.any():
            ok[tuple(i[bad] for i in idx)] = False
    return (a, b, zc, ok, resid) if with_residual else (a, b, zc, ok)


def robust_gradient(h, res, radius, decimate=2):
    """Median of the finite-difference gradients in a window around every cell.

    Unlike a least-squares plane, the median ignores the few large differences
    produced by a curb/step, so it recovers the *underlying* terrain slope next
    to a discontinuity.  Returns (gx, gy) in m/m (NaN where unknown).

    The underlying slope varies slowly, so the median is evaluated on every
    ``decimate``-th cell in each direction and copied to its neighbours
    (~decimate^2 faster; the median is by far the most expensive feature).
    """
    from numpy.lib.stride_tricks import sliding_window_view as swv
    k = max(1, int(round(radius / res)))
    q = max(1, int(decimate))
    if _terrain_native is not None and h.dtype == np.float64 and h.ndim == 2:
        return _terrain_native.robust_gradient(h, res, k, q)
    ny, nx = h.shape
    gx = np.full(h.shape, np.nan)
    gy = np.full(h.shape, np.nan)
    gx[:, :-1] = (h[:, 1:] - h[:, :-1]) / res
    gy[:-1, :] = (h[1:, :] - h[:-1, :]) / res
    valid = np.isfinite(h)
    # evaluation centres: the decimated lattice, wherever any cell of its q x q block is known
    blk = np.zeros(((ny + q - 1) // q, (nx + q - 1) // q), dtype=bool)
    for dy in range(q):
        for dx in range(q):
            v = valid[dy::q, dx::q]
            blk[:v.shape[0], :v.shape[1]] |= v
    out = []
    for g in (gx, gy):
        p = np.pad(g, k, mode='constant', constant_values=np.nan)
        w = swv(p, (2 * k + 1, 2 * k + 1))[::q, ::q][blk].reshape(-1, (2 * k + 1) ** 2)
        # NaN-aware median via sort (NaNs sort last) - ~4x faster than nanmedian
        s = np.sort(w, axis=1)
        n = np.isfinite(s).sum(axis=1)
        lo = np.clip((n - 1) // 2, 0, None)
        hi = np.clip(n // 2, 0, None)
        rows = np.arange(len(s))
        med = 0.5 * (s[rows, lo] + s[rows, hi])
        med[n == 0] = np.nan
        coarse = np.full(blk.shape, np.nan)
        coarse[blk] = med
        o = np.repeat(np.repeat(coarse, q, axis=0), q, axis=1)[:ny, :nx]
        o[~valid] = np.nan
        out.append(o)
    return out[0], out[1]


def step_heights(h, res, radius, gx, gy, trim=0, min_cells=0, min_spread=0.0):
    """Spread of slope-corrected heights within the step window.

    For every centre cell the neighbours' heights are corrected by the robust
    local gradient (``gx``, ``gy``) and the spread (max - min, or trimmed spread
    when ``trim > 0`` and enough cells are valid) of what remains is the step a
    wheel has to climb.  Smooth slopes give ~0, a curb gives ~its full height
    even on a slope, while single-cell attitude/lidar spikes are rejected when
    ``trim >= 1``.  Where no gradient is available the raw spread is used.
    Windows with fewer than ``min_cells`` measured cells, or whose cells spread less than ``min_spread`` metres
    across their main direction (one lidar ring), give NaN: a handful of cells along one arc measure the ring's
    noise and the ground's undulation, not a step.
    """
    k = max(1, int(round(radius / res)))
    weak = None
    if min_cells > 0 or min_spread > 0.0:
        cnt_w, spread_w = window_support(h, res, radius)
        weak = (cnt_w < int(min_cells)) | (spread_w < float(min_spread))
    trim = max(0, int(trim))
    if (_terrain_native is not None and trim <= 1 and h.ndim == 2
            and h.dtype == gx.dtype == gy.dtype == np.float64):
        step = _terrain_native.step_heights(h, res, k, gx, gy, trim)
        if weak is not None:
            step[weak] = np.nan
        return step
    gxx = np.nan_to_num(gx)
    gyy = np.nan_to_num(gy)
    if trim <= 1:
        # Running two smallest / two largest corrected heights over the window, on the measured cells only: the same
        # result as sorting every window, without the sort (this runs on every published map).
        step = np.full(h.shape, np.nan)
        iy, ix = np.nonzero(np.isfinite(h))
        if iy.size:
            hp = np.pad(h, k, mode='constant', constant_values=np.nan)
            wp = hp.shape[1]
            hp = hp.ravel()
            centre = (iy + k) * wp + (ix + k)
            gxi, gyi = gxx[iy, ix], gyy[iy, ix]
            lo1, lo2 = np.full(iy.size, np.inf), np.full(iy.size, np.inf)
            hi1, hi2 = np.full(iy.size, -np.inf), np.full(iy.size, -np.inf)
            cnt = np.zeros(iy.size, dtype=np.int32)
            for dy in range(-k, k + 1):
                for dx in range(-k, k + 1):
                    r = hp.take(centre + (dy * wp + dx)) - res * (gxi * dx + gyi * dy)
                    f = np.isfinite(r)
                    cnt += f
                    lo = np.where(f, r, np.inf)
                    hi = np.where(f, r, -np.inf)
                    np.minimum(lo2, np.maximum(lo1, lo), out=lo2)
                    np.minimum(lo1, lo, out=lo1)
                    np.maximum(hi2, np.minimum(hi1, hi), out=hi2)
                    np.maximum(hi1, hi, out=hi1)
            enough = cnt >= 2
            spread = np.full(iy.size, np.nan)
            spread[enough] = hi1[enough] - lo1[enough]
            if trim == 1:
                t = cnt >= 5
                spread[t] = hi2[t] - lo2[t]
            step[iy, ix] = spread
        if weak is not None:
            step[weak] = np.nan
        return step

    w = 2 * k + 1
    stack = np.empty((w * w, h.shape[0], h.shape[1]), dtype=np.float64)
    idx = 0
    for dy in range(-k, k + 1):
        for dx in range(-k, k + 1):
            hs = _shift(h, dy, dx)
            stack[idx] = hs - res * (gxx * dx + gyy * dy)
            idx += 1
    # Sort along window axis; NaNs sort to the end
    s = np.sort(stack, axis=0)
    cnt = np.isfinite(s).sum(axis=0)
    # Trim `trim` extremes from each end only when enough cells exist (>= 2*trim + 3)
    eff_trim = np.where(cnt >= 2 * trim + 3, trim, 0)
    hi_idx = np.clip(cnt - 1 - eff_trim, 0, w * w - 1)
    lo_idx = np.clip(eff_trim, 0, w * w - 1)
    yy, xx = np.indices(h.shape)
    step = s[hi_idx, yy, xx] - s[lo_idx, yy, xx]
    step[(cnt < 2) | ~np.isfinite(h)] = np.nan
    if weak is not None:
        step[weak] = np.nan
    return step


def _norm(v, safe, crit):
    return np.clip((v - safe) / max(crit - safe, 1e-9), 0.0, 1.0)


def detect_dropoffs(h, p: TraversabilityParams, ok, slope, gx, gy, step, sensor_xy=None, X=None, Y=None):
    """Detect negative obstacles (ditches, ledges, cliffs) and convex downhill rollovers.

    Uses two physics-grounded geometric invariants that do not false-trigger on flat-ground
    lidar ring gaps or positive-obstacle (tree/boulder) shadows:
      1. Mean-Value-Theorem gap drop: along each polar azimuth ray outward from `sensor_xy`,
         if smooth ground (`ok` and `step < step_critical`) at `r1` is followed across an
         occluded gap by a lower return at `r2 > r1` with `z1 - z2 >= dropoff_min_depth` and
         `(z1 - z2) / (r2 - r1) >= tan(slope_critical_deg)`, the terrain between `r1` and `r2`
         must exceed `slope_critical_deg`, so the lip at `r1` is marked `dropoff_lethal`.
      2. Near-field convex rollover extrapolation: when smooth ground within `convex_horizon_range`
         curves downward (`radial_slope >= convex_min_slope_deg` and increasing outward) right into
         an outward `NaN` self-occlusion shadow, extrapolate the radial slope across `plane_radius`
         so the half-occluded `7x7` plane window does not underestimate slope at the crest lip.

    Returns `(dropoff_lethal_mask, effective_slope_deg)`.
    """
    ny, nx = h.shape
    res = float(p.resolution)
    if X is None or Y is None:
        xs = (np.arange(nx) - nx / 2.0 + 0.5) * res
        ys = (np.arange(ny) - ny / 2.0 + 0.5) * res
        X, Y = np.meshgrid(xs, ys)
    sx, sy = (0.0, 0.0) if sensor_xy is None else (float(sensor_xy[0]), float(sensor_xy[1]))
    dx = X - sx
    dy = Y - sy
    r = np.hypot(dx, dy)

    dropoff_lethal = np.zeros(h.shape, dtype=bool)
    cliff_lethal = np.zeros(h.shape, dtype=bool)
    eff_slope = slope.copy()
    valid_h = np.isfinite(h)
    smooth_ground = valid_h & ok & (np.nan_to_num(step, nan=0.0) < p.step_critical)
    crit_tan = np.tan(np.radians(p.slope_critical_deg))
    wall_deg = max(50.0, 2.0 * p.slope_critical_deg)
    wall_tan = np.tan(np.radians(wall_deg))

    # 1) Polar ray march: catch occluded cliffs/ditches where a farther beam hits lower ground
    in_range = valid_h & (r >= 0.15) & (r <= float(p.dropoff_max_range))
    if in_range.any() and smooth_ground.any():
        n_az = 180
        az_bin = np.clip(
            np.floor((np.arctan2(dy, dx) + np.pi) * (n_az / (2.0 * np.pi))).astype(np.int32),
            0, n_az - 1,
        )
        iy_all, ix_all = np.nonzero(in_range)
        b_all = az_bin[iy_all, ix_all]
        r_all = r[iy_all, ix_all]
        z_all = h[iy_all, ix_all]
        sg_all = smooth_ground[iy_all, ix_all]

        order = np.lexsort((r_all, b_all))
        iy_s = iy_all[order]
        ix_s = ix_all[order]
        b_s = b_all[order]
        r_s = r_all[order]
        z_s = z_all[order]
        sg_s = sg_all[order]

        min_drop = float(p.dropoff_min_depth)
        min_gap = 1.5 * res

        # anchor of every return = the last smooth-ground return before it on the same ray
        n_s = len(b_s)
        pos = np.arange(n_s)
        new_ray = np.empty(n_s, dtype=bool)
        new_ray[0] = True
        new_ray[1:] = b_s[1:] != b_s[:-1]
        ray_start = np.maximum.accumulate(np.where(new_ray, pos, 0))
        last_sg = np.maximum.accumulate(np.where(sg_s, pos, -1))
        anch = np.empty(n_s, dtype=np.int64)
        anch[0] = -1
        anch[1:] = last_sg[:-1]
        k_i = np.nonzero(anch >= ray_start)[0]
        if k_i.size:
            a_i = anch[k_i]
            dr = r_s[k_i] - r_s[a_i]
            dz = z_s[a_i] - z_s[k_i]
            hit = (dr >= min_gap) & (dz >= min_drop)
            k_i, a_i, dr, dz = k_i[hit], a_i[hit], dr[hit], dz[hit]
            grade = dz / dr
            hit = grade >= crit_tan
            k_i, a_i, dr, wall = k_i[hit], a_i[hit], dr[hit], grade[hit] >= wall_tan
            near = dr <= 0.60
            for sel, mask in ((np.ones(len(k_i), dtype=bool), dropoff_lethal), (wall, cliff_lethal)):
                mask[iy_s[a_i[sel]], ix_s[a_i[sel]]] = True
                far_end = k_i[sel & near]
                mask[iy_s[far_end], ix_s[far_end]] = True

        if dropoff_lethal.any():
            # Dilate 1 cell (5 cm) so a thin polar-bin lip forms a continuous barrier without gaps
            d_mask = dropoff_lethal.copy()
            c_mask = cliff_lethal.copy()
            for oy in (-1, 0, 1):
                for ox in (-1, 0, 1):
                    if oy or ox:
                        d_mask |= (_shift(dropoff_lethal.astype(np.float32), oy, ox, fill=0.0) > 0.5) & valid_h
                        c_mask |= (_shift(cliff_lethal.astype(np.float32), oy, ox, fill=0.0) > 0.5) & valid_h
            dropoff_lethal = d_mask
            cliff_lethal = c_mask

    # 2) Near-field convex downhill horizon: extrapolate downward-accelerating slope at NaN occlusion lips
    near_rim_zone = smooth_ground & (r >= 0.25) & (r <= float(p.convex_horizon_range))
    if near_rim_zone.any():
        inv_r = 1.0 / np.maximum(r, 1e-6)
        urx = dx * inv_r
        ury = dy * inv_r
        # Step 1-2 cells outward along radial unit vector: if NaN, cell sits at an outward occlusion horizon
        iy_grid, ix_grid = np.indices(h.shape)
        out1_x = np.clip(np.round(ix_grid + 1.4 * urx).astype(np.int32), 0, nx - 1)
        out1_y = np.clip(np.round(iy_grid + 1.4 * ury).astype(np.int32), 0, ny - 1)
        out2_x = np.clip(np.round(ix_grid + 2.6 * urx).astype(np.int32), 0, nx - 1)
        out2_y = np.clip(np.round(iy_grid + 2.6 * ury).astype(np.int32), 0, ny - 1)
        outward_occluded = (~valid_h[out1_y, out1_x]) & (~valid_h[out2_y, out2_x])

        rim = near_rim_zone & outward_occluded & np.isfinite(gx) & np.isfinite(gy)
        if rim.any():
            # Positive s_rad = ground sloping DOWNHILL away from sensor
            s_rad = -(gx * urx + gy * ury)
            step_cells = max(2, int(round(p.plane_radius / res)))
            in_x = np.clip(np.round(ix_grid - step_cells * urx).astype(np.int32), 0, nx - 1)
            in_y = np.clip(np.round(iy_grid - step_cells * ury).astype(np.int32), 0, ny - 1)
            in_ok = smooth_ground[in_y, in_x] & np.isfinite(s_rad[in_y, in_x])
            s_in = s_rad[in_y, in_x]
            min_s = np.tan(np.radians(p.convex_min_slope_deg))
            convex = rim & in_ok & (s_in >= min_s) & (s_rad > s_in + 0.02)
            if convex.any():
                cy_i, cx_i = np.nonzero(convex)
                ds = s_rad[cy_i, cx_i] - s_in[cy_i, cx_i]
                # Extrapolate across the missing outward half-window (1.0 * plane_radius)
                s_lip = s_rad[cy_i, cx_i] + ds
                lip_deg = np.degrees(np.arctan(np.maximum(s_lip, 0.0)))
                eff_slope[cy_i, cx_i] = np.maximum(np.nan_to_num(eff_slope[cy_i, cx_i], nan=0.0), lip_deg)
                dropoff_lethal[cy_i, cx_i] |= (lip_deg >= p.slope_critical_deg)

    return dropoff_lethal, cliff_lethal, eff_slope


def _bridge_collinear_rings(h, p: TraversabilityParams, a, b, ok, slope, step_raw, step_lethal, dropoff_lethal,
                            sensor_xy, X, Y):
    """Evaluate outer 3D lidar ground rings and bridge unobstructed collinear inter-ring gaps (1.2..4.5 m).

    Beyond the 2.0 m depth-camera cutoff, a 16-ch lidar's ground rings are 0.4-1.5 m apart. When two
    consecutive returns along the same polar ray from `sensor_xy` have no obstacle between them, are
    tangentially smooth (`step_raw < step_critical`), and lie on the same tangent plane as the inner ring,
    we promote the outer ring cell to `ok=True` with its full 3D slope (enabling `/ground` clearing on
    open corridors and `/obstacles` marking on steep foothills) and return `bridged_slope` across the
    inter-ring chord so `RollingCostGrid` (`global_grid`) clears/grades inter-ring gaps cleanly.

    `step_raw` is the step before windows with one-ring support are blanked: a lone ring never proves a step, so
    its cells are NaN in the evaluated layer, but a ring must still look smooth along itself to be bridged.
    """
    bridged_slope = np.full(h.shape, np.nan, dtype=np.float64)
    if sensor_xy is None or float(p.ring_bridge_max_gap_m) <= 0.0:
        return ok, slope, bridged_slope

    ny, nx = h.shape
    res = float(p.resolution)
    if X is None or Y is None:
        xs = (np.arange(nx) - nx / 2.0 + 0.5) * res
        ys = (np.arange(ny) - ny / 2.0 + 0.5) * res
        X, Y = np.meshgrid(xs, ys)
    sx, sy = float(sensor_xy[0]), float(sensor_xy[1])
    dx = X - sx
    dy = Y - sy
    r = np.hypot(dx, dy)
    valid_h = np.isfinite(h)
    max_r = float(p.dropoff_max_range)
    in_range = valid_h & (r >= 1.25) & (r <= max_r)
    if not in_range.any():
        return ok, slope, bridged_slope

    ok_out = ok.copy()
    slope_out = slope.copy()
    # Tangentially smooth ring cell: finite raw step (at least 2 cells in step window) and non-lethal step/dropoff
    tang_smooth = valid_h & (np.nan_to_num(step_raw, nan=np.inf) < p.step_critical) & (~step_lethal) & (~dropoff_lethal)
    # Dilated obstacle mask so bridged rays never brush within 1 cell of a step/dropoff edge
    unsafe = step_lethal | dropoff_lethal
    unsafe_dil = unsafe.copy()
    if unsafe.any():
        for oy in (-1, 0, 1):
            for ox in (-1, 0, 1):
                if oy or ox:
                    unsafe_dil |= (_shift(unsafe.astype(np.float32), oy, ox, fill=0.0) > 0.5)

    n_az = 360
    az = np.arctan2(dy, dx)
    az_bin = np.clip(np.floor((az + np.pi) * (n_az / (2.0 * np.pi))).astype(np.int32), 0, n_az - 1)
    iy_all, ix_all = np.nonzero(in_range)
    b_all = az_bin[iy_all, ix_all]
    r_all = r[iy_all, ix_all]
    order = np.lexsort((r_all, b_all))
    iy_s = iy_all[order]
    ix_s = ix_all[order]
    b_s = b_all[order]
    r_s = r_all[order]
    if len(r_s) < 2:
        return ok_out, slope_out, bridged_slope

    min_gap = 2.2 * res
    max_gap = float(p.ring_bridge_max_gap_m)

    # Group radial returns inside each 1-deg azimuth bin into distinct ring clusters (< min_gap apart)
    new_ring = np.empty(len(r_s), dtype=bool)
    new_ring[0] = True
    new_ring[1:] = (b_s[1:] != b_s[:-1]) | ((r_s[1:] - r_s[:-1]) >= min_gap)
    ring_starts = np.nonzero(new_ring)[0]
    n_rings = len(ring_starts)
    if n_rings < 2:
        return ok_out, slope_out, bridged_slope
    ring_id = np.cumsum(new_ring) - 1

    bad_s = unsafe_dil[iy_s, ix_s] | (~tang_smooth[iy_s, ix_s])
    ok_s = ok_out[iy_s, ix_s] & (~bad_s) & np.isfinite(a[iy_s, ix_s]) & np.isfinite(b[iy_s, ix_s])
    ring_bad = np.logical_or.reduceat(bad_s, ring_starts)
    ring_bin = b_s[ring_starts]
    ok_idx_s = np.where(ok_s, np.arange(len(r_s), dtype=np.int32), -1)
    ring_last_ok = np.maximum.reduceat(ok_idx_s, ring_starts)

    # Candidate outer cells: belong to ring `rid >= 1` whose immediately preceding ring `rid - 1` is in
    # the same azimuth bin, contains no obstacle/unsafe cells, and has a valid inner plane-fit anchor.
    has_inner = np.zeros(n_rings, dtype=bool)
    has_inner[1:] = (
        (~ring_bad[1:])
        & (~ring_bad[:-1])
        & (ring_bin[1:] == ring_bin[:-1])
        & (ring_last_ok[:-1] >= 0)
    )
    cand_m = has_inner[ring_id] & (r_s >= 1.35)
    if not cand_m.any():
        return ok_out, slope_out, bridged_slope

    k2 = np.nonzero(cand_m)[0]
    k1 = ring_last_ok[ring_id[k2] - 1]
    dr = r_s[k2] - r_s[k1]
    gap_ok = (dr >= min_gap) & (dr <= max_gap)
    if not gap_ok.any():
        return ok_out, slope_out, bridged_slope
    k2, k1, dr = k2[gap_ok], k1[gap_ok], dr[gap_ok]

    iy1, ix1 = iy_s[k1], ix_s[k1]
    iy2, ix2 = iy_s[k2], ix_s[k2]
    r2 = r_s[k2]
    urx = dx[iy2, ix2] / np.maximum(r2, 1e-6)
    ury = dy[iy2, ix2] / np.maximum(r2, 1e-6)
    a1, b1 = a[iy1, ix1], b[iy1, ix1]
    g_rad1 = a1 * urx + b1 * ury
    g_tan1 = -a1 * ury + b1 * urx
    z1, z2 = h[iy1, ix1], h[iy2, ix2]
    g_chord = (z2 - z1) / dr

    plane_match = (np.abs(g_chord - g_rad1) <= 0.12) | (np.abs(z2 - (z1 + g_rad1 * dr)) <= 0.045)
    already_ok2 = ok_out[iy2, ix2] & np.isfinite(a[iy2, ix2]) & np.isfinite(b[iy2, ix2])
    g_rad2 = np.where(already_ok2, a[iy2, ix2] * urx + b[iy2, ix2] * ury, g_chord)
    collinear = plane_match & ((~already_ok2) | (np.abs(g_chord - g_rad2) <= 0.15))
    if not collinear.any():
        return ok_out, slope_out, bridged_slope

    iy1, ix1 = iy1[collinear], ix1[collinear]
    iy2, ix2 = iy2[collinear], ix2[collinear]
    dr = dr[collinear]
    urx, ury = urx[collinear], ury[collinear]
    g_tan1 = g_tan1[collinear]
    g_chord = g_chord[collinear]
    already_ok2 = already_ok2[collinear]

    s2_est = np.degrees(np.arctan(np.hypot(g_chord, g_tan1)))
    s2 = np.where(already_ok2, slope_out[iy2, ix2], s2_est)
    promote = ~already_ok2
    if promote.any():
        piy, pix = iy2[promote], ix2[promote]
        ok_out[piy, pix] = True
        slope_out[piy, pix] = s2_est[promote]
        a[piy, pix] = (g_chord * urx - g_tan1 * ury)[promote]
        b[piy, pix] = (g_chord * ury + g_tan1 * urx)[promote]

    seg_slope = np.maximum(np.maximum(slope_out[iy1, ix1], s2), np.degrees(np.arctan(np.abs(g_chord))))
    n_samples = max(4, int(np.ceil(max_gap / res)))
    # Generate only samples on each chord. A dense map has many short
    # chords, so expanding each one to max_gap wastes most of the cycle.
    offsets = np.linspace(res, max_gap, n_samples)
    counts = np.searchsorted(offsets, dr - 0.5 * res, side='left')
    ends = np.cumsum(counts)
    if ends.size and ends[-1]:
        seg = np.repeat(np.arange(dr.size), counts)
        u = offsets[np.arange(ends[-1]) - (ends - counts)[seg]]
        x0 = float(X[0, 0]) - 0.5 * res
        y0 = float(Y[0, 0]) - 0.5 * res
        cx = np.floor((X[iy1, ix1][seg] + urx[seg] * u - x0) / res).astype(np.int32)
        cy = np.floor((Y[iy1, ix1][seg] + ury[seg] * u - y0) / res).astype(np.int32)
        valid = (cx >= 0) & (cx < nx) & (cy >= 0) & (cy < ny)
        cy, cx, seg = cy[valid], cx[valid], seg[valid]
        empty = ~(valid_h[cy, cx] | unsafe_dil[cy, cx])
        np.fmax.at(bridged_slope, (cy[empty], cx[empty]), seg_slope[seg[empty]])

    return ok_out, slope_out, bridged_slope


def compute_traversability(h, p: TraversabilityParams, sensor_xy=None, X=None, Y=None):
    """Return dict of layers: slope_deg, step, dropoff_lethal, plane_ok and three int8 costs (-1 unknown).

    Only elevation counts: 100 where this robot cannot drive (slope, step, drop-off), otherwise 0 up to
    slope_safe_deg and graded with the slope up to slope_max_cost just below slope_critical_deg. Surface texture is
    not scored: a bumpy patch is either a step the wheels cannot climb or it is drivable ground.
    """
    a, b, zc, ok = fit_planes(h, p.resolution, p.plane_radius, p.min_valid_ratio, p.min_support_spread_m)
    slope = np.degrees(np.arctan(np.hypot(a, b)))
    gx, gy = robust_gradient(h, p.resolution, p.plane_radius)
    step_raw = step_heights(h, p.resolution, p.step_radius, gx, gy, trim=p.step_outlier_trim)
    # windows with too few cells, or cells along one lidar ring, cannot tell a step from ring noise (see step_heights)
    cnt_w, spread_w = window_support(h, p.resolution, p.step_radius)
    weak = (cnt_w < int(p.min_step_cells)) | (spread_w < float(p.min_support_spread_m))
    step = np.where(weak, np.nan, step_raw)
    step_lethal = np.nan_to_num(step) >= p.step_critical

    # Multi-ring coarse plane fit where the fine 0.15 m window is under-populated (2.0..4.5 m 3D lidar rings),
    # gated by 2D minor-axis spatial spread so a single isolated 1D ring still stays unknown (-1). A cell whose raw
    # step is high but unproven (weak window) is not declared ground either: it stays unknown until seen better.
    if float(p.far_plane_radius) > float(p.plane_radius) and (~ok & np.isfinite(h)).any():
        a_f, b_f, _, ok_f, resid_f = fit_planes(
            h, p.resolution, p.far_plane_radius, 0.0, min_spread=float(p.far_min_spread_m),
            min_cells=int(p.far_min_cells), with_residual=True, only=~ok)
        use_far = (~ok) & ok_f & (np.nan_to_num(resid_f, nan=1e9) < float(p.far_max_residual_m)) & \
            (np.nan_to_num(step_raw) < p.step_critical)
        if use_far.any():
            a = np.where(use_far, a_f, a)
            b = np.where(use_far, b_f, b)
            slope = np.where(use_far, np.degrees(np.arctan(np.hypot(a_f, b_f))), slope)
            ok = ok | use_far

    dropoff_lethal, cliff_lethal, slope = detect_dropoffs(
        h, p, ok, slope, gx, gy, step, sensor_xy=sensor_xy, X=X, Y=Y)
    ok, slope, bridged_slope = _bridge_collinear_rings(
        h, p, a, b, ok, slope, step_raw, step_lethal, dropoff_lethal, sensor_xy, X, Y)

    slope_cap = float(np.clip(p.slope_max_cost, 0, 98))

    def slope_ramp(deg):
        return slope_cap * np.where(np.isfinite(deg), _norm(deg, p.slope_safe_deg, p.slope_critical_deg), 0.0)

    slope_lethal = np.nan_to_num(slope) >= p.slope_critical_deg
    # Require a valid plane fit (`ok`), `step_lethal`, or `dropoff_lethal` before treating a cell as known
    # safe ground; otherwise sparse outer lidar rings (`ok=False`, `slope=NaN`, `step < step_critical`)
    # would paint a fake cost=0 green fringe along the frontier of steep cliffs.
    known = np.isfinite(h) & (ok | step_lethal | dropoff_lethal)
    cost = np.round(slope_ramp(slope)).astype(np.int16)
    cost[slope_lethal | step_lethal | dropoff_lethal] = 100
    cost[~known] = -1

    # Non-slope geometric obstacle cost (boulders, trunks, bushes, vertical faces/cliffs >= 50 deg):
    # stays 0 on smooth steep dirt slopes (< 50 deg) and concave hill-bottom transitions so slope-descent
    # recovery can steer around real physical obstacles without mistaking the hillside for a wall,
    # while blocking sheer cliff ledges (`cliff_lethal`).
    wall_deg = max(50.0, 2.0 * p.slope_critical_deg)
    obs_lethal = step_lethal | cliff_lethal | (np.nan_to_num(slope) >= wall_deg)
    obstacle_cost = np.where(obs_lethal, 100, 0).astype(np.int16)
    obstacle_cost[~known] = -1

    # Slope cost for the global costmap: the same ramp on drivable slopes (kept below the survey's path_max_cost),
    # 90 (non-lethal, single scan) on slopes the robot cannot drive and drop-offs; RollingCostGrid promotes it to 100
    # once seen lethal repeatedly. Gaps bridged between collinear lidar rings are graded from the slope across them.
    terr_slope = np.where(np.isfinite(slope), slope, bridged_slope)
    terrain_cost = np.round(slope_ramp(terr_slope)).astype(np.int16)
    terrain_cost[(np.nan_to_num(terr_slope) >= p.slope_critical_deg) | dropoff_lethal] = 90
    terrain_cost[~((np.isfinite(h) & (ok | dropoff_lethal)) | np.isfinite(bridged_slope))] = -1

    return {
        'slope_deg': slope, 'step': step, 'dropoff_lethal': dropoff_lethal,
        'cliff_lethal': cliff_lethal, 'robust_slope_deg': np.degrees(np.arctan(np.hypot(gx, gy))),
        'cost': cost.astype(np.int8), 'obstacle_cost': obstacle_cost.astype(np.int8),
        'terrain_cost': terrain_cost.astype(np.int8), 'plane_ok': ok,
    }


def clamp_footprint_cost(cost, X, Y, rx, ry, radius, max_cost=50):
    """Clamp cells inside the robot's own footprint so they are never lethal.

    ``compute_traversability`` evaluates a +/-0.15 m window around every cell,
    so a bush or steep curb right next to the chassis can bleed lethal cost
    (100) onto the robot's standing spot and deadlock Nav2 DWB / BackUp at t=0.
    Clamping cells inside ``radius`` to at most ``max_cost`` preserves real
    obstacles outside the footprint (and preserves slope cost up to max_cost
    inside it) while keeping the robot's own pose legally escapable.
    """
    if radius <= 0.0:
        return cost
    out = cost.copy()
    cap = int(np.clip(max_cost, 0, 99))
    inside = ((X - float(rx)) ** 2 + (Y - float(ry)) ** 2) <= float(radius) ** 2
    out[inside & (out > cap)] = cap
    return out
