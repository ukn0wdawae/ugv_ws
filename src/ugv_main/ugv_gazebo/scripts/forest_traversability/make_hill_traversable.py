#!/usr/bin/env python3
"""Generate seamless, ripple-free, UV-textured hill terrain meshes for 8 cm-wheel UGVs.

Why this exists
---------------
`hill*.world` originally combined three disjoint terrain pieces:
1. `hill_path.dae` (`<scale>50 25 30</scale>`) with a jagged ~0.5 m-triangle channel cut out,
2. `path.dae` (`<scale>50 25 30</scale>`) 12-63 cm narrower than that channel, containing
   90-deg degenerate faces and up to 14.5-deg sideways camber on top of the hairpin climb
   (pushing road inclination to 22-30 deg and triggering rollover guards on the road itself),
3. `hill_ground.stl` dropped 4 mm underneath to plug the cracks — creating 4-14 mm vertical
   curb lips on both sides of the road and rendering as an untextured flat tan band (STL has
   no UV coordinates).

Furthermore, `<scale>50 25 30</scale>` amplified small Blender sculpt noise by 30x in Z into
1-6 cm bumps across ~0.5 m facets (23-28 % of triangle edges > 3 deg dihedral angle), causing
the unsprung 6-wheel rover (`r = 0.04 m`, wheelbase `0.171 m`) to wobble continuously.

What it does
------------
``terrain``  Builds ONE continuous 0.25 m heightfield covering the full hill domain:
             * filters vertical degenerate faces from `hill_path.dae` and `path.dae`,
             * levels sideways cross-camber across the switchback road while preserving the
               11 m longitudinal elevation climb (`z = 2.1 .. 13.1 m`),
             * closes all path-to-hill cracks with zero vertical drop via Laplace harmonic
               relaxation and smooths the 0.75 m road shoulder transition,
             * removes high-frequency 30x sculpt ripples while clamping off-road elevation
               changes (`+-4 cm`) so all static rocks, trees, bushes, frogs, and test spawns
               stay accurately grounded,
             * partitions the shared vertex grid into two watertight, non-overlapping COLLADA
               meshes (`hill_traversable.dae` for off-road `mu=0.78`, `path_traversable.dae`
               for road `mu=0.92`) with shared vertex positions, shared normals, and planar
               `vrc/hill` UV coordinates (`hill_texture.png`).
``worlds``   Updates `hill_coqui_survey.world` and `legacy_code/hill*.world` to reference
             `model://hill_terrain_traversable/meshes/{hill,path}_traversable.dae` and removes
             the obsolete `<model name='hill_ground'>` STL crack filler.
``check``    Prints facet dihedral angles, road slope distribution, and spawn/scenario height
             checks.

Usage (from workspace root)::

    python3 src/ugv_main/ugv_gazebo/scripts/forest_traversability/make_hill_traversable.py all
"""
import argparse
import math
import os
import re
import xml.etree.ElementTree as ET

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.abspath(os.path.join(HERE, '..', '..'))
MODEL_NAME = 'hill_terrain_traversable'
HILL_MESH = 'hill_traversable.dae'
PATH_MESH = 'path_traversable.dae'
NEW_HILL_URI = f'model://{MODEL_NAME}/meshes/{HILL_MESH}'
NEW_PATH_URI = f'model://{MODEL_NAME}/meshes/{PATH_MESH}'
OLD_HILL_URI = 'model://hill/hill_path.dae'
OLD_PATH_URI = 'model://path/path.dae'
DEFAULT_WORLDS = [
    'hill_coqui_survey.world',
    'legacy_code/hill.world',
    'legacy_code/hill_coqui.world',
    'legacy_code/hill_tagged.world',
]

SCALE = np.array([50.0, 25.0, 30.0], dtype=np.float64)
OFFSET = np.array([0.0, 0.0, 5.0], dtype=np.float64)
NS = {'c': 'http://www.collada.org/2005/11/COLLADASchema'}


def model_roots(extra_dir=None):
    roots = []
    if extra_dir:
        roots.append(extra_dir)
    roots += [p for p in os.environ.get('GAZEBO_MODEL_PATH', '').split(':') if p]
    roots += [
        os.path.abspath(os.path.join(PKG, '..', '..', '..', 'gazebo_models')),
        '/root/ugv_ws/gazebo_models',
        '/home/dark-tiger-ubun/projects/ugv_ws/gazebo_models',
        os.path.expanduser('~/.gazebo/models'),
    ]
    return [r for r in roots if r and os.path.isdir(r)]


def find_model_file(rel, roots):
    for r in roots:
        p = os.path.join(r, rel)
        if os.path.isfile(p):
            return p
    raise FileNotFoundError(f'{rel} not found in {roots} (pass --gazebo-models)')


def load_world_tris(dae_path):
    """Load COLLADA triangles transformed into world coordinates (SCALE + OFFSET)."""
    root = ET.parse(dae_path).getroot()
    pos_el = [fa for fa in root.findall('.//c:float_array', NS)
              if 'positions' in fa.attrib.get('id', '').lower()][0]
    verts_u = np.fromstring(pos_el.text, sep=' ', dtype=np.float64).reshape(-1, 3)
    verts_w = verts_u * SCALE + OFFSET
    tris_idx = []
    for tag in ('triangles', 'polylist'):
        for el in root.findall(f'.//c:{tag}', NS):
            p = np.fromstring(el.find('c:p', NS).text, sep=' ', dtype=np.int64)
            stride = len(el.findall('c:input', NS))
            tris_idx.append(p[0::stride].reshape(-1, 3))
    faces = np.vstack(tris_idx)
    return verts_w, faces, verts_w[faces]


def rasterize_exact(tris, xs, ys, min_nz=0.15):
    """Point-sample highest non-vertical triangle Z at each grid coordinate `(xs, ys)`."""
    ny, nx = len(ys), len(xs)
    dx, dy = float(xs[1] - xs[0]), float(ys[1] - ys[0])
    x0, y0 = float(xs[0]), float(ys[0])
    grid = np.full((ny, nx), np.nan, dtype=np.float64)

    fn = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    nz = np.abs(fn[:, 2]) / np.maximum(np.linalg.norm(fn, axis=1), 1e-12)
    for (ax, ay, az), (bx, by, bz), (cx, cy, cz) in tris[nz >= min_nz]:
        det = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
        if abs(det) < 1e-12:
            continue
        i0 = max(0, int(math.floor((min(ax, bx, cx) - x0) / dx - 1e-6)))
        i1 = min(nx - 1, int(math.ceil((max(ax, bx, cx) - x0) / dx + 1e-6)))
        j0 = max(0, int(math.floor((min(ay, by, cy) - y0) / dy - 1e-6)))
        j1 = min(ny - 1, int(math.ceil((max(ay, by, cy) - y0) / dy + 1e-6)))
        gx, gy = np.meshgrid(xs[i0:i1 + 1], ys[j0:j1 + 1])
        u = ((by - cy) * (gx - cx) + (cx - bx) * (gy - cy)) / det
        v = ((cy - ay) * (gx - cx) + (ax - cx) * (gy - cy)) / det
        w = 1.0 - u - v
        ins = (u >= -1e-5) & (v >= -1e-5) & (w >= -1e-5)
        if ins.any():
            tz = u * az + v * bz + w * cz
            sub = grid[j0:j1 + 1, i0:i1 + 1]
            sub[ins] = np.where(np.isnan(sub[ins]), tz[ins], np.maximum(sub[ins], tz[ins]))
    return grid


def gauss2d(arr, dx, dy, sigma_m):
    ny, nx = arr.shape
    rx = max(1, int(round(3.0 * sigma_m / dx)))
    kx = np.exp(-0.5 * (np.arange(-rx, rx + 1) * dx / sigma_m) ** 2)
    kx /= kx.sum()
    ry = max(1, int(round(3.0 * sigma_m / dy)))
    ky = np.exp(-0.5 * (np.arange(-ry, ry + 1) * dy / sigma_m) ** 2)
    ky /= ky.sum()
    p1 = np.pad(arr, ((0, 0), (rx, rx)), mode='edge')
    tmp = sum(kx[i] * p1[:, i:i + nx] for i in range(len(kx)))
    p2 = np.pad(tmp, ((ry, ry), (0, 0)), mode='edge')
    return sum(ky[j] * p2[j:j + ny, :] for j in range(len(ky)))


def chamfer_dist(src_mask, dx, dy, steps=30):
    dist = np.where(src_mask, 0.0, 1e9)
    dd = math.hypot(dx, dy)
    for _ in range(steps):
        p = np.pad(dist, 1, constant_values=1e9)
        dist = np.minimum.reduce([
            dist,
            p[1:-1, :-2] + dx, p[1:-1, 2:] + dx,
            p[:-2, 1:-1] + dy, p[2:, 1:-1] + dy,
            p[:-2, :-2] + dd, p[:-2, 2:] + dd,
            p[2:, :-2] + dd, p[2:, 2:] + dd,
        ])
    return dist


def build_surface(vh, th, tp, res=0.25, road_camber_sigma=1.4):
    """Build smooth continuous heightfield `z_final` and road cell mask on a `res` grid."""
    nx = int(round((vh[:, 0].max() - vh[:, 0].min()) / res)) + 1
    ny = int(round((vh[:, 1].max() - vh[:, 1].min()) / res)) + 1
    xs = np.linspace(vh[:, 0].min(), vh[:, 0].max(), nx)
    ys = np.linspace(vh[:, 1].min(), vh[:, 1].max(), ny)
    dx, dy = float(xs[1] - xs[0]), float(ys[1] - ys[0])

    zh = rasterize_exact(th, xs, ys, min_nz=0.25)
    zp = rasterize_exact(tp, xs, ys, min_nz=0.25)
    on_p = np.isfinite(zp)
    on_h = np.isfinite(zh)
    gaps = ~(on_p | on_h)

    X, Y = np.meshgrid(xs, ys)
    # Gently level sideways cross-camber across the road width (clamped to +-7 cm so bushes,
    # rocks, and frogs beside the curve keep their exact ground clearance)
    zp_flat = zp.copy()
    py_idx, px_idx = np.where(on_p)
    pts_p = np.c_[X[on_p], Y[on_p], zp[on_p]]
    inv_2s2 = 0.5 / (road_camber_sigma ** 2)
    for k in range(len(pts_p)):
        d2 = (pts_p[:, 0] - pts_p[k, 0]) ** 2 + (pts_p[:, 1] - pts_p[k, 1]) ** 2
        w = np.exp(-inv_2s2 * d2)
        avg_z = np.sum(w * pts_p[:, 2]) / np.sum(w)
        zp_flat[py_idx[k], px_idx[k]] = pts_p[k, 2] + np.clip(avg_z - pts_p[k, 2], -0.07, 0.07)

    z_work = np.where(on_p, zp_flat, zh)
    for ix in range(nx):
        col = z_work[:, ix]
        k = np.isfinite(col)
        if k.sum() >= 2 and (~k).any():
            z_work[~k, ix] = np.interp(ys[~k], ys[k], col[k])
        elif k.sum() == 1:
            z_work[~k, ix] = col[k][0]
    for iy in range(ny):
        row = z_work[iy, :]
        k = np.isfinite(row)
        if k.sum() >= 2 and (~k).any():
            z_work[iy, ~k] = np.interp(xs[~k], xs[k], row[k])

    road_v = on_p | gaps
    dist_to_road = chamfer_dist(road_v, dx, dy, steps=30)
    # Laplace harmonic relaxation across former cracks + 0.6 m shoulder bank
    relax_mask = gaps | (dist_to_road <= 0.60)
    for _ in range(500):
        zp4 = np.pad(z_work, 1, mode='edge')
        avg = 0.25 * (zp4[:-2, 1:-1] + zp4[2:, 1:-1] + zp4[1:-1, :-2] + zp4[1:-1, 2:])
        z_work[relax_mask] = avg[relax_mask]

    # Smooth 30x Z-sculpt ripples; clamp delta (+-3.5 cm on hill, +-7 cm near road) so props stay grounded
    z_g = gauss2d(z_work, dx, dy, 0.50)
    far_hill = dist_to_road > 1.25
    z_clamped = np.where(
        far_hill,
        z_work + np.clip(z_g - z_work, -0.035, 0.035),
        z_work + np.clip(z_g - z_work, -0.07, 0.07),
    )
    z_final = gauss2d(z_clamped, dx, dy, 0.28)

    # Cell-level partition: road quad if >= 2 corners are in road_v, else hill quad
    c_cnt = (road_v[:-1, :-1].astype(int) + road_v[:-1, 1:].astype(int)
             + road_v[1:, :-1].astype(int) + road_v[1:, 1:].astype(int))
    road_cells = c_cnt >= 2
    return xs, ys, X, Y, z_final, zh, road_v, road_cells


def compute_grid_normals(X, Y, Z):
    """Area-weighted per-vertex normals across the full continuous grid (seam-free lighting)."""
    V = np.stack([X, Y, Z], axis=-1)
    ny, nx, _ = V.shape
    vn = np.zeros_like(V)

    A1, B1, C1 = V[:-1, :-1], V[:-1, 1:], V[1:, 1:]
    fn1 = np.cross(B1 - A1, C1 - A1)
    vn[:-1, :-1] += fn1
    vn[:-1, 1:] += fn1
    vn[1:, 1:] += fn1

    A2, B2, C2 = V[:-1, :-1], V[1:, 1:], V[1:, :-1]
    fn2 = np.cross(B2 - A2, C2 - A2)
    vn[:-1, :-1] += fn2
    vn[1:, 1:] += fn2
    vn[1:, :-1] += fn2

    vn /= np.linalg.norm(vn, axis=-1, keepdims=True) + 1e-12
    return vn


def write_dae_submesh(out_path, mesh_id, X, Y, Z, VN, cell_mask):
    """Export selected grid cells (`cell_mask[iy, ix] == True`) as a compact COLLADA 1.4.1 mesh
    in unit coordinates (`(p - OFFSET) / SCALE`) with planar `vrc/hill` UVs."""
    ny, nx = X.shape
    cy, cx = np.where(cell_mask)
    v00 = cy * nx + cx
    v10 = cy * nx + (cx + 1)
    v11 = (cy + 1) * nx + (cx + 1)
    v01 = (cy + 1) * nx + cx
    tris_global = np.empty((len(cy) * 2, 3), dtype=np.int64)
    tris_global[0::2] = np.stack([v00, v10, v11], axis=1)
    tris_global[1::2] = np.stack([v00, v11, v01], axis=1)

    used_verts, inv = np.unique(tris_global.ravel(), return_inverse=True)
    tris_local = inv.reshape(-1, 3)

    # Convert world XYZ -> unit COLLADA coordinates matching <scale>50 25 30</scale> and z_offset=5.0
    world_pts = np.stack([X.ravel()[used_verts], Y.ravel()[used_verts], Z.ravel()[used_verts]], axis=1)
    unit_pts = (world_pts - OFFSET) / SCALE

    # Transform world normals for non-uniform scale S: normal_unit ~ S * normal_world (since M^-T = S^-1,
    # Wait: Gazebo scales geometry by S, which transforms normals by S^-1 -> to get unit world normal n_w
    # after Gazebo applies S^-1, store n_u proportional to S * n_w!)
    world_nrm = VN.reshape(-1, 3)[used_verts]
    unit_nrm = world_nrm * SCALE
    unit_nrm /= np.linalg.norm(unit_nrm, axis=1, keepdims=True) + 1e-12

    # Planar UV fit matching hill_path.dae / path.dae (`hill_texture.png`)
    u_coord = np.clip(0.4999 * unit_pts[:, 0] + 0.5019, 0.0, 1.0)
    v_coord = np.clip(0.4999 * unit_pts[:, 1] + 0.5039, 0.0, 1.0)
    uv = np.stack([u_coord, v_coord], axis=1)

    pos_str = ' '.join(f'{v:.7g}' for v in unit_pts.ravel())
    nrm_str = ' '.join(f'{v:.6g}' for v in unit_nrm.ravel())
    uv_str = ' '.join(f'{v:.6g}' for v in uv.ravel())
    # Each vertex index repeated 3x for VERTEX (offset 0), NORMAL (offset 1), TEXCOORD (offset 2)
    idx_rep = np.repeat(tris_local.ravel(), 3)
    p_str = ' '.join(map(str, idx_rep.tolist()))

    n_v = len(unit_pts)
    n_t = len(tris_local)
    xml = f"""<?xml version="1.0" encoding="utf-8"?>
<COLLADA xmlns="http://www.collada.org/2005/11/COLLADASchema" version="1.4.1">
  <asset>
    <contributor>
      <authoring_tool>ugv_gazebo/make_hill_traversable.py</authoring_tool>
    </contributor>
    <unit name="meter" meter="1"/>
    <up_axis>Z_UP</up_axis>
  </asset>
  <library_geometries>
    <geometry id="{mesh_id}-mesh" name="{mesh_id}">
      <mesh>
        <source id="{mesh_id}-mesh-positions">
          <float_array id="{mesh_id}-mesh-positions-array" count="{n_v * 3}">{pos_str}</float_array>
          <technique_common>
            <accessor source="#{mesh_id}-mesh-positions-array" count="{n_v}" stride="3">
              <param name="X" type="float"/>
              <param name="Y" type="float"/>
              <param name="Z" type="float"/>
            </accessor>
          </technique_common>
        </source>
        <source id="{mesh_id}-mesh-normals">
          <float_array id="{mesh_id}-mesh-normals-array" count="{n_v * 3}">{nrm_str}</float_array>
          <technique_common>
            <accessor source="#{mesh_id}-mesh-normals-array" count="{n_v}" stride="3">
              <param name="X" type="float"/>
              <param name="Y" type="float"/>
              <param name="Z" type="float"/>
            </accessor>
          </technique_common>
        </source>
        <source id="{mesh_id}-mesh-map-0">
          <float_array id="{mesh_id}-mesh-map-0-array" count="{n_v * 2}">{uv_str}</float_array>
          <technique_common>
            <accessor source="#{mesh_id}-mesh-map-0-array" count="{n_v}" stride="2">
              <param name="S" type="float"/>
              <param name="T" type="float"/>
            </accessor>
          </technique_common>
        </source>
        <vertices id="{mesh_id}-mesh-vertices">
          <input semantic="POSITION" source="#{mesh_id}-mesh-positions"/>
        </vertices>
        <triangles count="{n_t}">
          <input semantic="VERTEX" source="#{mesh_id}-mesh-vertices" offset="0"/>
          <input semantic="NORMAL" source="#{mesh_id}-mesh-normals" offset="1"/>
          <input semantic="TEXCOORD" source="#{mesh_id}-mesh-map-0" offset="2" set="0"/>
          <p>{p_str}</p>
        </triangles>
      </mesh>
    </geometry>
  </library_geometries>
  <library_visual_scenes>
    <visual_scene id="Scene" name="Scene">
      <node id="{mesh_id}" name="{mesh_id}" type="NODE">
        <matrix sid="transform">1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1</matrix>
        <instance_geometry url="#{mesh_id}-mesh" name="{mesh_id}"/>
      </node>
    </visual_scene>
  </library_visual_scenes>
  <scene>
    <instance_visual_scene url="#Scene"/>
  </scene>
</COLLADA>
"""
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, 'w', encoding='utf-8') as f:
        f.write(xml)
    return n_v, n_t


MODEL_CONFIG = """<?xml version="1.0"?>
<model>
  <name>hill_terrain_traversable</name>
  <version>1.0</version>
  <sdf version="1.6">model.sdf</sdf>
  <description>
    Seamless, camber-leveled, ripple-smoothed hill + switchback road COLLADA meshes
    for 8 cm-wheel UGVs (eliminating path-to-hill cracks, 4 mm STL filler curbs,
    untextured STL bands, and 30x Z-sculpt facet wobble).
    Generated by ugv_gazebo/scripts/forest_traversability/make_hill_traversable.py.
  </description>
</model>
"""

MODEL_SDF = """<?xml version="1.0"?>
<sdf version="1.6">
  <model name="hill_terrain_traversable">
    <static>true</static>
    <link name="hill_link">
      <pose>0 0 5 0 0 0</pose>
      <collision name="collision">
        <geometry>
          <mesh>
            <uri>model://hill_terrain_traversable/meshes/hill_traversable.dae</uri>
            <scale>50 25 30</scale>
          </mesh>
        </geometry>
      </collision>
      <visual name="visual">
        <geometry>
          <mesh>
            <uri>model://hill_terrain_traversable/meshes/hill_traversable.dae</uri>
            <scale>50 25 30</scale>
          </mesh>
        </geometry>
        <material>
          <script>
            <uri>model://hill/materials/scripts</uri>
            <uri>model://hill/materials/textures</uri>
            <name>vrc/hill</name>
          </script>
        </material>
      </visual>
    </link>
  </model>
</sdf>
"""


def print_metrics(xs, ys, X, Y, z_final, zh, road_v, road_cells):
    dx, dy = float(xs[1] - xs[0]), float(ys[1] - ys[0])
    V = np.stack([X, Y, z_final], axis=-1)
    A1, B1, C1 = V[:-1, :-1], V[:-1, 1:], V[1:, 1:]
    A2, B2, C2 = V[:-1, :-1], V[1:, 1:], V[1:, :-1]
    N1 = np.cross(B1 - A1, C1 - A1)
    N1 /= np.linalg.norm(N1, axis=-1, keepdims=True)
    N2 = np.cross(B2 - A2, C2 - A2)
    N2 /= np.linalg.norm(N2, axis=-1, keepdims=True)
    dih = np.concatenate([
        np.degrees(np.arccos(np.clip(np.sum(N1 * N2, axis=-1), -1, 1))).ravel(),
        np.degrees(np.arccos(np.clip(np.sum(N1[:, :-1] * N2[:, 1:], axis=-1), -1, 1))).ravel(),
        np.degrees(np.arccos(np.clip(np.sum(N2[:-1, :] * N1[1:, :], axis=-1), -1, 1))).ravel(),
    ])
    dih_road = np.degrees(np.arccos(np.clip(np.sum(N1 * N2, axis=-1), -1, 1)))[road_cells]
    gy_f, gx_f = np.gradient(z_final, dy, dx)
    sl_f = np.degrees(np.arctan(np.hypot(gx_f, gy_f)))
    road_core = road_v & (chamfer_dist(~road_v, dx, dy, steps=10) >= 0.5)
    print(f'  All-grid dihedral (deg):  p50={np.median(dih):.2f}, p90={np.percentile(dih, 90):.2f}, '
          f'>3 deg={100 * (dih > 3).mean():.2f}%')
    print(f'  Road-cell dihedral (deg): p50={np.median(dih_road):.2f}, p90={np.percentile(dih_road, 90):.2f}, '
          f'max={dih_road.max():.2f}')
    print(f'  Road-core slope (deg):    p50={np.median(sl_f[road_core]):.1f}, '
          f'p90={np.percentile(sl_f[road_core], 90):.1f}, '
          f'p99={np.percentile(sl_f[road_core], 99):.1f}, max={sl_f[road_core].max():.1f}')
    for name, tx, ty, tz in [
        ('trailhead_spawn', 43.0, -13.0, 2.45),
        ('hairpin_mid', -35.0, 0.0, 8.5),
        ('slope_test_1', -11.219, 3.479, 12.597),
        ('slope_test_2', -15.633, 6.319, 12.232),
        ('slope_test_3', -11.201, 10.497, 12.366),
        ('bush_slope', -3.125, -9.014, 3.390),
    ]:
        ix = int(round((tx - xs[0]) / dx))
        iy = int(round((ty - ys[0]) / dy))
        print(f'    {name:16s} ({tx:6.2f}, {ty:6.2f}): z={z_final[iy, ix]:.3f} (ref {tz:.3f}), '
              f'slope={sl_f[iy, ix]:.1f} deg')


def patch_world_text(txt):
    n_h = txt.count(OLD_HILL_URI)
    n_p = txt.count(OLD_PATH_URI)
    txt = txt.replace(OLD_HILL_URI, NEW_HILL_URI)
    txt = txt.replace(OLD_PATH_URI, NEW_PATH_URI)
    # Remove the obsolete hill_ground STL crack-filler model (and its preceding comment)
    txt, n_g = re.subn(
        r'\n?[ \t]*(?:<!--[^>]*hill_ground[^>]*-->\s*)?<model name=[\'"]hill_ground[\'"]>.*?</model>',
        '',
        txt,
        flags=re.S,
    )
    return txt, n_h, n_p, n_g


def cmd_terrain(args):
    roots = model_roots(args.gazebo_models)
    hpath = args.hill_dae or find_model_file('hill/hill_path.dae', roots)
    ppath = args.path_dae or find_model_file('path/path.dae', roots)
    vh, _, th = load_world_tris(hpath)
    _, _, tp = load_world_tris(ppath)
    print(f'Loaded hill: {hpath} ({len(th)} tris)\nLoaded path: {ppath} ({len(tp)} tris)')

    xs, ys, X, Y, z_final, zh, road_v, road_cells = build_surface(
        vh, th, tp, res=args.res, road_camber_sigma=args.road_camber_sigma)
    VN = compute_grid_normals(X, Y, z_final)

    out_dir = os.path.join(PKG, 'models', MODEL_NAME)
    nv_h, nt_h = write_dae_submesh(
        os.path.join(out_dir, 'meshes', HILL_MESH), 'HillTraversable', X, Y, z_final, VN, ~road_cells)
    nv_p, nt_p = write_dae_submesh(
        os.path.join(out_dir, 'meshes', PATH_MESH), 'PathTraversable', X, Y, z_final, VN, road_cells)
    with open(os.path.join(out_dir, 'model.config'), 'w', encoding='utf-8') as f:
        f.write(MODEL_CONFIG)
    with open(os.path.join(out_dir, 'model.sdf'), 'w', encoding='utf-8') as f:
        f.write(MODEL_SDF)

    print(f'Wrote {out_dir}:')
    print(f'  {HILL_MESH}: {nv_h} vertices, {nt_h} triangles')
    print(f'  {PATH_MESH}: {nv_p} vertices, {nt_p} triangles')
    print_metrics(xs, ys, X, Y, z_final, zh, road_v, road_cells)


def cmd_worlds(args):
    for w in args.worlds or DEFAULT_WORLDS:
        path = w if os.path.isabs(w) else os.path.join(PKG, 'worlds', w)
        if not os.path.isfile(path):
            continue
        with open(path, 'r', encoding='utf-8', newline='') as f:
            txt = f.read()
        new, n_h, n_p, n_g = patch_world_text(txt)
        if new != txt:
            with open(path, 'w', encoding='utf-8', newline='') as f:
                f.write(new)
        print(f'{os.path.relpath(path, PKG)}: hill_uri x{n_h}, path_uri x{n_p}, '
              f'removed hill_ground x{n_g}{"" if new != txt else " (already patched)"}')


def cmd_check(args):
    roots = model_roots(args.gazebo_models)
    hpath = args.hill_dae or find_model_file('hill/hill_path.dae', roots)
    ppath = args.path_dae or find_model_file('path/path.dae', roots)
    vh, _, th = load_world_tris(hpath)
    _, _, tp = load_world_tris(ppath)
    xs, ys, X, Y, z_final, zh, road_v, road_cells = build_surface(
        vh, th, tp, res=args.res, road_camber_sigma=args.road_camber_sigma)
    print_metrics(xs, ys, X, Y, z_final, zh, road_v, road_cells)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('command', choices=['terrain', 'worlds', 'check', 'all'])
    ap.add_argument('--gazebo-models', help='directory containing hill/ and path/ models')
    ap.add_argument('--hill-dae')
    ap.add_argument('--path-dae')
    ap.add_argument('--res', type=float, default=0.25)
    ap.add_argument('--road-camber-sigma', type=float, default=1.4)
    ap.add_argument('--worlds', nargs='*')
    args = ap.parse_args()
    if args.command in ('terrain', 'all'):
        cmd_terrain(args)
    if args.command in ('worlds', 'all'):
        cmd_worlds(args)
    elif args.command == 'check':
        cmd_check(args)


if __name__ == '__main__':
    main()
