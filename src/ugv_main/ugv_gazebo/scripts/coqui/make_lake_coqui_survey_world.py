#!/usr/bin/env python3
"""Generate lake_coqui_survey.world, lake_tagged_survey.world, and terrain-conforming
shoreline mud patch assets (`models/lake_mud_patches/`).

Usage (from workspace root):
    python3 src/ugv_main/ugv_gazebo/scripts/coqui/make_lake_coqui_survey_world.py

What this produces:
  1. `models/lake_mud_patches/`:
     - 5 organic terrain-conforming COLLADA meshes (`mud_patch_1..5.dae`) hugging
       `terreno_lago/lago.dae` (+1.8 cm interior lift to prevent z-fighting, feathered
       to -2.5 cm at the rim for zero wheel-snagging edges) + procedural wet dark-brown
       mud texture (`vrc/shoreline_mud`).
  2. `worlds/lake_coqui_survey.world`:
     - Based on `worlds/legacy_code/lake.world`
     - 500 Hz ODE physics (`max_step_size=0.002`, `real_time_update_rate=500`)
     - Spherical-wheel-safe terrain friction (`terreno_lago` mu=mu2=0.72, slip=0, kp=300000, kd=70)
     - Pass-through tall grass (`collide_without_contact=1` on all 99 `altaniv*` clumps;
       visuals kept intact for camera & gpu_ray)
     - Flat visually distinct water box (`lago`, top visual surface at z = 3.5209 m with
       `vrc/agua`) + submerged underwater lakebed collision (`pose z = -0.45 m`, top at
       z = 3.0709 m, mu = 0.08) so a rover driving off the shoreline physically plunges
       underwater without falling to -inf while gpu_ray still hits the flat water visual
     - 5 visual+semantic shoreline mud patches (`mud_patch_1..5`)
     - Puerto Rico WGS84 spherical coordinates + GUI camera behind robot spawn
     - 6 Coqui frogs from `ugv_audio/config/sim_truth/lake_survey.yaml` (all on dry land/trees)
  3. `worlds/lake_tagged_survey.world`:
     - Based on `worlds/legacy_code/lake_tagged.world` with 1:1 matching geometry & poses
       for all environment models (`terreno_lago`, `lago`, `mud_patch_1..5`, grass, bushes,
       trees, powerlines) and distinct emissive semantic colors:
         * ground (`terreno_lago`):      0 1 0 1             (RGB 0, 255, 0)
         * water (`lago`):               0.129 0.435 0.698 1 (RGB 33, 111, 178)
         * mud (`mud_patch_*`):          1 0.5 0 1           (RGB 255, 128, 0)
         * tall grass (`altaniv*`):      0.38 0.5 0.219 1    (RGB 97, 128, 56)
         * bush (`arbusto*`, `bush*`):   0 0 1 1             (RGB 0, 0, 255)
         * tree trunk (`tree_8*` bark):  1 0 1 1             (RGB 255, 0, 255)
         * tree crown (`tree_8*` crown): 1 1 0 1             (RGB 255, 255, 0)
         * poles (`postes.dae`):         0.24 0.23 0.439 1   (RGB 61, 59, 112)
         * cables (`cables2.dae`):       1 0.6 0.6 1         (RGB 255, 153, 153)
"""
import argparse
import math
import os
import re
import struct
import xml.etree.ElementTree as ET
import zlib

import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.abspath(os.path.join(HERE, '..', '..'))                 # ugv_gazebo
SRC = os.path.abspath(os.path.join(PKG, '..'))                        # src/ugv_main
DEFAULT_TRUTH = os.path.join(SRC, 'ugv_audio', 'config', 'sim_truth', 'lake_survey.yaml')
DEFAULT_BASE = os.path.join(PKG, 'worlds', 'legacy_code', 'lake.world')
DEFAULT_TAGGED_BASE = os.path.join(PKG, 'worlds', 'legacy_code', 'lake_tagged.world')
DEFAULT_OUT = os.path.join(PKG, 'worlds', 'lake_coqui_survey.world')
DEFAULT_TAGGED_OUT = os.path.join(PKG, 'worlds', 'lake_tagged_survey.world')
MUD_MODEL_DIR = os.path.join(PKG, 'models', 'lake_mud_patches')

# Shoreline & lakeside wet mud patch definitions:
#   (name, cx, cy, rx, ry, yaw_rad, harmonic_phase)
# Kept 100% on dry terrain (all vertices on terreno_lago, clear of trees/bushes/spawn/frogs),
# hugging the shoreline strip (mud_patch_1..4) plus one damp meadow hollow (mud_patch_5).
MUD_PATCH_SPECS = [
    ('mud_patch_1', -14.5,  1.2, 3.0, 1.6, 0.44, 0.3),
    ('mud_patch_2',  -5.5,  5.5, 3.3, 1.7, 0.44, 1.4),
    ('mud_patch_3',   3.2,  9.5, 3.2, 1.7, 0.44, 2.5),
    ('mud_patch_4',  11.5, 13.5, 2.8, 1.6, 0.44, 3.8),
    ('mud_patch_5',   3.0,  3.5, 2.3, 1.5, 0.25, 5.0),
]

MUD_EMISSIVE = '1 0.5 0 1'
WATER_EMISSIVE = '0.129 0.435 0.698 1'

GUI_CAM_BACK_M = 6.0
GUI_CAM_UP_M = 3.5
GUI_CAM_PITCH = 0.5

# Import shared mesh & world-parsing utilities from sibling extract_world_scenes.py
import sys  # noqa: E402
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import extract_world_scenes as ews  # noqa: E402


def mud_patch_contour(cx, cy, rx, ry, yaw, phase, n_ang=32):
    """Return exact (n_ang, 2) world XY perimeter polygon for an organic mud patch."""
    thetas = np.linspace(0.0, 2.0 * math.pi, n_ang, endpoint=False)
    mod = 1.0 + 0.12 * np.sin(2.0 * thetas + phase) + 0.07 * np.cos(3.0 * thetas - 0.7 * phase)
    lx = rx * mod * np.cos(thetas)
    ly = ry * mod * np.sin(thetas)
    c, s = math.cos(yaw), math.sin(yaw)
    wx = cx + c * lx - s * ly
    wy = cy + s * lx + c * ly
    return np.column_stack([wx, wy])


def _write_png_rgb(path, rgb_u8):
    """Write an (H, W, 3) uint8 numpy array as a valid RGB PNG using stdlib zlib (no Pillow required)."""
    h, w, _ = rgb_u8.shape

    def chunk(tag, data):
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack('>I', len(data)) + tag + data + struct.pack('>I', crc)

    raw = b''.join(b'\x00' + rgb_u8[y].tobytes() for y in range(h))
    ihdr = struct.pack('>IIBBBBB', w, h, 8, 2, 0, 0, 0)
    png = b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', ihdr) + chunk(b'IDAT', zlib.compress(raw, 6)) + chunk(b'IEND', b'')
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'wb') as f:
        f.write(png)


def _generate_mud_texture(path, size=256):
    """Generate a realistic glistening dark-brown wet mud texture with subtle puddles & clumping."""
    rng = np.random.default_rng(202604)
    # Multi-octave smooth tileable noise via FFT
    ky = np.fft.fftfreq(size)[:, None]
    kx = np.fft.fftfreq(size)[None, :]
    kr = np.hypot(kx, ky)
    kr[0, 0] = 1.0

    def octave(beta, seed_off=0):
        r = np.random.default_rng(202604 + seed_off)
        spec = (r.normal(size=(size, size)) + 1j * r.normal(size=(size, size))) / (kr ** beta)
        spec[0, 0] = 0.0
        img = np.fft.ifft2(spec).real
        img = (img - img.min()) / max(img.max() - img.min(), 1e-9)
        return img

    macro = octave(1.9, 1)
    med = octave(1.3, 2)
    fine = rng.normal(0.0, 0.04, size=(size, size))
    field = np.clip(0.55 * macro + 0.35 * med + fine, 0.0, 1.0)
    # Dark wet organic mud palette: deep chocolate puddles to damp umber soil
    r = np.clip(34.0 + 46.0 * field, 18, 95)
    g = np.clip(24.0 + 33.0 * field, 12, 70)
    b = np.clip(16.0 + 21.0 * field, 8, 48)
    # Subtle dark wet depressions where field < 0.28
    puddle = np.clip((0.28 - field) / 0.28, 0.0, 1.0)
    r = r * (1.0 - 0.35 * puddle) + 18.0 * puddle
    g = g * (1.0 - 0.30 * puddle) + 16.0 * puddle
    b = b * (1.0 - 0.22 * puddle) + 14.0 * puddle
    rgb = np.stack([r, g, b], axis=-1).astype(np.uint8)
    _write_png_rgb(path, rgb)


def _write_collada_mesh(path, mesh_id, pts, tris, normals, uvs):
    """Write a compact COLLADA 1.4.1 mesh with positions, normals, and TEXCOORD UVs."""
    pos_str = ' '.join(f'{v:.6g}' for v in pts.ravel())
    nrm_str = ' '.join(f'{v:.5g}' for v in normals.ravel())
    uv_str = ' '.join(f'{v:.5g}' for v in uvs.ravel())
    p_str = ' '.join(map(str, np.repeat(tris.ravel(), 3).tolist()))
    n_v = len(pts)
    n_t = len(tris)
    xml = f"""<?xml version="1.0" encoding="utf-8"?>
<COLLADA xmlns="http://www.collada.org/2005/11/COLLADASchema" version="1.4.1">
  <asset>
    <contributor>
      <authoring_tool>ugv_gazebo/make_lake_coqui_survey_world.py</authoring_tool>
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
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        f.write(xml)


def generate_mud_patch_assets(base_world_path, model_roots, out_dir=MUD_MODEL_DIR):
    """Build terrain-conforming COLLADA meshes, wet-mud texture, and Gazebo model metadata."""
    world, state_m, state_l = ews.parse_world_state(base_world_path)
    cache = {}
    m = world.find("model[@name='terreno_lago']")
    Tm = state_m.get('terreno_lago', ews.pose_to_mat(m.findtext('pose')))
    l = m.find('link')
    Tl = state_l.get(('terreno_lago', l.attrib['name']), Tm @ ews.pose_to_mat(l.findtext('pose')))
    col = l.find('collision')
    v, f = ews.load_mesh(col.findtext('geometry/mesh/uri'), model_roots, cache)
    vw = ews.transform_mesh(v, Tl, col)

    xs = np.arange(-49.5, 49.1, 0.25)
    ys = np.arange(-24.5, 24.6, 0.25)
    elev = ews.rasterize_max_z(vw[f], xs, ys)
    gz = lambda x, y: ews.interp_grid(elev, xs[0], ys[0], 0.25, 0.25, x, y)  # noqa: E731

    os.makedirs(os.path.join(out_dir, 'meshes'), exist_ok=True)
    os.makedirs(os.path.join(out_dir, 'materials', 'scripts'), exist_ok=True)
    os.makedirs(os.path.join(out_dir, 'materials', 'textures'), exist_ok=True)

    _generate_mud_texture(os.path.join(out_dir, 'materials', 'textures', 'mud_texture.png'))

    with open(os.path.join(out_dir, 'materials', 'scripts', 'mud.material'), 'w', encoding='utf-8') as fp:
        fp.write("""material vrc/shoreline_mud
{
  receive_shadows on
  technique
  {
    pass
    {
      ambient 0.45 0.40 0.35 1.0
      diffuse 0.65 0.55 0.45 1.0
      specular 0.40 0.38 0.35 1.0 24.0

      texture_unit
      {
        texture mud_texture.png
        filtering anisotropic
        max_anisotropy 16
        scale 0.35 0.35
      }
    }
  }
}
""")

    with open(os.path.join(out_dir, 'model.config'), 'w', encoding='utf-8') as fp:
        fp.write("""<?xml version="1.0"?>
<model>
  <name>lake_mud_patches</name>
  <version>1.0</version>
  <sdf version="1.6">model.sdf</sdf>
  <description>
    Terrain-conforming organic shoreline mud patch COLLADA meshes and wet-mud texture
    for lake_coqui_survey.world and lake_tagged_survey.world.
    Generated by ugv_gazebo/scripts/coqui/make_lake_coqui_survey_world.py.
  </description>
</model>
""")

    # Build a valid reference model.sdf listing mud_patch_1 (worlds instantiate each patch directly)
    with open(os.path.join(out_dir, 'model.sdf'), 'w', encoding='utf-8') as fp:
        fp.write("""<?xml version="1.0"?>
<sdf version="1.6">
  <model name="lake_mud_patches">
    <static>true</static>
    <link name="link_0">
      <visual name="visual">
        <geometry>
          <mesh>
            <uri>model://lake_mud_patches/meshes/mud_patch_1.dae</uri>
            <scale>1 1 1</scale>
          </mesh>
        </geometry>
        <material>
          <script>
            <uri>model://lake_mud_patches/materials/scripts</uri>
            <uri>model://lake_mud_patches/materials/textures</uri>
            <name>vrc/shoreline_mud</name>
          </script>
        </material>
      </visual>
    </link>
  </model>
</sdf>
""")

    # Generate polar-ring organic mesh for each mud patch (local XY around (0,0), exact world Z)
    n_rings = 7
    n_ang = 32
    ring_fracs = np.linspace(0.18, 1.0, n_rings)
    # Interior sits +1.8 cm above terreno_lago (cleanly visible, zero z-fighting, invisible step
    # to 3D lidar), feathering smoothly down to -2.5 cm at r=1.0 so rim tucks underground cleanly.
    ring_dz = np.array([0.018, 0.018, 0.018, 0.017, 0.015, 0.008, -0.025])

    for name, cx, cy, rx, ry, yaw, phase in MUD_PATCH_SPECS:
        contour = mud_patch_contour(cx, cy, rx, ry, yaw, phase, n_ang=n_ang)
        dxy = contour - np.array([[cx, cy]])

        pts = [[0.0, 0.0, gz(cx, cy) + 0.018]]
        uvs = [[0.5, 0.5]]
        for rf, dz in zip(ring_fracs, ring_dz):
            for k in range(n_ang):
                lx, ly = float(rf * dxy[k, 0]), float(rf * dxy[k, 1])
                wx, wy = cx + lx, cy + ly
                pts.append([lx, ly, gz(wx, wy) + float(dz)])
                uvs.append([0.5 + lx / (2.0 * max(rx, ry)), 0.5 + ly / (2.0 * max(rx, ry))])

        pts_arr = np.asarray(pts, dtype=np.float64)
        uvs_arr = np.asarray(uvs, dtype=np.float64)

        tris = []
        # Center fan to ring 0 (indices 1..n_ang)
        for k in range(n_ang):
            kn = (k + 1) % n_ang
            tris.append([0, 1 + k, 1 + kn])
        # Consecutive ring strips
        for r_i in range(n_rings - 1):
            base0 = 1 + r_i * n_ang
            base1 = 1 + (r_i + 1) * n_ang
            for k in range(n_ang):
                kn = (k + 1) % n_ang
                tris.append([base0 + k, base1 + k, base1 + kn])
                tris.append([base0 + k, base1 + kn, base0 + kn])
        tris_arr = np.asarray(tris, dtype=np.int64)

        # Area-weighted smooth vertex normals
        a, b, c = pts_arr[tris_arr[:, 0]], pts_arr[tris_arr[:, 1]], pts_arr[tris_arr[:, 2]]
        fn = np.cross(b - a, c - a)
        vn = np.zeros_like(pts_arr)
        for col_i in range(3):
            np.add.at(vn, tris_arr[:, col_i], fn)
        vn /= np.linalg.norm(vn, axis=1, keepdims=True) + 1e-12

        dae_path = os.path.join(out_dir, 'meshes', f'{name}.dae')
        _write_collada_mesh(dae_path, name, pts_arr, tris_arr, vn, uvs_arr)


def gui_camera_pose(spawn, back, up, pitch):
    x, y, z, yaw = (float(v) for v in spawn[:4])
    return f'{x - back * math.cos(yaw):.3f} {y - back * math.sin(yaw):.3f} {z + up:.3f} 0 {pitch:.3f} {yaw:.3f}'


def set_gui_camera_pose(txt, pose):
    gui = re.search(r'<gui\b.*?</gui>', txt, flags=re.S)
    if gui is None:
        gui_block = (
            f"    <gui fullscreen='0'>\n"
            f"      <camera name='user_camera'>\n"
            f"        <pose frame=''>{pose}</pose>\n"
            f"        <view_controller>orbit</view_controller>\n"
            f"        <projection_type>perspective</projection_type>\n"
            f"      </camera>\n"
            f"    </gui>\n"
        )
        idx = txt.rindex('</world>')
        return txt[:idx] + gui_block + '  ' + txt[idx:]
    block, n = re.subn(
        r'(<camera\b.*?<pose\b[^>]*>)[^<]*(</pose>)',
        lambda m: m.group(1) + pose + m.group(2),
        gui.group(0), count=1, flags=re.S,
    )
    if n != 1:
        raise SystemExit('base world has <gui> without <camera><pose>')
    return txt[:gui.start()] + block + txt[gui.end():]


def set_physics_step(txt, step_size):
    rate = int(round(1.0 / step_size))
    phys = re.search(r'<physics\b.*?</physics>', txt, flags=re.S)
    if phys is None:
        return txt
    block = re.sub(r'(<max_step_size>)[^<]*(</max_step_size>)', rf'\g<1>{step_size:g}\g<2>', phys.group(0), count=1)
    block = re.sub(r'(<real_time_update_rate>)[^<]*(</real_time_update_rate>)', rf'\g<1>{rate}\g<2>', block, count=1)
    return txt[:phys.start()] + block + txt[phys.end():]


def set_spherical_coordinates(txt, lat, lon, elevation):
    sph = (
        '<spherical_coordinates>\n'
        '      <surface_model>EARTH_WGS84</surface_model>\n'
        f'      <latitude_deg>{lat}</latitude_deg>\n'
        f'      <longitude_deg>{lon}</longitude_deg>\n'
        f'      <elevation>{elevation}</elevation>\n'
        '      <heading_deg>0</heading_deg>\n'
        '    </spherical_coordinates>'
    )
    txt, n = re.subn(r'<spherical_coordinates>.*?</spherical_coordinates>', sph, txt, count=1, flags=re.S)
    if n != 1:
        raise SystemExit('base world has no <spherical_coordinates> block')
    return txt


def patch_tall_grass_passthrough(txt):
    """Set collide_without_contact=1 on every altaniv* tall-grass model so 8 cm wheels push through."""
    def _patch_block(m):
        block = m.group(0)
        return block.replace('<collide_without_contact>0</collide_without_contact>',
                             '<collide_without_contact>1</collide_without_contact>')

    return re.sub(r'<model name=["\']altaniv[^"\']*["\']>.*?</model>', _patch_block, txt, flags=re.S)


def patch_lago_water_model(txt, tagged=False):
    """Keep `lago` visual water box at z_top = 3.5209 m, add submerged lakebed collision (-0.45 m,
    mu = 0.08) so rovers physically sink underwater without falling to -inf, and normalize tagged
    water emissive to 4-channel RGBA."""
    lakebed_col = """        <collision name='lakebed_collision'>
          <laser_retro>0</laser_retro>
          <max_contacts>10</max_contacts>
          <pose frame=''>0 0 -0.45 0 -0 0</pose>
          <geometry>
            <box>
              <size>75.0997 37.8189 8.6983</size>
            </box>
          </geometry>
          <surface>
            <friction>
              <ode>
                <mu>0.08</mu>
                <mu2>0.08</mu2>
                <fdir1>0 0 0</fdir1>
                <slip1>0.0</slip1>
                <slip2>0.0</slip2>
              </ode>
            </friction>
            <bounce>
              <restitution_coefficient>0</restitution_coefficient>
              <threshold>1e+06</threshold>
            </bounce>
            <contact>
              <collide_without_contact>0</collide_without_contact>
              <ode>
                <soft_cfm>0</soft_cfm>
                <soft_erp>0.2</soft_erp>
                <kp>100000.0</kp>
                <kd>100.0</kd>
                <max_vel>0.1</max_vel>
                <min_depth>0.001</min_depth>
              </ode>
            </contact>
          </surface>
        </collision>"""

    m = re.search(r"<model name=['\"]lago['\"]>.*?</model>", txt, flags=re.S)
    if m is None:
        raise SystemExit('base world has no <model name="lago">')
    block = m.group(0)
    # Remove any existing surface-level collision block inside lago (present in legacy lake_tagged.world)
    block = re.sub(r'\s*<collision\b.*?</collision>', '', block, flags=re.S)
    if tagged:
        # Normalize 3-float <emissive>0.129 0.435 0.698</emissive> -> 4-float RGBA
        block = re.sub(r'<emissive>[^<]*</emissive>', f'<emissive>{WATER_EMISSIVE}</emissive>', block, count=1)
    # Insert submerged lakebed collision right after </visual>
    block = block.replace('</visual>', '</visual>\n' + lakebed_col, 1)
    return txt[:m.start()] + block + txt[m.end():]


def clean_tagged_postescable(txt):
    """Strip conflicting Gazebo/Grey <script> from postescable in tagged world so emissive tags render pure."""
    def _clean(m):
        block = m.group(0)
        if '<visual' not in block:
            return block
        block = re.sub(r'\s*<script>.*?</script>', '', block, flags=re.S)
        block = re.sub(r'<ambient>[^<]*</ambient>', '<ambient>0 0 0 1</ambient>', block)
        block = re.sub(r'<diffuse>[^<]*</diffuse>', '<diffuse>0 0 0 1</diffuse>', block)
        block = re.sub(r'<specular>[^<]*</specular>', '<specular>0 0 0 0</specular>', block)
        return block

    return re.sub(r"<model name=['\"]postescable['\"]>.*?</model>", _clean, txt, flags=re.S)


def mud_models_xml(tagged=False):
    blocks = []
    for name, cx, cy, _rx, _ry, _yaw, _phase in MUD_PATCH_SPECS:
        if tagged:
            mat = (
                "          <material>\n"
                "            <ambient>0 0 0 1</ambient>\n"
                "            <diffuse>0 0 0 1</diffuse>\n"
                "            <specular>0 0 0 0</specular>\n"
                f"            <emissive>{MUD_EMISSIVE}</emissive>\n"
                "          </material>"
            )
        else:
            mat = (
                "          <material>\n"
                "            <script>\n"
                "              <uri>model://lake_mud_patches/materials/scripts</uri>\n"
                "              <uri>model://lake_mud_patches/materials/textures</uri>\n"
                "              <name>vrc/shoreline_mud</name>\n"
                "            </script>\n"
                "          </material>"
            )
        blocks.append(f"""
    <model name='{name}'>
      <static>1</static>
      <allow_auto_disable>1</allow_auto_disable>
      <pose frame=''>{cx:.3f} {cy:.3f} 0 0 0 0</pose>
      <link name='link_0'>
        <pose frame=''>0 0 0 0 0 0</pose>
        <visual name='visual'>
          <pose frame=''>0 0 0 0 0 0</pose>
          <geometry>
            <mesh>
              <uri>model://lake_mud_patches/meshes/{name}.dae</uri>
              <scale>1 1 1</scale>
            </mesh>
          </geometry>
{mat}
          <transparency>0</transparency>
          <cast_shadows>0</cast_shadows>
        </visual>
        <self_collide>0</self_collide>
        <enable_wind>0</enable_wind>
        <kinematic>0</kinematic>
      </link>
    </model>""")
    return ''.join(blocks)


def frogs_xml(truth):
    spawn = truth['spawn']
    frogs = []
    for fr in truth['frogs']:
        x, y, z = fr['pos']
        yaw = float(fr['yaw']) if 'yaw' in fr else math.atan2(spawn[1] - y, spawn[0] - x)
        frogs.append(f"""
    <include>
      <name>{fr['id']}</name>
      <uri>model://coqui_frog</uri>
      <static>true</static>
      <pose>{x} {y} {z} 0 0 {yaw:.3f}</pose>
    </include>""")
    return ''.join(frogs)


def build_world(base_path, out_path, truth, lat, lon, elevation, cam_pose, physics_step, tagged=False):
    txt = open(base_path, encoding='utf-8').read()
    if physics_step > 0:
        txt = set_physics_step(txt, physics_step)
    txt = set_spherical_coordinates(txt, lat, lon, elevation)
    txt = set_gui_camera_pose(txt, cam_pose)
    txt = patch_tall_grass_passthrough(txt)
    txt = patch_lago_water_model(txt, tagged=tagged)
    if tagged:
        txt = clean_tagged_postescable(txt)

    mud_block = '    <!-- Terrain-conforming shoreline mud patches (visual + semantic) -->' + mud_models_xml(tagged=tagged)
    extras = mud_block
    if not tagged:
        extras += (
            '\n    <!-- Coqui frogs (generated from '
            + os.path.relpath(DEFAULT_TRUTH, SRC) + ') -->'
            + frogs_xml(truth)
        )
    idx = txt.rindex('</world>')
    txt = txt[:idx] + extras + '\n  ' + txt[idx:]
    # Validate well-formed XML before writing
    ET.fromstring(txt)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, 'w', encoding='utf-8') as f:
        f.write(txt)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--truth', default=DEFAULT_TRUTH)
    ap.add_argument('--base', default=DEFAULT_BASE)
    ap.add_argument('--tagged-base', default=DEFAULT_TAGGED_BASE)
    ap.add_argument('--out', default=DEFAULT_OUT)
    ap.add_argument('--tagged-out', default=DEFAULT_TAGGED_OUT)
    ap.add_argument('--model-root', action='append', default=[])
    ap.add_argument('--lat', type=float, default=18.3000)
    ap.add_argument('--lon', type=float, default=-65.7800)
    ap.add_argument('--elevation', type=float, default=600.0)
    ap.add_argument('--cam-back', type=float, default=GUI_CAM_BACK_M)
    ap.add_argument('--cam-up', type=float, default=GUI_CAM_UP_M)
    ap.add_argument('--cam-pitch', type=float, default=GUI_CAM_PITCH)
    ap.add_argument('--physics-step', type=float, default=0.002)
    a = ap.parse_args()

    roots = ews.default_model_roots(a.model_root)
    truth = yaml.safe_load(open(a.truth, encoding='utf-8'))
    cam_pose = gui_camera_pose(truth['spawn'], a.cam_back, a.cam_up, a.cam_pitch)

    generate_mud_patch_assets(a.base, roots, out_dir=MUD_MODEL_DIR)
    build_world(a.base, a.out, truth, a.lat, a.lon, a.elevation, cam_pose, a.physics_step, tagged=False)
    build_world(a.tagged_base, a.tagged_out, truth, a.lat, a.lon, a.elevation, cam_pose, a.physics_step, tagged=True)

    print(f'wrote {MUD_MODEL_DIR}: {len(MUD_PATCH_SPECS)} mud patches')
    print(f'wrote {a.out}: {len(truth["frogs"])} frogs, 500 Hz physics, GUI camera {cam_pose}')
    print(f'wrote {a.tagged_out}: 1:1 semantic-tagged survey world')


if __name__ == '__main__':
    main()
