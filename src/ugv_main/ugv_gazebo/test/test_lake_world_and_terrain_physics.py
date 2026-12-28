"""Offline unit tests for Lake survey world parity, world_scenes.npz lake extraction,
and simulation-side TerrainPhysicsNode polygon/zone/wrench math.
"""
import importlib.util
import math
import os
import xml.etree.ElementTree as ET

import numpy as np
import yaml

PKG_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))         # ugv_gazebo
SRC_MAIN = os.path.abspath(os.path.join(PKG_ROOT, '..'))                          # src/ugv_main
WS_ROOT = os.path.abspath(os.path.join(SRC_MAIN, '..', '..'))


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


tp = _load_module('terrain_physics_node', os.path.join(PKG_ROOT, 'scripts', 'terrain_physics_node.py'))
ews = _load_module('extract_world_scenes', os.path.join(PKG_ROOT, 'scripts', 'coqui', 'extract_world_scenes.py'))


# ---------------------------------------------------------------------------
# 1. Pure-Python polygon & terrain physics math tests
# ---------------------------------------------------------------------------

def test_point_in_polygon_convex_concave_and_boundary():
    square = [(0.0, 0.0), (4.0, 0.0), (4.0, 4.0), (0.0, 4.0)]
    assert tp.point_in_polygon(2.0, 2.0, square) is True
    assert tp.point_in_polygon(0.0, 2.0, square) is True   # edge hit
    assert tp.point_in_polygon(4.0, 4.0, square) is True   # vertex hit
    assert tp.point_in_polygon(-0.1, 2.0, square) is False
    assert tp.point_in_polygon(5.0, 5.0, square) is False

    # Concave L-shape
    l_poly = [(0.0, 0.0), (4.0, 0.0), (4.0, 1.0), (1.0, 1.0), (1.0, 4.0), (0.0, 4.0)]
    assert tp.point_in_polygon(0.5, 3.5, l_poly) is True
    assert tp.point_in_polygon(3.5, 0.5, l_poly) is True
    assert tp.point_in_polygon(2.5, 2.5, l_poly) is False  # inside concave cutout


def test_hazard_map_zone_priority_and_wrenches():
    doc = {
        'profile': 'custom_lake',
        'water_z': 3.52,
        'water_polygons': [[(-10.0, 5.0), (0.0, 5.0), (0.0, 15.0), (-10.0, 15.0)]],
        'mud_polygons': [[(0.0, 0.0), (4.0, 0.0), (4.0, 3.0), (0.0, 3.0)]],
        'grass_centers': [[10.0, 10.0, 4.2]],
        'grass_radius_m': 0.8,
    }
    hmap = tp.TerrainHazardMap.from_yaml_dict(doc)
    assert hmap.has_hazards is True

    # Deep water drowning -> strong opposing drag, downward sinkage, yaw damping, clamped ODE-safe
    q_wat = hmap.query(-5.0, 10.0, 3.20)
    assert q_wat.zone == 'water_drowning' and q_wat.in_water is True
    assert abs(q_wat.water_depth_m - 0.32) < 1e-6
    w_wat = tp.compute_hazard_wrench(q_wat, vx=0.6, vy=0.2, vz=0.0, wz=0.5, sim_time_s=1.0)
    assert w_wat.is_nonzero is True
    assert w_wat.fx < 0.0 and w_wat.fy < 0.0        # opposes velocity
    assert w_wat.fz < 0.0                           # gentle sinking near surface
    assert w_wat.tz < 0.0                           # opposes yaw rate
    assert math.hypot(w_wat.fx, w_wat.fy) <= tp.TerrainPhysicsParams().water_max_force_n + 1e-6

    # High-velocity clamp check (ODE numerical safety)
    w_fast = tp.compute_hazard_wrench(q_wat, vx=50.0, vy=-30.0, vz=0.0, wz=20.0)
    assert math.hypot(w_fast.fx, w_fast.fy) <= tp.TerrainPhysicsParams().water_max_force_n + 1e-6
    assert abs(w_fast.tz) <= tp.TerrainPhysicsParams().water_max_torque_nm + 1e-6

    # Mud patch -> moderate opposing drag + non-zero slip torque + light sinkage
    q_mud = hmap.query(2.0, 1.5, 4.10)
    assert q_mud.zone == 'mud' and q_mud.in_mud is True and q_mud.mud_patch_index == 0
    w_mud = tp.compute_hazard_wrench(q_mud, vx=0.5, vy=0.0, vz=0.0, wz=0.0, sim_time_s=0.35)
    assert w_mud.is_nonzero is True
    assert w_mud.fx < 0.0 and abs(w_mud.fx) < abs(w_wat.fx)
    assert w_mud.fz < 0.0
    assert abs(w_mud.tz) > 0.05                     # wheel-slip yaw disturbance

    # Tall grass -> mild drag only when moving, zero vertical/yaw disturbance
    q_gr = hmap.query(10.3, 10.2, 4.20)
    assert q_gr.zone == 'tall_grass' and q_gr.in_grass is True
    w_gr = tp.compute_hazard_wrench(q_gr, vx=0.5, vy=0.0, vz=0.0, wz=0.0)
    assert w_gr.is_nonzero is True and w_gr.fx < 0.0 and abs(w_gr.fx) < abs(w_mud.fx)
    assert w_gr.fz == 0.0 and w_gr.tz == 0.0
    w_gr_still = tp.compute_hazard_wrench(q_gr, vx=0.0, vy=0.0, vz=0.0, wz=0.0)
    assert w_gr_still.is_nonzero is False

    # Dry ground -> zero wrench
    q_dry = hmap.query(20.0, 20.0, 4.50)
    assert q_dry.zone == 'dry'
    w_dry = tp.compute_hazard_wrench(q_dry, vx=0.5, vy=0.0, vz=0.0, wz=0.2)
    assert w_dry.is_nonzero is False and w_dry.fx == 0.0 and w_dry.tz == 0.0


def test_hazard_map_graceful_noop_for_worlds_without_water_or_mud():
    npz = os.path.join(SRC_MAIN, 'ugv_audio', 'config', 'sim_truth', 'world_scenes.npz')
    # Park has no water, no mud, and no tall grass drag -> complete no-op
    park_map = tp.TerrainHazardMap.from_npz(npz, 'park')
    assert park_map.has_hazards is False
    assert park_map.query(35.0, 0.0, 3.0).zone == 'dry'

    # Unknown / missing profile gracefully yields empty hazard map
    empty_map = tp.TerrainHazardMap.from_npz(npz, 'nonexistent_world')
    assert empty_map.has_hazards is False
    assert empty_map.query(0.0, 0.0, 0.0).zone == 'dry'


# ---------------------------------------------------------------------------
# 2. Lake survey world, tagged world, profile, truth, and world_scenes.npz parity
# ---------------------------------------------------------------------------

def test_lake_world_tagged_parity_profile_and_truth():
    w_survey = os.path.join(PKG_ROOT, 'worlds', 'lake_coqui_survey.world')
    w_tagged = os.path.join(PKG_ROOT, 'worlds', 'lake_tagged_survey.world')
    p_prof = os.path.join(SRC_MAIN, 'ugv_coqui_behavior', 'config', 'profiles', 'lake.yaml')
    p_truth = os.path.join(SRC_MAIN, 'ugv_audio', 'config', 'sim_truth', 'lake_survey.yaml')
    npz_path = os.path.join(SRC_MAIN, 'ugv_audio', 'config', 'sim_truth', 'world_scenes.npz')

    for p in (w_survey, w_tagged, p_prof, p_truth, npz_path):
        assert os.path.isfile(p), f'missing expected artifact: {p}'

    w1, sm1, _ = ews.parse_world_state(w_survey)
    w2, sm2, _ = ews.parse_world_state(w_tagged)

    # 500 Hz physics on both worlds
    for w in (w1, w2):
        assert abs(float(w.findtext('physics/max_step_size')) - 0.002) < 1e-6
        assert int(float(w.findtext('physics/real_time_update_rate'))) == 500

    # 1:1 non-frog model names and poses between survey and tagged worlds
    m1 = {m.attrib['name']: m for m in w1.findall('model')}
    m2 = {m.attrib['name']: m for m in w2.findall('model')}
    assert set(m1.keys()) == set(m2.keys())
    assert len([k for k in m1 if k.startswith('mud_patch_')]) == 5
    for mn in m1:
        p1 = sm1.get(mn, ews.pose_to_mat(m1[mn].findtext('pose')))
        p2 = sm2.get(mn, ews.pose_to_mat(m2[mn].findtext('pose')))
        assert np.allclose(p1, p2, atol=1e-4), f'pose mismatch on {mn}'

    # All 99 tall-grass clumps are pass-through (collide_without_contact=1)
    for label, w in (('survey', w1), ('tagged', w2)):
        grass_models = [m for m in w.findall('model') if m.attrib['name'].startswith('altaniv')]
        assert len(grass_models) == 99, f'{label}: expected 99 altaniv models'
        for gm in grass_models:
            for c in gm.findall('.//collision'):
                assert (c.findtext('surface/contact/collide_without_contact') or '').strip() == '1'

    # Water box has submerged lakebed collision (-0.45 m) while visual stays at 0
    lago = m1['lago']
    assert lago.find('link/visual/geometry/box/size') is not None
    col_pose = [float(v) for v in lago.findtext('link/collision/pose').split()]
    assert col_pose[2] <= -0.35

    # Tagged world has distinct emissive colors for ground, water, mud, grass, bush, tree trunk/crown
    emissives = {}
    for mn, m in m2.items():
        for v in m.findall('link/visual'):
            em = ' '.join((v.findtext('material/emissive') or '').split())
            assert em, f'tagged model {mn} missing emissive color'
            assert v.find('material/script') is None, f'tagged model {mn} still has conflicting <script>'
            emissives.setdefault(mn, set()).add(em)
    assert '0 1 0 1' in emissives['terreno_lago']
    assert '0.129 0.435 0.698 1' in emissives['lago']
    assert '1 0.5 0 1' in emissives['mud_patch_1']
    assert '0 0 1 1' in emissives['arbusto2']
    assert {'1 0 1 1', '1 1 0 1'} == emissives['tree_8']
    assert '0.38 0.5 0.219 1' in emissives['altaniv']

    # Profile, truth, frogs, and world_scenes.npz lake hazards alignment
    prof = yaml.safe_load(open(p_prof, encoding='utf-8'))
    truth = yaml.safe_load(open(p_truth, encoding='utf-8'))
    ip = prof['initial_pose']
    sp = truth['spawn']
    assert abs(ip[0] - sp[0]) < 1e-3 and abs(ip[1] - sp[1]) < 1e-3 and abs(ip[3] - sp[3]) < 1e-3
    assert 0.04 <= (sp[2] - ip[2]) <= 0.15

    area = prof['survey']['coqui_survey']['ros__parameters']['survey_area']
    gc = prof['nav2']['global_costmap']['global_costmap']['ros__parameters']
    assert gc['width'] >= (area[1] - area[0]) + 10.0
    assert gc['height'] >= (area[3] - area[2]) + 10.0

    # Lake hazard map from regenerated world_scenes.npz
    lake_map = tp.TerrainHazardMap.from_npz(npz_path, 'lake')
    assert lake_map.has_hazards is True
    assert lake_map.water_z is not None and abs(lake_map.water_z - 3.5209) < 0.01
    assert len(lake_map.mud_polygons) == 5
    # Spawn is strictly on dry land
    assert lake_map.query(sp[0], sp[1], sp[2]).zone == 'dry'
    # Deep NW basin is classified as water_drowning
    assert lake_map.query(-20.0, 12.0, 3.40).zone == 'water_drowning'
    # Mud patch centers are classified as mud
    assert lake_map.query(-5.5, 5.5, 4.02).zone == 'mud'
    assert lake_map.query(3.0, 3.5, 4.35).zone == 'mud'

    # All 6 frogs match lake_coqui_survey.world, sit inside survey_area, and are NEVER underwater or in mud
    inc_frogs = {
        inc.findtext('name'): [float(v) for v in inc.findtext('pose').split()[:3]]
        for inc in w1.findall('include')
        if (inc.findtext('name') or '').startswith('coqui_')
    }
    assert len(inc_frogs) == 6
    for fr in truth['frogs']:
        fx, fy, fz = fr['pos']
        assert inc_frogs[fr['id']] == [fx, fy, fz]
        assert area[0] + 1.0 <= fx <= area[1] - 1.0
        assert area[2] + 1.0 <= fy <= area[3] - 1.0
        q = lake_map.query(fx, fy, fz)
        assert not q.in_water and not q.in_mud, f'frog {fr["id"]} placed in hazard zone: {q}'

    # Verify extracted world_scenes.npz lake arrays contain zero underwater/mud candidates
    with np.load(npz_path, allow_pickle=False) as zf:
        assert 'lake_grid_z' in zf and 'lake_water_mask' in zf and 'lake_mud_polygons' in zf
        assert 'lake_obstacles' in zf and np.any(zf['lake_obstacles'][:, 3] == 3.0)  # water keep-out discs
        for key in ('lake_bushes', 'lake_tree_perches', 'lake_grass'):
            arr = zf[key]
            assert len(arr) > 0, f'empty {key}'
            for row in arr:
                q = lake_map.query(float(row[0]), float(row[1]), float(row[2]))
                assert not q.in_water and not q.in_mud, f'{key} candidate inside water/mud: {row}'
