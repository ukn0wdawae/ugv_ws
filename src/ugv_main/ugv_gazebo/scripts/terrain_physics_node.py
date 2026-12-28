#!/usr/bin/env python3
"""Simulation-side Terrain Physics Hazard node for Gazebo Classic.

STRICTLY SIMULATION-SIDE ("the world"). Robot-side nodes MUST NEVER subscribe to `/sim/*`
or read `world_scenes.npz`.

What it does:
  1. Tracks the rover's ground-truth world pose and velocity from `/ugv_gt_odom`
     (published by `ugv_pro_audio`'s `libgazebo_ros_p3d.so` plugin) and optionally
     `/gazebo/model_states` (`gazebo_msgs/msg/ModelStates`).
  2. Loads world terrain hazard geometry (water basin mask & surface height, shoreline mud
     polygons, tall-grass clump centers) from `world_scenes.npz` and/or an optional YAML file.
     If the active world has no water/mud/grass hazards, gracefully operates as a no-op.
  3. Applies real physical consequences in Gazebo Classic via `/apply_link_wrench`
     (`gazebo_msgs/srv/ApplyLinkWrench`, served by `libgazebo_ros_force_system.so`):
       - **Deep Water (`water_drowning`)**: strong hydrodynamic linear + quadratic drag
         opposing horizontal motion, yaw damping, downward sinkage force, drowning event log.
       - **Shoreline Mud (`mud`)**: viscous rolling resistance drag + velocity-proportional
         wheel-slip yaw disturbance torque + light downward sinkage.
       - **Tall Grass (`tall_grass`)**: mild foliage speed drag without stalling the rover.
       - **Dry Ground (`dry`)**: zero wrench; clears applied wrenches on zone exit.
  4. Publishes JSON hazard telemetry on `/sim/terrain_hazard` (`std_msgs/msg/String`) for
     simulation grading and diagnostics.

Pure geometry & physics math functions (`point_in_polygon`, `TerrainHazardMap`,
`compute_hazard_wrench`) have zero ROS dependencies so offline unit tests can exercise them.
"""
import dataclasses
import json
import math
import os
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Pure-Python / NumPy Hazard Geometry & Physics Engine (ROS-free for testing)
# ---------------------------------------------------------------------------

def point_in_polygon(x: float, y: float, polygon: Sequence[Sequence[float]]) -> bool:
    """Ray-casting point-in-polygon check for an N x 2 vertex sequence (handles convex & concave)."""
    n = len(polygon)
    if n < 3:
        return False
    inside = False
    j = n - 1
    for i in range(n):
        xi, yi = float(polygon[i][0]), float(polygon[i][1])
        xj, yj = float(polygon[j][0]), float(polygon[j][1])
        # Check exact vertex/edge boundary hit via segment distance
        dx, dy = xj - xi, yj - yi
        seg_len2 = dx * dx + dy * dy
        if seg_len2 > 1e-18:
            t = ((x - xi) * dx + (y - yi) * dy) / seg_len2
            if 0.0 <= t <= 1.0:
                px, py = xi + t * dx, yi + t * dy
                if (x - px) ** 2 + (y - py) ** 2 <= 1e-12:
                    return True
        if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / (yj - yi) + xi):
            inside = not inside
        j = i
    return inside


@dataclasses.dataclass
class HazardQueryResult:
    zone: str                  # 'dry' | 'tall_grass' | 'mud' | 'water_drowning'
    water_depth_m: float = 0.0
    in_water: bool = False
    in_mud: bool = False
    in_grass: bool = False
    mud_patch_index: int = -1


@dataclasses.dataclass
class WrenchCommand:
    fx: float = 0.0
    fy: float = 0.0
    fz: float = 0.0
    tx: float = 0.0
    ty: float = 0.0
    tz: float = 0.0
    is_nonzero: bool = False


@dataclasses.dataclass
class TerrainPhysicsParams:
    """Physically scaled drag & slip parameters for a ~3.75 kg 6-wheel UGV rover."""
    # Water (drowning): high viscous drag + yaw damping + gentle downward sinkage
    water_drag_lin: float = 45.0       # N / (m/s)
    water_drag_quad: float = 35.0      # N / (m/s)^2
    water_max_force_n: float = 60.0
    water_yaw_damp: float = 4.0        # N*m / (rad/s)
    water_max_torque_nm: float = 6.0
    water_sink_force_n: float = -12.0  # downward N when submerged near surface
    water_surface_margin_m: float = 0.08

    # Mud: noticeable viscous drag + oscillatory wheel-slip yaw torque + light sinkage
    mud_drag_lin: float = 16.0         # N / (m/s)
    mud_drag_quad: float = 12.0        # N / (m/s)^2
    mud_max_force_n: float = 22.0
    mud_slip_torque_gain: float = 0.85 # N*m / (m/s)
    mud_slip_freq_hz: float = 0.70
    mud_max_torque_nm: float = 1.2
    mud_sink_force_n: float = -4.0

    # Tall grass: mild foliage drag (slows rover slightly without stalling)
    grass_radius_m: float = 0.75
    grass_drag_lin: float = 5.5        # N / (m/s)
    grass_max_force_n: float = 8.0


class TerrainHazardMap:
    """In-memory simulation hazard representation for one world profile."""

    def __init__(
        self,
        profile: str = '',
        water_mask: Optional[np.ndarray] = None,
        grid_meta: Optional[Sequence[float]] = None,
        water_z: Optional[float] = None,
        water_box: Optional[Sequence[float]] = None,
        water_polygons: Sequence[np.ndarray] = (),
        mud_polygons: Sequence[np.ndarray] = (),
        grass_centers: Optional[np.ndarray] = None,
        grass_radius_m: float = 0.75,
    ):
        self.profile = (profile or '').strip().lower()
        self.water_mask = np.asarray(water_mask, dtype=np.uint8) if water_mask is not None else None
        self.grid_meta = tuple(float(v) for v in grid_meta) if grid_meta is not None else None
        self.water_z = float(water_z) if water_z is not None else None
        self.water_box = tuple(float(v) for v in water_box) if water_box is not None else None
        self.water_polygons: List[np.ndarray] = [
            np.asarray(p, dtype=np.float64) for p in water_polygons if len(p) >= 3
        ]
        self.mud_polygons: List[np.ndarray] = [
            np.asarray(p, dtype=np.float64) for p in mud_polygons if len(p) >= 3
        ]
        self.mud_bboxes: List[Tuple[float, float, float, float]] = [
            (float(p[:, 0].min()), float(p[:, 0].max()), float(p[:, 1].min()), float(p[:, 1].max()))
            for p in self.mud_polygons
        ]
        if grass_centers is not None and len(grass_centers) > 0:
            gc = np.asarray(grass_centers, dtype=np.float64)
            self.grass_xy = gc[:, :2].copy()
        else:
            self.grass_xy = np.zeros((0, 2), dtype=np.float64)
        self.grass_radius_m = float(grass_radius_m)

    @property
    def has_hazards(self) -> bool:
        has_water = (
            (self.water_mask is not None and bool(np.any(self.water_mask > 0)))
            or len(self.water_polygons) > 0
        )
        return has_water or len(self.mud_polygons) > 0 or len(self.grass_xy) > 0

    @classmethod
    def from_npz(cls, npz_path: str, profile: str, grass_radius_m: float = 0.75) -> 'TerrainHazardMap':
        pref = _normalize_profile(profile)
        if not npz_path or not os.path.isfile(npz_path) or not pref:
            return cls(profile=pref, grass_radius_m=grass_radius_m)
        with np.load(npz_path, allow_pickle=False) as zf:
            files = set(zf.files)
            water_mask = zf[f'{pref}_water_mask'] if f'{pref}_water_mask' in files else None
            grid_meta = zf[f'{pref}_grid_meta'] if f'{pref}_grid_meta' in files else None
            water_z = float(zf[f'{pref}_water_z'][0]) if f'{pref}_water_z' in files else None
            water_box = zf[f'{pref}_water_box'] if f'{pref}_water_box' in files else None
            mud_raw = zf[f'{pref}_mud_polygons'] if f'{pref}_mud_polygons' in files else None
            mud_polys = [mud_raw[i] for i in range(len(mud_raw))] if mud_raw is not None and mud_raw.ndim == 3 else []
            # Park uses `park_grass` for shaded lawn/benches rather than tall grass; only drag on real altaniv* grass
            grass_centers = zf[f'{pref}_grass'] if (f'{pref}_grass' in files and pref != 'park') else None
        return cls(
            profile=pref,
            water_mask=water_mask,
            grid_meta=grid_meta,
            water_z=water_z,
            water_box=water_box,
            mud_polygons=mud_polys,
            grass_centers=grass_centers,
            grass_radius_m=grass_radius_m,
        )

    @classmethod
    def from_yaml_dict(cls, doc: Dict, profile: str = '', grass_radius_m: float = 0.75) -> 'TerrainHazardMap':
        if not isinstance(doc, dict):
            return cls(profile=profile, grass_radius_m=grass_radius_m)
        water_z = doc.get('water_z', None)
        water_polys = [np.asarray(p, dtype=np.float64) for p in doc.get('water_polygons', [])]
        mud_polys = [np.asarray(p, dtype=np.float64) for p in doc.get('mud_polygons', [])]
        grass_raw = doc.get('grass_centers', [])
        grass_arr = np.asarray(grass_raw, dtype=np.float64) if grass_raw else None
        return cls(
            profile=profile or str(doc.get('profile', '')),
            water_z=float(water_z) if water_z is not None else None,
            water_polygons=water_polys,
            mud_polygons=mud_polys,
            grass_centers=grass_arr,
            grass_radius_m=float(doc.get('grass_radius_m', grass_radius_m)),
        )

    def _in_water_footprint(self, x: float, y: float) -> bool:
        if self.water_mask is not None and self.grid_meta is not None:
            x0, y0, dx, dy = self.grid_meta
            ny, nx = self.water_mask.shape
            ix = int(round((x - x0) / dx))
            iy = int(round((y - y0) / dy))
            if 0 <= ix < nx and 0 <= iy < ny and int(self.water_mask[iy, ix]) > 0:
                return True
        for poly in self.water_polygons:
            if point_in_polygon(x, y, poly):
                return True
        return False

    def query(self, x: float, y: float, z: float, surface_margin_m: float = 0.08) -> HazardQueryResult:
        """Classify terrain hazard at world pose `(x, y, z)` (priority: water > mud > grass > dry)."""
        in_water_xy = self._in_water_footprint(x, y)
        water_depth = 0.0
        if self.water_z is not None:
            in_box = True
            if self.water_box is not None:
                wx0, wx1, wy0, wy1, _ = self.water_box
                in_box = (wx0 <= x <= wx1) and (wy0 <= y <= wy1)
            submerged = in_box and (z <= self.water_z + surface_margin_m)
            if in_water_xy or submerged:
                water_depth = max(0.0, self.water_z - z)
                return HazardQueryResult(
                    zone='water_drowning',
                    water_depth_m=water_depth,
                    in_water=True,
                )
        elif in_water_xy:
            return HazardQueryResult(zone='water_drowning', water_depth_m=0.5, in_water=True)

        for idx, (poly, (bx0, bx1, by0, by1)) in enumerate(zip(self.mud_polygons, self.mud_bboxes)):
            if bx0 <= x <= bx1 and by0 <= y <= by1 and point_in_polygon(x, y, poly):
                return HazardQueryResult(zone='mud', in_mud=True, mud_patch_index=idx)

        if len(self.grass_xy) > 0:
            d2 = (self.grass_xy[:, 0] - x) ** 2 + (self.grass_xy[:, 1] - y) ** 2
            if float(np.min(d2)) <= self.grass_radius_m ** 2:
                return HazardQueryResult(zone='tall_grass', in_grass=True)

        return HazardQueryResult(zone='dry')


def _clamp_vec2(fx: float, fy: float, max_mag: float) -> Tuple[float, float]:
    mag = math.hypot(fx, fy)
    if mag <= max_mag or mag < 1e-12:
        return fx, fy
    s = max_mag / mag
    return fx * s, fy * s


def compute_hazard_wrench(
    hazard: HazardQueryResult,
    vx: float,
    vy: float,
    vz: float,
    wz: float,
    sim_time_s: float = 0.0,
    params: Optional[TerrainPhysicsParams] = None,
) -> WrenchCommand:
    """Compute world-frame linear drag / sinkage force and yaw slip/damping torque."""
    p = params if params is not None else TerrainPhysicsParams()
    speed_xy = math.hypot(vx, vy)

    if hazard.zone == 'water_drowning':
        drag_scale = p.water_drag_lin + p.water_drag_quad * speed_xy
        fx, fy = _clamp_vec2(-drag_scale * vx, -drag_scale * vy, p.water_max_force_n)
        # Apply gentle negative buoyancy when near/above lakebed; damp vertical bobbing
        fz = p.water_sink_force_n - 15.0 * vz if hazard.water_depth_m < 0.35 else -15.0 * vz
        fz = max(-25.0, min(15.0, fz))
        tz = max(-p.water_max_torque_nm, min(p.water_max_torque_nm, -p.water_yaw_damp * wz))
        return WrenchCommand(fx=fx, fy=fy, fz=fz, tz=tz, is_nonzero=True)

    if hazard.zone == 'mud':
        drag_scale = p.mud_drag_lin + p.mud_drag_quad * speed_xy
        fx, fy = _clamp_vec2(-drag_scale * vx, -drag_scale * vy, p.mud_max_force_n)
        # Deterministic oscillatory lateral/yaw slip disturbance proportional to travel speed
        slip_wave = math.sin(2.0 * math.pi * p.mud_slip_freq_hz * sim_time_s + 0.7 * max(hazard.mud_patch_index, 0))
        tz = p.mud_slip_torque_gain * speed_xy * slip_wave - 0.35 * wz
        tz = max(-p.mud_max_torque_nm, min(p.mud_max_torque_nm, tz))
        fz = p.mud_sink_force_n
        return WrenchCommand(fx=fx, fy=fy, fz=fz, tz=tz, is_nonzero=True)

    if hazard.zone == 'tall_grass':
        if speed_xy < 1e-3:
            return WrenchCommand(is_nonzero=False)
        fx, fy = _clamp_vec2(-p.grass_drag_lin * vx, -p.grass_drag_lin * vy, p.grass_max_force_n)
        return WrenchCommand(fx=fx, fy=fy, fz=0.0, tz=0.0, is_nonzero=True)

    return WrenchCommand(is_nonzero=False)


def _normalize_profile(name: str) -> str:
    w = (name or '').strip().lower()
    for key in ('lake', 'forest', 'hill', 'park'):
        if key in w:
            return key
    return w


def default_world_scenes_path() -> str:
    here = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        os.path.abspath(os.path.join(here, '..', '..', 'ugv_audio', 'config', 'sim_truth', 'world_scenes.npz')),
    ]
    try:
        from ament_index_python.packages import get_package_share_directory
        candidates.insert(0, os.path.join(
            get_package_share_directory('ugv_audio'), 'config', 'sim_truth', 'world_scenes.npz'))
    except Exception:
        pass
    for c in candidates:
        if os.path.isfile(c):
            return c
    return ''


# ---------------------------------------------------------------------------
# ROS 2 Simulation-Side Node (only imported/instantiated at runtime)
# ---------------------------------------------------------------------------

def _run_ros_node():
    import rclpy
    from rclpy.duration import Duration
    from rclpy.executors import ExternalShutdownException
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from gazebo_msgs.msg import ModelStates
    from gazebo_msgs.srv import ApplyLinkWrench, LinkRequest
    from nav_msgs.msg import Odometry
    from std_msgs.msg import String
    import yaml

    class TerrainPhysicsNode(Node):
        def __init__(self):
            super().__init__('terrain_physics_node')
            self.declare_parameter('profile', 'forest')
            self.declare_parameter('robot_model', 'ugv_pro_audio')
            self.declare_parameter('target_link', 'ugv_pro_audio::base_link')
            self.declare_parameter('world_scenes_path', '')
            self.declare_parameter('hazards_yaml', '')
            self.declare_parameter('update_hz', 10.0)
            self.declare_parameter('apply_wrench', True)
            self.declare_parameter('grass_radius_m', 0.75)

            profile = str(self.get_parameter('profile').value)
            self.robot_model = str(self.get_parameter('robot_model').value)
            self.target_link = str(self.get_parameter('target_link').value)
            self.apply_wrench_enabled = bool(self.get_parameter('apply_wrench').value)
            self.update_hz = max(1.0, float(self.get_parameter('update_hz').value))
            grass_r = float(self.get_parameter('grass_radius_m').value)

            hazards_yaml = str(self.get_parameter('hazards_yaml').value).strip()
            scenes_path = str(self.get_parameter('world_scenes_path').value).strip() or default_world_scenes_path()

            if hazards_yaml and os.path.isfile(hazards_yaml):
                doc = yaml.safe_load(open(hazards_yaml, encoding='utf-8')) or {}
                self.hazard_map = TerrainHazardMap.from_yaml_dict(doc, profile=profile, grass_radius_m=grass_r)
                src_desc = hazards_yaml
            else:
                self.hazard_map = TerrainHazardMap.from_npz(scenes_path, profile=profile, grass_radius_m=grass_r)
                src_desc = f'{scenes_path} (profile={self.hazard_map.profile})'

            self.params = TerrainPhysicsParams(grass_radius_m=grass_r)
            self.pose_xyz = None
            self.have_gt_odom = False
            self.last_summary_s = None
            self.max_z = -math.inf
            self.vel_xyz = (0.0, 0.0, 0.0)
            self.wz = 0.0
            self.last_zone = 'dry'
            self.wrench_active = False
            self.drowned = False
            self.drowning_events = 0
            self.time_in_water_s = 0.0
            self.time_in_mud_s = 0.0
            self.time_in_grass_s = 0.0
            self.last_tick_sec = None

            self.pub_hazard = self.create_publisher(String, '/sim/terrain_hazard', 10)
            self.create_subscription(Odometry, '/ugv_gt_odom', self._on_gt_odom, qos_profile_sensor_data)
            self.create_subscription(ModelStates, '/gazebo/model_states', self._on_model_states, 10)

            self.cli_apply = self.create_client(ApplyLinkWrench, '/apply_link_wrench')
            self.cli_clear = self.create_client(LinkRequest, '/clear_link_wrenches')
            self.timer = self.create_timer(1.0 / self.update_hz, self._on_timer)

            self.get_logger().info(
                f'[terrain_physics] loaded {src_desc}: has_hazards={self.hazard_map.has_hazards}, '
                f'water_z={self.hazard_map.water_z}, mud_patches={len(self.hazard_map.mud_polygons)}, '
                f'grass_clumps={len(self.hazard_map.grass_xy)}'
            )

        def _on_gt_odom(self, msg: Odometry):
            p = msg.pose.pose.position
            self.have_gt_odom = True
            tw = msg.twist.twist
            self.pose_xyz = (float(p.x), float(p.y), float(p.z))
            # This world's P3D plugin uses the world frame.
            self.vel_xyz = (float(tw.linear.x), float(tw.linear.y), float(tw.linear.z))
            self.wz = float(tw.angular.z)

        def _on_model_states(self, msg: ModelStates):
            if self.have_gt_odom:
                return  # prefer 25 Hz /ugv_gt_odom when active
            try:
                idx = msg.name.index(self.robot_model)
            except ValueError:
                return
            p = msg.pose[idx].position
            tw = msg.twist[idx]
            self.pose_xyz = (float(p.x), float(p.y), float(p.z))
            self.vel_xyz = (float(tw.linear.x), float(tw.linear.y), float(tw.linear.z))
            self.wz = float(tw.angular.z)

        def _send_wrench(self, cmd: WrenchCommand):
            if not self.apply_wrench_enabled:
                return
            if cmd.is_nonzero:
                if not self.cli_apply.service_is_ready():
                    return
                req = ApplyLinkWrench.Request()
                req.link_name = self.target_link
                req.reference_frame = ''  # Gazebo world frame
                req.wrench.force.x = float(cmd.fx)
                req.wrench.force.y = float(cmd.fy)
                req.wrench.force.z = float(cmd.fz)
                req.wrench.torque.x = float(cmd.tx)
                req.wrench.torque.y = float(cmd.ty)
                req.wrench.torque.z = float(cmd.tz)
                req.duration = Duration(seconds=(1.25 / self.update_hz)).to_msg()
                self.cli_apply.call_async(req)
                self.wrench_active = True
            elif self.wrench_active:
                if self.cli_clear.service_is_ready():
                    req = LinkRequest.Request()
                    req.link_name = self.target_link
                    self.cli_clear.call_async(req)
                self.wrench_active = False

        def _on_timer(self):
            if self.pose_xyz is None:
                return
            now_s = self.get_clock().now().nanoseconds * 1e-9
            dt = 0.0 if self.last_tick_sec is None else max(0.0, min(1.0, now_s - self.last_tick_sec))
            self.last_tick_sec = now_s

            x, y, z = self.pose_xyz
            vx, vy, vz = self.vel_xyz
            if not self.hazard_map.has_hazards:
                res = HazardQueryResult(zone='dry')
                cmd = WrenchCommand(is_nonzero=False)
            else:
                res = self.hazard_map.query(x, y, z, surface_margin_m=self.params.water_surface_margin_m)
                cmd = compute_hazard_wrench(res, vx, vy, vz, self.wz, sim_time_s=now_s, params=self.params)

            if res.zone == 'water_drowning':
                self.time_in_water_s += dt
                if self.last_zone != 'water_drowning':
                    self.drowned = True
                    self.drowning_events += 1
                    self.get_logger().error(
                        f'[terrain_physics] DROWNING EVENT #{self.drowning_events}: '
                        f'rover entered water at ({x:.2f}, {y:.2f}, z={z:.2f}, depth={res.water_depth_m:.2f} m)'
                    )
            elif res.zone == 'mud':
                self.time_in_mud_s += dt
                if self.last_zone != 'mud':
                    self.get_logger().warn(
                        f'[terrain_physics] MUD ENTRY: rover entered mud_patch_{res.mud_patch_index + 1} '
                        f'at ({x:.2f}, {y:.2f}) — applying viscous drag & wheel slip'
                    )
            elif res.zone == 'tall_grass':
                self.time_in_grass_s += dt

            self._send_wrench(cmd)
            self.last_zone = res.zone

            payload = {
                'zone': res.zone,
                'profile': self.hazard_map.profile,
                'x': round(x, 3),
                'y': round(y, 3),
                'z': round(z, 3),
                'speed_mps': round(math.hypot(vx, vy), 3),
                'water_depth_m': round(res.water_depth_m, 3),
                'mud_patch_index': int(res.mud_patch_index),
                'drag_force_n': [round(cmd.fx, 2), round(cmd.fy, 2), round(cmd.fz, 2)],
                'slip_torque_nm': round(cmd.tz, 3),
                'drowned': bool(self.drowned),
                'drowning_events': int(self.drowning_events),
                'time_in_water_s': round(self.time_in_water_s, 2),
                'time_in_mud_s': round(self.time_in_mud_s, 2),
                'time_in_grass_s': round(self.time_in_grass_s, 2),
            }
            out_msg = String()
            out_msg.data = json.dumps(payload, separators=(',', ':'))
            self.pub_hazard.publish(out_msg)
            # Keep independent simulation telemetry in the trial log. The
            # controller never reads world-frame truth or the hazard topic.
            self.max_z = max(self.max_z, z)
            if self.last_summary_s is None or now_s - self.last_summary_s >= 10.0:
                self.last_summary_s = now_s
                self.get_logger().info(
                    f'[terrain_summary] z={z:.3f} max_z={self.max_z:.3f} '
                    f'grass_s={self.time_in_grass_s:.2f} mud_s={self.time_in_mud_s:.2f} '
                    f'water_s={self.time_in_water_s:.2f} drowned={self.drowned}'
                )

    rclpy.init()
    node = TerrainPhysicsNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    _run_ros_node()
