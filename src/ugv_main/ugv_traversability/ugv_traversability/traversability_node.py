"""ROS 2 node: point clouds -> rolling elevation map -> traversability cost.

Subscribes
  <cloud_topics>   sensor_msgs/PointCloud2  (default /scan_cloud = 16-ch 3D lidar)
  <imu_topic>      sensor_msgs/Imu          (roll/pitch compensation of 2D odometry)
Publishes
  ~/grid              nav_msgs/OccupancyGrid  cost 0..100 (100 = lethal), -1 unknown, frame = fixed_frame
  ~/elevation_cloud   sensor_msgs/PointCloud2 x,y,z(elevation),intensity(cost) for RViz, frame = fixed_frame
  ~/obstacles         sensor_msgs/PointCloud2 lethal cells, frame = robot_frame   -> Nav2 obstacle_layer (marking)
  ~/ground            sensor_msgs/PointCloud2 traversable cells, frame = robot_frame -> Nav2 obstacle_layer (clearing)
  ~/drive_speed_limit std_msgs/Float32        highest speed for the trail edges and bumps ahead (rocking.py) -> speed_governor
"""

import array
from collections import deque
import time

import numpy as np
import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import OccupancyGrid
from rclpy.duration import Duration
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import QoSDurabilityPolicy, QoSProfile, QoSReliabilityPolicy, qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image, Imu, PointCloud2, PointField
from std_msgs.msg import Float32
from std_srvs.srv import Empty
from tf2_ros import Buffer, TransformException, TransformListener

from .cloud_utils import apply, cloud_to_xyz, quat_to_rot, rot_to_rpy, rpy_to_rot, transform_to_matrix, \
    xyz_to_cloud_fields
from .elevation_map import MotionClock, RollingCostGrid, RollingElevationMap, anchor_height_step, height_shift, \
    robot_tilt_deg, transform_xy_grid
from .features import TraversabilityParams, clamp_footprint_cost, compute_traversability
from .rocking import RockingParams, rocking_speed_limit
from .semantic_fusion import (
    RollingSemanticGrid,
    SemanticFusionParams,
    fuse_semantic_traversability,
    scale_intrinsics,
    semantic_speed_limit,
    unpack_semantic_mask_8uc2,
)


class TraversabilityNode(Node):

    def __init__(self):
        super().__init__('terrain_traversability')
        d = self.declare_parameter
        self.fixed_frame = d('fixed_frame', 'odom').value
        self.global_frame = d('global_frame', 'map').value
        self.robot_frame = d('robot_frame', 'base_footprint').value
        topics = list(d('cloud_topics', ['/scan_cloud']).value)
        strides = list(d('cloud_strides', [1]).value)
        # Per-topic reliability.  Large organised clouds (depth camera: 640x480x32 B = 9.8 MB) are
        # split into many UDP fragments; with best-effort QoS losing one fragment drops the whole
        # message, so in practice none arrive.  Use 'reliable' for those (publisher must offer it).
        qos_names = list(d('cloud_qos', ['best_effort']).value)
        self.imu_topic = d('imu_topic', '/imu').value
        self.use_imu_attitude = bool(d('use_imu_attitude', True).value)
        self.min_range = float(d('min_range', 0.25).value)
        self.max_range = float(d('max_range', 6.0).value)
        # Optional per-topic max range (<= 0 -> use max_range).  A low-mounted depth camera sees
        # the ground at a grazing angle: beyond ~2 m its sample rows are decimetres apart and its
        # height error grows with range, so it is best used only for the lidar's near-field gap.
        max_ranges = [float(v) for v in d('cloud_max_ranges', [0.0]).value]
        self.max_height_above_robot = float(d('max_height_above_robot', 0.45).value)
        self.max_depth_below_robot = float(d('max_depth_below_robot', 12.0).value)
        self.self_filter = list(d('self_filter_box', [-0.16, 0.16, -0.13, 0.13, 0.35]).value)
        self.footprint_radius = float(d('footprint_radius', 0.12).value)
        # clamp computed cost inside the robot's own chassis disc to non-lethal so adjacent
        # obstacles cannot bleed cost=100 onto the robot's standing cell via the +/-0.15 m window
        self.footprint_clear_radius = float(d('footprint_clear_radius', 0.24).value)
        self.footprint_max_cost = int(d('footprint_max_cost', 50).value)
        # fill the footprint on the robot's (tilted) base plane rather than a flat disc
        self.footprint_follow_slope = bool(d('footprint_follow_slope', True).value)
        # place clouds only with the pose at their own timestamp (park + retry up to pose_wait_s)
        self.exact_pose = bool(d('exact_pose', True).value)
        self.pose_wait_s = float(d('pose_wait_s', 0.6).value)
        self.max_pending_clouds = max(1, int(d('max_pending_clouds', 32).value))
        self.imu_filter_alpha = float(d('imu_filter_alpha', 0.25).value)
        self.range_weight_scale = float(d('range_weight_scale', 1.5).value)
        self.stabilize_attitude = bool(d('stabilize_attitude', True).value)
        self.pending = []
        self.publish_rate = float(d('publish_rate', 5.0).value)
        self.obstacle_cost = int(d('obstacle_cost_threshold', 100).value)
        self.ground_stride = max(1, int(d('ground_cloud_stride', 2).value))
        self.tf_timeout = float(d('tf_timeout', 0.0).value)

        p = TraversabilityParams()
        p.resolution = float(d('resolution', p.resolution).value)
        p.plane_radius = float(d('plane_radius', p.plane_radius).value)
        p.step_radius = float(d('step_radius', p.step_radius).value)
        p.step_outlier_trim = int(d('step_outlier_trim', 1).value)
        p.min_valid_ratio = float(d('min_valid_ratio', p.min_valid_ratio).value)
        p.min_step_cells = int(d('min_step_cells', p.min_step_cells).value)
        p.min_support_spread_m = float(d('min_support_spread_m', p.min_support_spread_m).value)
        p.slope_safe_deg = float(d('slope_safe_deg', p.slope_safe_deg).value)
        p.slope_critical_deg = float(d('slope_critical_deg', p.slope_critical_deg).value)
        p.slope_max_cost = int(d('slope_max_cost', p.slope_max_cost).value)
        p.step_critical = float(d('step_critical', p.step_critical).value)
        p.far_plane_radius = float(d('far_plane_radius', p.far_plane_radius).value)
        p.far_min_cells = int(d('far_min_cells', p.far_min_cells).value)
        p.far_min_spread_m = float(d('far_min_spread_m', p.far_min_spread_m).value)
        p.far_max_residual_m = float(d('far_max_residual_m', p.far_max_residual_m).value)
        p.ring_bridge_max_gap_m = float(d('ring_bridge_max_gap_m', p.ring_bridge_max_gap_m).value)
        p.dropoff_min_depth = float(d('dropoff_min_depth', p.dropoff_min_depth).value)
        p.dropoff_max_range = float(d('dropoff_max_range', p.dropoff_max_range).value)
        p.convex_horizon_range = float(d('convex_horizon_range', p.convex_horizon_range).value)
        p.convex_min_slope_deg = float(d('convex_min_slope_deg', p.convex_min_slope_deg).value)
        self.params = p
        self.map = RollingElevationMap(length=float(d('map_length', 8.0).value), resolution=p.resolution,
                                       alpha=float(d('fusion_alpha', 0.4).value),
                                       max_age=float(d('max_age', 20.0).value),
                                       recenter_dist=float(d('recenter_distance', 0.5).value))
        self.motion_clock = MotionClock()
        self.global_map = RollingCostGrid(
            length=float(d('global_map_length', 110.0).value),
            resolution=float(d('global_resolution', 0.20).value),
            recenter_dist=float(d('global_recenter_distance', 5.0).value),
            alpha=float(d('global_fusion_alpha', 0.5).value),
            max_cost=int(d('global_max_cost', 90).value),
            lethal_confirm_hits=int(d('global_lethal_confirm_hits', 4).value),
            driven_max_cost=int(d('global_driven_max_cost', 78).value))
        self.driven_mark_radius = float(d('driven_mark_radius', 0.22).value)
        self.global_publish_rate = float(d('global_publish_rate', 2.0).value)
        self._last_global_pub = 0.0
        self._global_active_frame = None
        self._T_gm_ref = None
        self.z_fast_anchor_thresh = float(d('z_fast_anchor_thresh', 0.04).value)

        # Speed for uneven ground on the way (trail edges, humps); speed_governor applies it to the controller's command.
        rp = RockingParams()
        rp.max_rate_dps = float(d('rocking_max_rate_dps', rp.max_rate_dps).value)      # <= 0 switches it off
        rp.min_speed = float(d('rocking_min_speed', rp.min_speed).value)
        rp.max_speed = float(d('rocking_max_speed', rp.max_speed).value)
        rp.lookahead = float(d('rocking_lookahead', rp.lookahead).value)
        self.rocking = rp
        self.speed_limit = rp.min_speed
        self.command = None       # (receipt time, vx, wz) the path controller wants

        # Optional semantic-geometric traversability fusion (disabled by default for analytical baseline)
        self.semantic_enabled = bool(d('semantic_enabled', False).value)
        self.semantic_mask_topic = str(d('semantic_mask_topic', '/semantic_traversability/mask').value)
        self.camera_info_topic = str(d('camera_info_topic', '/camera/camera_info').value)
        sp = SemanticFusionParams()
        sp.camera_frame_is_optical = bool(d('semantic_camera_frame_is_optical', sp.camera_frame_is_optical).value)
        sp.max_age = float(d('semantic_max_age', sp.max_age).value)
        sp.min_range = float(d('semantic_min_range', sp.min_range).value)
        sp.max_range = float(d('semantic_max_range', sp.max_range).value)
        sp.z_buffer_tol = float(d('semantic_z_buffer_tol', sp.z_buffer_tol).value)
        sp.water_min_conf = float(d('semantic_water_min_conf', sp.water_min_conf).value)
        sp.compliant_min_conf = float(d('semantic_compliant_min_conf', sp.compliant_min_conf).value)
        sp.max_compliant_height_m = float(d('semantic_max_compliant_height_m', sp.max_compliant_height_m).value)
        sp.compliant_veg_cost = int(d('semantic_compliant_veg_cost', sp.compliant_veg_cost).value)
        sp.compliant_veg_max_speed = float(d('semantic_compliant_veg_max_speed', sp.compliant_veg_max_speed).value)
        sp.high_resistance_min_conf = float(d('semantic_high_resistance_min_conf', sp.high_resistance_min_conf).value)
        sp.high_resistance_cost = int(d('semantic_high_resistance_cost', sp.high_resistance_cost).value)
        sp.smooth_trail_min_conf = float(d('semantic_smooth_trail_min_conf', sp.smooth_trail_min_conf).value)
        sp.traversable_ground_min_conf = float(
            d('semantic_traversable_ground_min_conf', sp.traversable_ground_min_conf).value)
        sp.rigid_obstacle_min_conf = float(d('semantic_rigid_obstacle_min_conf', sp.rigid_obstacle_min_conf).value)
        self.sem_params = sp
        self.sem_map = (
            RollingSemanticGrid(
                length=self.map.length,
                resolution=p.resolution,
                max_age=sp.max_age,
                recenter_dist=self.map.recenter_dist,
            )
            if self.semantic_enabled else None
        )
        self.camera_intrinsics = None
        self.camera_info_size = None
        self.camera_info_frame = ''
        self.pending_masks = []

        self.tf_buffer = Buffer(cache_time=Duration(seconds=10.0))
        # TF is received on its own node and thread. On this node's single thread it waits behind every map computation,
        # and once that takes most of the publish period the poses arrive too late: clouds were parked and dropped (143
        # of 160 in one 10 s window) and the rover drove on obstacles several seconds old.
        self.tf_listener = TransformListener(self.tf_buffer, None, spin_thread=True)
        self.static_cache = {}
        self.imu_rp = None
        self.imu_buf = deque(maxlen=250)  # (stamp_s, roll, pitch) for time-aligned attitude lookup
        self.z_est = 0.0
        self.last_xy = None
        self.last_z_stamp = -1.0
        self.odom_is_3d = False
        self.z_fix = 0.0          # 3D odometry: map height datum minus odometry height (its drift since the start)
        self.tf_z0 = None
        self.last_pose = None  # (stamp_msg, T_fixed_robot_compensated, T_fixed_robot_tf)
        self._t_start_wall = time.monotonic()
        self.stats = {
            'clouds': 0, 'points': 0, 'proc_ms': 0.0, 'pub_ms': 0.0, 'pubs': 0, 'tf_drop': 0,
            'sem_masks': 0, 'sem_ms': 0.0, 'sem_drop': 0,
        }
        self.create_timer(0.02, self.retry_pending)
        self.frames_seen = {}

        if len(strides) < len(topics):
            strides += [strides[-1] if strides else 1] * (len(topics) - len(strides))
        if len(qos_names) < len(topics):
            qos_names += [qos_names[-1] if qos_names else 'best_effort'] * (len(topics) - len(qos_names))
        if len(max_ranges) < len(topics):
            max_ranges += [0.0] * (len(topics) - len(max_ranges))
        max_ranges = [mr if mr > 0.0 else self.max_range for mr in max_ranges]
        for t, s, qn, mr in zip(topics, strides, qos_names, max_ranges):
            if qn == 'reliable':
                qos = QoSProfile(depth=1, reliability=QoSReliabilityPolicy.RELIABLE,
                                 durability=QoSDurabilityPolicy.VOLATILE)
            elif qn == 'best_effort':
                qos = qos_profile_sensor_data
            else:
                raise ValueError(f"cloud_qos entries must be 'reliable' or 'best_effort', got {qn!r}")
            self.create_subscription(PointCloud2, t,
                                     lambda m, s=int(s), mr=float(mr): self.on_cloud(m, s, mr), qos)
            self.get_logger().info(f'listening to {t} (stride {s}, {qn}, max range {mr:.1f} m)')
        self.create_subscription(Imu, self.imu_topic, self.on_imu, qos_profile_sensor_data)

        latched = QoSProfile(depth=1, reliability=QoSReliabilityPolicy.RELIABLE,
                             durability=QoSDurabilityPolicy.TRANSIENT_LOCAL)
        self.pub_grid = self.create_publisher(OccupancyGrid, '~/grid', latched)
        self.pub_obst_grid = self.create_publisher(OccupancyGrid, '~/obstacle_grid', latched)
        self.pub_global_grid = self.create_publisher(OccupancyGrid, '~/global_grid', latched)
        self.pub_elev = self.create_publisher(PointCloud2, '~/elevation_cloud', 2)
        self.pub_obst = self.create_publisher(PointCloud2, '~/obstacles', 2)
        self.pub_ground = self.create_publisher(PointCloud2, '~/ground', 2)
        self.pub_sem_cloud = None
        if self.semantic_enabled:
            self.pub_sem_cloud = self.create_publisher(PointCloud2, '~/semantic_cloud', 2)
            self.create_subscription(CameraInfo, self.camera_info_topic, self.on_camera_info, qos_profile_sensor_data)
            self.create_subscription(Image, self.semantic_mask_topic, self.on_semantic_mask, qos_profile_sensor_data)
            self.get_logger().info(
                f'semantic fusion enabled: mask={self.semantic_mask_topic}, '
                f'camera_info={self.camera_info_topic}, optical={sp.camera_frame_is_optical}'
            )
        if rp.max_rate_dps > 0.0:
            self.pub_speed = self.create_publisher(Float32, '~/drive_speed_limit', 1)
            self.create_subscription(Twist, d('path_command_topic', 'cmd_vel_path').value, self.on_command, 1)
        self.srv_clear_local = self.create_service(Empty, '~/clear_local', self._on_clear_local)
        self.srv_clear_global = self.create_service(Empty, '~/clear_global', self._on_clear_global)
        self.create_timer(1.0 / self.publish_rate, self.on_timer)
        self.create_timer(10.0, self.report)

    # ------------------------------------------------------------------ inputs
    def on_imu(self, msg):
        q = msg.orientation
        if q.x == q.y == q.z == q.w == 0.0:
            return
        r, p, _ = rot_to_rpy(quat_to_rot(q.x, q.y, q.z, q.w))
        a = self.imu_filter_alpha
        if self.imu_rp is None or a >= 1.0:
            self.imu_rp = (r, p)
        else:
            self.imu_rp = ((1.0 - a) * self.imu_rp[0] + a * r, (1.0 - a) * self.imu_rp[1] + a * p)
        t_s = Time.from_msg(msg.header.stamp).nanoseconds * 1e-9
        if t_s > 0.0:
            self.imu_buf.append((t_s, self.imu_rp[0], self.imu_rp[1]))

    def _imu_rp_at(self, stamp):
        """Interpolate roll/pitch at cloud timestamp `stamp`, falling back to latest filtered IMU."""
        if not self.imu_buf:
            return self.imu_rp
        t_s = stamp.nanoseconds * 1e-9
        if t_s <= 0.0:
            return self.imu_rp
        buf = self.imu_buf
        if t_s <= buf[0][0]:
            return (buf[0][1], buf[0][2])
        if t_s >= buf[-1][0]:
            return (buf[-1][1], buf[-1][2])
        # Reverse scan (target stamp is usually very recent)
        for i in range(len(buf) - 1, 0, -1):
            t0, r0, p0 = buf[i - 1]
            t1, r1, p1 = buf[i]
            if t0 <= t_s <= t1:
                dt = max(t1 - t0, 1e-6)
                u = (t_s - t0) / dt
                return (r0 + u * (r1 - r0), p0 + u * (p1 - p0))
        return self.imu_rp

    def on_camera_info(self, msg):
        k = msg.k
        if len(k) >= 9 and k[0] > 0.0 and k[4] > 0.0:
            self.camera_intrinsics = (float(k[0]), float(k[4]), float(k[2]), float(k[5]))
            self.camera_info_size = (int(msg.width), int(msg.height))
            if msg.header.frame_id:
                self.camera_info_frame = str(msg.header.frame_id)

    def on_semantic_mask(self, msg, retry=False):
        if self.sem_map is None or self.camera_intrinsics is None or self.map.origin is None:
            return
        if self.exact_pose and not retry:
            if self.robot_pose(Time.from_msg(msg.header.stamp), exact=True) is None:
                self.pending_masks.append((time.monotonic(), msg))
                if len(self.pending_masks) > 8:
                    self.pending_masks.pop(0)
                    self.stats['sem_drop'] += 1
                return
        t0 = time.perf_counter()
        frame = msg.header.frame_id or self.camera_info_frame or '3d_camera_link'
        if frame not in self.static_cache:
            tf_rs = self.lookup(self.robot_frame, frame, Time())
            if tf_rs is None:
                return
            self.static_cache[frame] = transform_to_matrix(tf_rs.transform)
        T_rs = self.static_cache[frame]
        msg_time = Time.from_msg(msg.header.stamp)
        pose = self.robot_pose(msg_time, exact=self.exact_pose, update_z=False)
        if pose is None:
            return
        T_fr, _, _ = pose
        try:
            class_mask, conf_mask = unpack_semantic_mask_8uc2(msg.data, msg.height, msg.width, msg.step)
        except Exception as exc:
            self.get_logger().warn(f'invalid semantic mask: {exc}', throttle_duration_sec=5.0)
            return

        T_cam_fixed = np.linalg.inv(T_fr @ T_rs)
        intr = scale_intrinsics(self.camera_intrinsics, self.camera_info_size, (int(msg.width), int(msg.height)))
        self.sem_map.sync_to_origin(self.map.origin)
        normal = T_fr[:3, 2] if self.footprint_follow_slope else None
        zr = float(T_fr[2, 3])
        z_map = self.map.ground_height_at(T_fr[0, 3], T_fr[1, 3], normal=normal)
        z_gnd = z_map if (z_map is not None and abs(z_map - zr) < 0.25) else zr
        self.sem_map.update_from_mask(
            self.map.h,
            T_cam_fixed,
            intr,
            class_mask,
            conf_mask,
            self.motion_clock.time,
            params=self.sem_params,
            z_ground=z_gnd,
            ground_normal=normal,
            robot_xy=(float(T_fr[0, 3]), float(T_fr[1, 3])),
        )
        self.stats['sem_masks'] += 1
        self.stats['sem_ms'] += (time.perf_counter() - t0) * 1e3

    def on_command(self, msg):
        self.command = (time.monotonic(), msg.linear.x, msg.angular.z)

    def update_speed_limit(self, T_fr, layers=None):
        """Publish how fast the rover may drive what the controller commands now. Lowered at once, raised gradually. While
        nothing is commanded it stays at the minimum: the next path may start right at an edge, and the controller reaches
        full speed before the first look at the ground there."""
        rp = self.rocking
        limit = rp.min_speed
        if self.command is not None and time.monotonic() - self.command[0] < 0.5:
            tf = self._lookup_quiet(self.fixed_frame, self.robot_frame, Time())
            T = transform_to_matrix(tf.transform) if tf is not None else T_fr
            pose_xyyaw = (T[0, 3], T[1, 3], rot_to_rpy(T[:3, :3])[2])
            limit = rocking_speed_limit(self.map.h, self.map.origin, self.map.res,
                                        pose_xyyaw, *self.command[1:], rp)
            if self.semantic_enabled and layers is not None and 'compliant_veg_mask' in layers:
                sem_lim = semantic_speed_limit(
                    layers['compliant_veg_mask'],
                    layers['sem_class'],
                    layers['sem_conf'],
                    self.map.origin,
                    self.map.res,
                    pose_xyyaw,
                    *self.command[1:],
                    lookahead=rp.lookahead,
                    max_speed=rp.max_speed,
                    compliant_veg_max_speed=self.sem_params.compliant_veg_max_speed,
                    high_resistance_min_conf=self.sem_params.high_resistance_min_conf,
                    track=rp.track,
                )
                limit = min(limit, sem_lim)
        self.speed_limit = min(limit, self.speed_limit + 0.5 / self.publish_rate)
        self.pub_speed.publish(Float32(data=float(self.speed_limit)))

    def lookup(self, target, source, stamp, exact=False):
        # Never block the executor: try the exact stamp (optionally waiting tf_timeout, default 0),
        # else (exact=False) fall back to the latest transform.
        try:
            if self.tf_timeout > 0.0:
                return self.tf_buffer.lookup_transform(target, source, stamp,
                                                       timeout=Duration(seconds=self.tf_timeout))
            return self.tf_buffer.lookup_transform(target, source, stamp)
        except TransformException:
            if exact:
                return None
            try:
                return self.tf_buffer.lookup_transform(target, source, Time())
            except TransformException as e:
                self.get_logger().warn(f'TF {target}<-{source}: {e}', throttle_duration_sec=5.0)
                return None

    def _lookup_quiet(self, target, source, stamp):
        """Non-blocking transform lookup without warning spam (allows fallback when `map` is absent)."""
        try:
            return self.tf_buffer.lookup_transform(target, source, stamp)
        except TransformException:
            try:
                return self.tf_buffer.lookup_transform(target, source, Time())
            except TransformException:
                return None

    def _sync_odom_slip(self, stamp):
        """Compensate `self.map` in `fixed_frame` (`odom`) when `global_frame <- fixed_frame` (`map <- odom`)
        shifts during wheelspin so pre-slip obstacles/hillsides stay locked to true world coordinates."""
        if not self.global_frame or self.global_frame == self.fixed_frame:
            return self.fixed_frame, None
        tf_gm = self._lookup_quiet(self.global_frame, self.fixed_frame, stamp)
        if tf_gm is None:
            return self.fixed_frame, None
        T_gm = transform_to_matrix(tf_gm.transform)
        if self.map.origin is None or self._T_gm_ref is None:
            self._T_gm_ref = T_gm.copy()
            return self.global_frame, T_gm
        T_delta = np.linalg.inv(T_gm) @ self._T_gm_ref
        mode, dx, dy = self.map.apply_frame_delta(T_delta)
        if mode in ('warped', 'translated') and self.sem_map is not None and self.sem_map.origin is not None:
            self.sem_map.apply_frame_delta(T_delta)
        if mode == 'warped':
            self._T_gm_ref = T_gm.copy()
        elif mode == 'translated':
            S_inv = np.eye(4)
            S_inv[0, 3] = -dx
            S_inv[1, 3] = -dy
            self._T_gm_ref = self._T_gm_ref @ S_inv
        return self.global_frame, T_gm

    def _publish_global_grid_msg(self, g_frame, stamp):
        if self.global_map.origin is None:
            return
        buf = array.array('b')
        buf.frombytes(np.ascontiguousarray(self.global_map.data, dtype=np.int8).tobytes())
        gg = OccupancyGrid()
        gg.header.frame_id = g_frame
        gg.header.stamp = stamp
        gg.info.resolution = self.global_map.res
        gg.info.width = gg.info.height = self.global_map.n
        gg.info.origin.position.x = float(self.global_map.origin[0])
        gg.info.origin.position.y = float(self.global_map.origin[1])
        gg.info.origin.orientation.w = 1.0
        gg.data = buf
        self.pub_global_grid.publish(gg)

    def _on_clear_local(self, _req, resp):
        self.map.reset()
        self.pending.clear()
        if self.sem_map is not None:
            self.sem_map.reset()
            self.pending_masks.clear()
        self._T_gm_ref = None
        return resp

    def _on_clear_global(self, _req, resp):
        self.map.reset()
        self.pending.clear()
        if self.sem_map is not None:
            self.sem_map.reset()
            self.pending_masks.clear()
        self._T_gm_ref = None
        self.global_map.clear_lethals(keep_below=65)
        g_frame = self._global_active_frame or self.global_frame or self.fixed_frame
        stamp = self.last_pose[0] if self.last_pose is not None else self.get_clock().now().to_msg()
        self._publish_global_grid_msg(g_frame, stamp)
        return resp

    def robot_pose(self, stamp, exact=False, update_z=False):
        """(T_compensated, T_tf, tf_msg).  With use_imu_attitude the 2D odometry pose is
        upgraded to 3D using IMU roll/pitch and integrated height."""
        tfm = self.lookup(self.fixed_frame, self.robot_frame, stamp, exact=exact)
        if tfm is None:
            return None
        T_tf = transform_to_matrix(tfm.transform)
        if self.use_imu_attitude and not self.odom_is_3d:
            # Auto-detect a TF that is already 3D (Gazebo diff_drive with odometry_source=world,
            # robot_localization 3D, RTAB-Map ...): then compensating again would double-count.
            r_tf, p_tf, _ = rot_to_rpy(T_tf[:3, :3])
            if self.tf_z0 is None:
                self.tf_z0 = T_tf[2, 3]
            if max(abs(r_tf), abs(p_tf)) > np.radians(0.5) or abs(T_tf[2, 3] - self.tf_z0) > 0.01:
                self.odom_is_3d = True
                self.get_logger().info(f'TF {self.fixed_frame}->{self.robot_frame} is already 3D '
                                       '(roll/pitch/z present): IMU attitude compensation disabled')
        rp = self._imu_rp_at(stamp)
        if not self.use_imu_attitude or self.odom_is_3d or rp is None:
            T = T_tf.copy()
            T[2, 3] += self.z_fix
            return T, T_tf, tfm
        x, y = T_tf[0, 3], T_tf[1, 3]
        _, _, yaw = rot_to_rpy(T_tf[:3, :3])
        roll, pitch = rp
        R = rpy_to_rot(roll, pitch, yaw)
        t_s = stamp.nanoseconds * 1e-9
        if update_z and t_s >= self.last_z_stamp:
            if self.last_xy is not None:
                dxy = np.array([x, y]) - self.last_xy
                n = R[:, 2]
                # Full 2D ground-plane dz (handles both pitch climbs and lateral motion on roll side-slopes)
                if n[2] > 0.5 and float(np.hypot(dxy[0], dxy[1])) < 1.0:
                    self.z_est += -(float(n[0]) * float(dxy[0]) + float(n[1]) * float(dxy[1])) / float(n[2])
            self.last_xy = np.array([x, y])
            self.last_z_stamp = t_s
        T = np.eye(4)
        T[:3, :3] = R
        T[:3, 3] = (x, y, T_tf[2, 3] + self.z_est)
        return T, T_tf, tfm

    def retry_pending(self):
        if self.pending:
            keep = []
            for t_recv, msg, stride, max_range in self.pending:
                if self.robot_pose(Time.from_msg(msg.header.stamp), exact=True) is not None:
                    self.on_cloud(msg, stride, max_range, retry=True)
                elif time.monotonic() - t_recv > self.pose_wait_s:
                    self.stats['tf_drop'] += 1
                else:
                    keep.append((t_recv, msg, stride, max_range))
            self.pending = keep
        if self.pending_masks:
            keep_m = []
            for t_recv, msg in self.pending_masks:
                if self.robot_pose(Time.from_msg(msg.header.stamp), exact=True) is not None:
                    self.on_semantic_mask(msg, retry=True)
                elif time.monotonic() - t_recv > self.pose_wait_s:
                    self.stats['sem_drop'] += 1
                else:
                    keep_m.append((t_recv, msg))
            self.pending_masks = keep_m

    def on_cloud(self, msg, stride, max_range=None, retry=False):
        """A cloud is only ever placed with the robot pose AT ITS TIMESTAMP. When that pose is not in
        the TF buffer yet (the cloud arrived before the odometry of the same instant) the cloud is
        parked and retried; it is never placed with the latest pose instead: while the robot turns
        (Nav2 rotate-in-place / spin recovery) that mismatch smears the ground into fake steps and
        filled the whole map window with lethal cells."""
        if self.exact_pose and not retry:
            if self.robot_pose(Time.from_msg(msg.header.stamp), exact=True) is None:
                self.pending.append((time.monotonic(), msg, stride, max_range))
                if len(self.pending) > self.max_pending_clouds:
                    self.pending.pop(0)
                    self.stats['tf_drop'] = self.stats.get('tf_drop', 0) + 1
                return
        t0 = time.perf_counter()
        frame = msg.header.frame_id
        key = frame
        if key not in self.static_cache:
            tf_rs = self.lookup(self.robot_frame, frame, Time())
            if tf_rs is None:
                return
            self.static_cache[key] = transform_to_matrix(tf_rs.transform)
        T_rs = self.static_cache[key]
        msg_time = Time.from_msg(msg.header.stamp)
        pose = self.robot_pose(msg_time, exact=self.exact_pose, update_z=True)
        if pose is None:
            return
        T_fr, T_tf, tfm = pose
        pts = cloud_to_xyz(msg, stride)
        if len(pts) == 0:
            return
        r = np.linalg.norm(pts, axis=1)
        pts = pts[(r > self.min_range) & (r < (max_range or self.max_range))]
        pts_r = apply(T_rs, pts)
        x0, x1, y0, y1, z1 = self.self_filter
        inbox = (pts_r[:, 0] > x0) & (pts_r[:, 0] < x1) & (pts_r[:, 1] > y0) & (pts_r[:, 1] < y1) & \
                (pts_r[:, 2] < z1)
        pts_r = pts_r[~inbox]
        _, _, yaw_fr = rot_to_rpy(T_fr[:3, :3])
        m_stamp = self.motion_clock.update(T_fr[0, 3], T_fr[1, 3], yaw_fr, msg_time.nanoseconds * 1e-9)

        self._sync_odom_slip(msg_time)
        self.map.move_to(T_fr[0, 3], T_fr[1, 3])
        if self.sem_map is not None:
            self.sem_map.sync_to_origin(self.map.origin)
        # Anchor height BEFORE inserting incoming points so rapid 3D EKF odom.z wheelspin climb on a
        # slope never stamps incoming scans centimetres above existing map ground as fake lethal steps.
        # What is published is shifted back to T_tf[2, 3] (see height_shift) so RViz & Nav2 fit the TF.
        normal = T_fr[:3, 2] if self.footprint_follow_slope else None
        zr = float(T_fr[2, 3])
        z_map = self.map.ground_height_at(T_fr[0, 3], T_fr[1, 3], normal=normal)
        dz = anchor_height_step(z_map, zr, fast_thresh=self.z_fast_anchor_thresh)
        if dz != 0.0:
            if self.use_imu_attitude and not self.odom_is_3d:
                self.z_est += dz
            else:
                self.z_fix += dz
            T_fr = T_fr.copy()
            T_fr[2, 3] += dz
            zr += dz

        pts_f = apply(T_fr, pts_r)
        pts_f = pts_f[(pts_f[:, 2] < zr + self.max_height_above_robot) &
                      (pts_f[:, 2] > zr - self.max_depth_below_robot)]
        # cells age on the motion clock: a robot standing still to listen keeps its whole local map
        self.map.insert(pts_f, m_stamp, sensor_xy=(T_fr[0, 3], T_fr[1, 3]),
                        range_weight_scale=self.range_weight_scale,
                        stabilize_attitude=self.stabilize_attitude)
        zr_foot = z_map if (z_map is not None and abs(z_map - zr) < 0.20) else zr
        self.map.set_footprint(T_fr[0, 3], T_fr[1, 3], zr_foot, self.footprint_radius, m_stamp,
                               normal=normal)
        self.last_pose = (tfm.header.stamp, T_fr, T_tf)
        self.stats['clouds'] += 1
        self.frames_seen[frame] = self.frames_seen.get(frame, 0) + 1
        self.stats['points'] += len(pts_f)
        self.stats['proc_ms'] += (time.perf_counter() - t0) * 1e3

    # ------------------------------------------------------------------ outputs
    def on_timer(self):
        if self.map.origin is None or self.last_pose is None:
            return
        t0 = time.perf_counter()
        self.map.expire(self.motion_clock.time)
        stamp_tf, T_fr, T_tf = self.last_pose
        stamp = stamp_tf
        g_frame, T_gm = self._sync_odom_slip(Time.from_msg(stamp))
        X, Y = self.map.cell_centers()
        layers = compute_traversability(
            self.map.h, self.params, sensor_xy=(T_fr[0, 3], T_fr[1, 3]), X=X, Y=Y)
        sem_class = None
        if self.sem_map is not None:
            self.sem_map.expire(self.motion_clock.time, max_age=self.sem_params.max_age)
            self.sem_map.sync_to_origin(self.map.origin)
            sem_class, sem_conf = self.sem_map.argmax_and_conf()
            layers = fuse_semantic_traversability(
                layers, self.map.h, sem_class, sem_conf, self.params, self.sem_params)
        if self.rocking.max_rate_dps > 0.0:
            self.update_speed_limit(T_fr, layers=layers)
        cost = layers['cost']
        obst_cost = layers['obstacle_cost']
        terr_cost = layers['terrain_cost']
        if self.footprint_clear_radius > 0.0:
            cost = clamp_footprint_cost(cost, X, Y, T_fr[0, 3], T_fr[1, 3],
                                        self.footprint_clear_radius, self.footprint_max_cost)
            obst_cost = clamp_footprint_cost(obst_cost, X, Y, T_fr[0, 3], T_fr[1, 3],
                                             self.footprint_clear_radius, self.footprint_max_cost)
            terr_cost = clamp_footprint_cost(terr_cost, X, Y, T_fr[0, 3], T_fr[1, 3],
                                             self.footprint_clear_radius, self.footprint_max_cost)

        semantic_lethal = layers.get('semantic_lethal', np.zeros(cost.shape, dtype=bool))
        lethal_slope_mask = (
            (cost >= self.obstacle_cost)
            & (
                (np.nan_to_num(layers['slope_deg']) >= self.params.slope_critical_deg)
                | layers['dropoff_lethal']
                | semantic_lethal
            )
        )
        Xg, Yg, rx_g, ry_g = X, Y, float(T_fr[0, 3]), float(T_fr[1, 3])
        if T_gm is not None:
            Xg, Yg, rx_g, ry_g = transform_xy_grid(T_gm, X, Y, T_fr[0, 3], T_fr[1, 3])
        if self._global_active_frame is not None and self._global_active_frame != g_frame:
            self.global_map.reset()
        self._global_active_frame = g_frame
        self.global_map.move_to(rx_g, ry_g)
        # Driven-road provenance: only mark ground under the wheels when safely grounded (not tipping/capsized,
        # and not confirmed water_hazard) on known terrain so noisy far-range slope scans cannot red-box an
        # already-driven road (H7/H8/H10/H11).
        standing_in_water = False
        if self.sem_map is not None and semantic_lethal.any():
            rx_i, ry_i = self.map.world_to_index(float(T_fr[0, 3]), float(T_fr[1, 3]))
            if 0 <= int(rx_i) < self.map.n and 0 <= int(ry_i) < self.map.n:
                standing_in_water = bool(semantic_lethal[int(ry_i), int(rx_i)])
        tilt_deg = robot_tilt_deg(T_fr if self.odom_is_3d else None, self.imu_rp)
        near_known = (((X - float(T_fr[0, 3])) ** 2 + (Y - float(T_fr[1, 3])) ** 2) <= 0.50 ** 2) & (cost >= 0)
        if (not standing_in_water) and tilt_deg is not None and tilt_deg < (self.params.slope_critical_deg - 1.0) and int(near_known.sum()) >= 4:
            self.global_map.mark_driven(rx_g, ry_g, radius=self.driven_mark_radius)
        self.global_map.update_from_local(
            Xg, Yg, terr_cost,
            lethal_mask=lethal_slope_mask,
            hard_lethal_mask=(semantic_lethal if self.sem_map is not None else None),
        )

        def _pack_i8(arr):
            buf = array.array('b')
            buf.frombytes(np.ascontiguousarray(arr, dtype=np.int8).tobytes())
            return buf

        g = OccupancyGrid()
        g.header.frame_id = self.fixed_frame
        g.header.stamp = stamp
        g.info.resolution = self.map.res
        g.info.width = g.info.height = self.map.n
        g.info.origin.position.x = float(self.map.origin[0])
        g.info.origin.position.y = float(self.map.origin[1])
        g.info.origin.orientation.w = 1.0
        g.data = _pack_i8(cost)
        self.pub_grid.publish(g)

        if self.pub_obst_grid.get_subscription_count():
            og = OccupancyGrid()
            og.header = g.header
            og.info = g.info
            og.data = _pack_i8(obst_cost)
            self.pub_obst_grid.publish(og)

        now_mono = time.monotonic()
        if self.pub_global_grid.get_subscription_count() and \
                (now_mono - self._last_global_pub) >= (1.0 / max(self.global_publish_rate, 0.2)):
            self._last_global_pub = now_mono
            gg = OccupancyGrid()
            gg.header.frame_id = g_frame
            gg.header.stamp = stamp
            gg.info.resolution = self.global_map.res
            gg.info.width = gg.info.height = self.global_map.n
            gg.info.origin.position.x = float(self.global_map.origin[0])
            gg.info.origin.position.y = float(self.global_map.origin[1])
            gg.info.origin.orientation.w = 1.0
            gg.data = _pack_i8(self.global_map.data)
            self.pub_global_grid.publish(gg)

        known = cost >= 0
        H = self.map.h - height_shift(T_fr, T_tf, self.use_imu_attitude and not self.odom_is_3d)
        # Finite fallback z (robot ground plane) for NaN-elevation semantic raycast cells (e.g. flat water/mud)
        H_pub = np.where(np.isfinite(H), H, float(T_tf[2, 3]))
        if self.pub_elev.get_subscription_count():
            pts = np.stack([X[known], Y[known], H_pub[known]], axis=1)
            self.pub_elev.publish(self.make_cloud(pts, self.fixed_frame, stamp, cost[known].astype(np.float32)))
        if self.pub_sem_cloud is not None and sem_class is not None and self.pub_sem_cloud.get_subscription_count():
            sem_vis = sem_class >= 1
            if sem_vis.any():
                pts_s = np.stack([X[sem_vis], Y[sem_vis], H_pub[sem_vis]], axis=1)
                self.pub_sem_cloud.publish(
                    self.make_cloud(pts_s, self.fixed_frame, stamp, sem_class[sem_vis].astype(np.float32)))

        # Nav2 clouds in robot frame (sensor origin = robot -> correct raytracing)
        T_inv = np.linalg.inv(T_tf)
        lethal = cost >= self.obstacle_cost
        pts = np.stack([X[lethal], Y[lethal], H_pub[lethal]], axis=1)
        self.pub_obst.publish(self.make_cloud(apply(T_inv, pts), self.robot_frame, stamp))
        free = known & ~lethal
        # Preserve 100% of sparse outer (> 1.8 m) 3D lidar ground-ring cells so 1-cell-thin odd-row/col
        # rings never get dropped by a 2D lattice mask, while subsampling dense near-field camera cells.
        far_free = free & (((X - float(T_fr[0, 3])) ** 2 + (Y - float(T_fr[1, 3])) ** 2) > 1.8 ** 2)
        near_sub = np.zeros_like(free)
        near_sub[::self.ground_stride, ::self.ground_stride] = True
        free = far_free | (free & near_sub)
        pts = np.stack([X[free], Y[free], H_pub[free]], axis=1)
        self.pub_ground.publish(self.make_cloud(apply(T_inv, pts), self.robot_frame, stamp))
        self.stats['pub_ms'] += (time.perf_counter() - t0) * 1e3
        self.stats['pubs'] += 1

    @staticmethod
    def make_cloud(pts, frame, stamp, intensity=None):
        data, step, fields = xyz_to_cloud_fields(pts, intensity)
        m = PointCloud2()
        m.header.frame_id = frame
        m.header.stamp = stamp
        m.height = 1
        m.width = len(pts)
        m.fields = [PointField(name=n, offset=o, datatype=dt, count=c) for n, o, dt, c in fields]
        m.is_bigendian = False
        m.point_step = step
        m.row_step = step * len(pts)
        m.is_dense = True
        m.data = array.array('B', data)   # bytes would be type-checked one by one in Python: 24 ms per map
        return m

    def report(self):
        s = self.stats
        if s['clouds'] == 0:
            if time.monotonic() - self._t_start_wall < 8.0:
                return
            self.get_logger().warn('no point clouds processed yet (check cloud_topics / TF)',
                                   throttle_duration_sec=30.0)
            return
        known = np.isfinite(self.map.h).mean() * 100
        z_drift = self.z_fix if self.odom_is_3d else self.z_est
        sem_note = ''
        if self.semantic_enabled:
            sem_avg = s['sem_ms'] / max(s['sem_masks'], 1)
            sem_note = f", sem_masks {s['sem_masks']} ({sem_avg:.1f} ms, drop {s['sem_drop']})"
        self.get_logger().info(
            f"clouds {s['clouds']} ({s['points'] / s['clouds']:.0f} pts avg, {s['proc_ms'] / s['clouds']:.1f} ms), "
            f"maps {s['pubs']} ({s['pub_ms'] / max(s['pubs'], 1):.1f} ms), known {known:.0f} %, "
            f"z_est {z_drift:+.2f} m, per frame {self.frames_seen}, "
            f"clouds dropped (no pose at their stamp) {s['tf_drop']}{sem_note}")
        self.frames_seen = {}
        for k in s:
            s[k] = 0 if isinstance(s[k], int) else 0.0


def main(args=None):
    from rclpy._rclpy_pybind11 import RCLError
    rclpy.init(args=args)
    node = TraversabilityNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass  # Ctrl-C / launch shutdown: exit cleanly (code 0)
    except RCLError:
        if rclpy.ok():
            raise
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
