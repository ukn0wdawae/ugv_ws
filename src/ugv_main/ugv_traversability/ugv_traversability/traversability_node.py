"""ROS 2 node: point clouds -> rolling elevation map -> traversability cost.

Subscribes
  <cloud_topics>   sensor_msgs/PointCloud2  (default /scan_cloud = 16-ch 3D lidar)
  <imu_topic>      sensor_msgs/Imu          (roll/pitch compensation of 2D odometry)
Publishes
  ~/grid              nav_msgs/OccupancyGrid  cost 0..100 (100 = lethal), -1 unknown, frame = fixed_frame
  ~/elevation_cloud   sensor_msgs/PointCloud2 x,y,z(elevation),intensity(cost) for RViz, frame = fixed_frame
  ~/obstacles         sensor_msgs/PointCloud2 lethal cells, frame = robot_frame   -> Nav2 obstacle_layer (marking)
  ~/ground            sensor_msgs/PointCloud2 traversable cells, frame = robot_frame -> Nav2 obstacle_layer (clearing)
"""

import array
from collections import deque
import time

import numpy as np
import rclpy
from nav_msgs.msg import OccupancyGrid
from rclpy.duration import Duration
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import QoSDurabilityPolicy, QoSProfile, QoSReliabilityPolicy, qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import Imu, PointCloud2, PointField
from tf2_ros import Buffer, TransformException, TransformListener

from .cloud_utils import apply, cloud_to_xyz, quat_to_rot, rot_to_rpy, rpy_to_rot, transform_to_matrix, \
    xyz_to_cloud_fields
from .elevation_map import RollingCostGrid, RollingElevationMap, anchor_height_step, height_shift, \
    transform_xy_grid
from .features import TraversabilityParams, clamp_footprint_cost, compute_traversability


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
        self.footprint_clear_radius = float(d('footprint_clear_radius', 0.16).value)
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
        p.slope_safe_deg = float(d('slope_safe_deg', p.slope_safe_deg).value)
        p.slope_critical_deg = float(d('slope_critical_deg', p.slope_critical_deg).value)
        p.step_safe = float(d('step_safe', p.step_safe).value)
        p.step_critical = float(d('step_critical', p.step_critical).value)
        p.roughness_safe = float(d('roughness_safe', p.roughness_safe).value)
        p.roughness_critical = float(d('roughness_critical', p.roughness_critical).value)
        p.dropoff_min_depth = float(d('dropoff_min_depth', p.dropoff_min_depth).value)
        p.dropoff_max_range = float(d('dropoff_max_range', p.dropoff_max_range).value)
        p.convex_horizon_range = float(d('convex_horizon_range', p.convex_horizon_range).value)
        p.convex_min_slope_deg = float(d('convex_min_slope_deg', p.convex_min_slope_deg).value)
        p.weights = {'slope': float(d('weight_slope', 1.0).value),
                     'step': float(d('weight_step', 1.0).value),
                     'roughness': float(d('weight_roughness', 1.0).value)}
        self.params = p
        self.map = RollingElevationMap(length=float(d('map_length', 8.0).value), resolution=p.resolution,
                                       alpha=float(d('fusion_alpha', 0.4).value),
                                       max_age=float(d('max_age', 20.0).value),
                                       recenter_dist=float(d('recenter_distance', 0.5).value))
        self.global_map = RollingCostGrid(
            length=float(d('global_map_length', 110.0).value),
            resolution=float(d('global_resolution', 0.20).value),
            recenter_dist=float(d('global_recenter_distance', 5.0).value),
            alpha=float(d('global_fusion_alpha', 0.5).value),
            max_cost=int(d('global_max_cost', 90).value),
            lethal_confirm_hits=int(d('global_lethal_confirm_hits', 4).value))
        self.global_publish_rate = float(d('global_publish_rate', 2.0).value)
        self._last_global_pub = 0.0
        self._global_active_frame = None

        self.tf_buffer = Buffer(cache_time=Duration(seconds=10.0))
        self.tf_listener = TransformListener(self.tf_buffer, self)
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
        self.stats = {'clouds': 0, 'points': 0, 'proc_ms': 0.0, 'pub_ms': 0.0, 'pubs': 0, 'tf_drop': 0}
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
        if not self.pending:
            return
        keep = []
        for t_recv, msg, stride, max_range in self.pending:
            if self.robot_pose(Time.from_msg(msg.header.stamp), exact=True) is not None:
                self.on_cloud(msg, stride, max_range, retry=True)
            elif time.monotonic() - t_recv > self.pose_wait_s:
                self.stats['tf_drop'] += 1
            else:
                keep.append((t_recv, msg, stride, max_range))
        self.pending = keep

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
        pose = self.robot_pose(Time.from_msg(msg.header.stamp), exact=self.exact_pose, update_z=True)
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
        pts_f = apply(T_fr, pts_r[~inbox])
        zr = T_fr[2, 3]
        pts_f = pts_f[(pts_f[:, 2] < zr + self.max_height_above_robot) &
                      (pts_f[:, 2] > zr - self.max_depth_below_robot)]
        stamp = Time.from_msg(msg.header.stamp).nanoseconds * 1e-9
        self.map.move_to(T_fr[0, 3], T_fr[1, 3])
        self.map.insert(pts_f, stamp, sensor_xy=(T_fr[0, 3], T_fr[1, 3]),
                        range_weight_scale=self.range_weight_scale,
                        stabilize_attitude=self.stabilize_attitude)
        # Odometry height drifts (2D: integrated z_est; 3D: ~1 cm/s while turning), and ground scanned a few seconds ago
        # would turn into a step next to ground scanned now. Anchor the height to the map's own ground around the robot.
        # What is published is moved back to the odometry's height (see height_shift), so the terrain, the robot and
        # everything drawn in RViz stay on the same surface.
        normal = T_fr[:3, 2] if self.footprint_follow_slope else None
        zr_foot = zr
        z_map = self.map.ground_height_at(T_fr[0, 3], T_fr[1, 3], normal=normal)
        dz = anchor_height_step(z_map, zr)
        if dz != 0.0:
            if self.use_imu_attitude and not self.odom_is_3d:
                self.z_est += dz
            else:
                self.z_fix += dz
            zr_foot = zr + dz
        elif z_map is not None and abs(z_map - zr) < 0.20:
            zr_foot = z_map
        self.map.set_footprint(T_fr[0, 3], T_fr[1, 3], zr_foot, self.footprint_radius, stamp,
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
        now = self.get_clock().now()
        self.map.expire(now.nanoseconds * 1e-9)
        stamp_tf, T_fr, T_tf = self.last_pose
        stamp = stamp_tf
        X, Y = self.map.cell_centers()
        layers = compute_traversability(
            self.map.h, self.params, sensor_xy=(T_fr[0, 3], T_fr[1, 3]), X=X, Y=Y)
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

        lethal_slope_mask = (
            (cost >= self.obstacle_cost)
            & ((np.nan_to_num(layers['slope_deg']) >= self.params.slope_critical_deg) | layers['dropoff_lethal'])
        )
        g_frame = self.fixed_frame
        Xg, Yg, rx_g, ry_g = X, Y, float(T_fr[0, 3]), float(T_fr[1, 3])
        if self.global_frame and self.global_frame != self.fixed_frame:
            tf_gm = self._lookup_quiet(self.global_frame, self.fixed_frame, stamp)
            if tf_gm is not None:
                g_frame = self.global_frame
                Xg, Yg, rx_g, ry_g = transform_xy_grid(
                    transform_to_matrix(tf_gm.transform), X, Y, T_fr[0, 3], T_fr[1, 3])
        if self._global_active_frame is not None and self._global_active_frame != g_frame:
            self.global_map.reset()
        self._global_active_frame = g_frame
        self.global_map.move_to(rx_g, ry_g)
        self.global_map.update_from_local(Xg, Yg, terr_cost, lethal_mask=lethal_slope_mask)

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
        if self.pub_elev.get_subscription_count():
            pts = np.stack([X[known], Y[known], H[known]], axis=1)
            self.pub_elev.publish(self.make_cloud(pts, self.fixed_frame, stamp, cost[known].astype(np.float32)))

        # Nav2 clouds in robot frame (sensor origin = robot -> correct raytracing)
        T_inv = np.linalg.inv(T_tf)
        lethal = cost >= self.obstacle_cost
        pts = np.stack([X[lethal], Y[lethal], H[lethal]], axis=1)
        self.pub_obst.publish(self.make_cloud(apply(T_inv, pts), self.robot_frame, stamp))
        free = known & ~lethal
        sub = np.zeros_like(free)
        sub[::self.ground_stride, ::self.ground_stride] = True
        free &= sub
        pts = np.stack([X[free], Y[free], H[free]], axis=1)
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
        m.data = data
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
        self.get_logger().info(
            f"clouds {s['clouds']} ({s['points'] / s['clouds']:.0f} pts avg, {s['proc_ms'] / s['clouds']:.1f} ms), "
            f"maps {s['pubs']} ({s['pub_ms'] / max(s['pubs'], 1):.1f} ms), known {known:.0f} %, "
            f"z_est {z_drift:+.2f} m, per frame {self.frames_seen}, "
            f"clouds dropped (no pose at their stamp) {s['tf_drop']}")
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
