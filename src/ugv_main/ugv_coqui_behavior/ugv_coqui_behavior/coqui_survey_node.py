#!/usr/bin/env python3
"""Coqui survey mission: explore an area, find calling Coqui frogs by ear, photograph them, record them.

    EXPLORE      drive over all the drivable ground of the survey area, listening all the time: to frontiers (the edge
                 of what the costmap has seen) and to drivable ground not heard yet (CoverageMap), standing still to
                 listen every explore_listen_every_m and at each coverage goal
      -> a call is heard whose bearing does not point at a frog already recorded
    HUNT         triangulate that one frog: stop and listen until IT has been heard from here, then move to the
                 reachable spot that adds the most bearing parallax (chosen from the costmap, checked with
                 Nav2's planner), repeat. Other frogs' calls never move the robot (acoustic_hunt.py)
      -> triangulation converged, or the frog becomes a lead to come back to
    VANTAGE      pick a camera viewpoint around the estimate (free, line of sight on the costmap,
                 reachable, never farther than photo_max_range_m), standoff from the estimated height (on the ground
                 vs perched); drive closer first when nothing around the frog has been mapped yet. When no viewpoint
                 is reachable the photo waits: exploration is pulled toward the frog and the photo is taken as soon
                 as a viewpoint becomes reachable (or the frog is recorded by ear at the end)
    PHOTO        aim the pan-tilt camera at the estimate, search a few offsets, centre on the frog
    RECORD       append the frog (map xyz + photo) to the survey record, back to EXPLORE
    REVISIT      go back to leads (frogs heard but not located) before calling the area covered
    RECOVER      no goal can be planned because the costmap has closed in around the robot: clear the costmaps
    UNSTICK      Nav2 failed 3 goals in a row, or RECOVER did not help: drive back to a place reached before
    HOME         when the area is covered or time is up

Design rules
  * Goals are checked with ComputePathToPose first; when Nav2 fails the node picks a different goal.
  * Only robot-side information is used: the costmap, the robot's own pose, the acoustic bearings /
    bearings from mic_array_localizer and the cameras. No GPS (the forest is GPS-denied), no simulation truth.
  * Everything runs on ROS time (sim time in Gazebo).

What it shows in RViz (watching only, nothing reads these back)
  /coqui_survey/markers   the complete scene (build_scene): area, coverage patches, frogs, the current
                          estimate, the hunt's bearing rays, the Nav2 goal, the camera aim and a status HUD
  /coqui_survey/hearing   one short-lived arrow per bearing heard, coloured by what the mission did with it
  /coqui_survey/photo     the last annotated frog photo
"""
import itertools
import json
import math
import os
import threading
import time
import uuid

import cv2
import numpy as np
import rclpy
from action_msgs.msg import GoalStatus
from builtin_interfaces.msg import Duration as MsgDuration, Time as MsgTime
from lifecycle_msgs.srv import GetState
from cv_bridge import CvBridge
from geometry_msgs.msg import Point, PointStamped, PoseStamped, Twist, Vector3
from nav2_msgs.action import ComputePathToPose, NavigateToPose
from nav2_msgs.srv import ClearEntireCostmap
from nav_msgs.msg import OccupancyGrid, Odometry
from rclpy.action import ActionClient
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import QoSDurabilityPolicy, QoSProfile, QoSReliabilityPolicy, qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image, Imu, PointCloud2
from std_msgs.msg import String
from std_srvs.srv import Empty
from visualization_msgs.msg import Marker, MarkerArray
import tf2_ros

from . import acoustic_hunt as ah
from . import slope_recovery as sr
from . import survey_planning as sp
from .survey_store import SurveyStore, load_known
from .survey_vision import annotate, detect_coqui
from .survey_viz import hud_text, ray_segments


def yaw_of(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


class MissionAbort(Exception):
    pass


PARAMS = {
    # area / coverage
    'survey_area': [20.0, 50.0, -14.0, 14.0],      # xmin, xmax, ymin, ymax in map frame
    'min_frontier_cells': 4,
    'frontier_min_dist_m': 1.5,
    'frontier_split_m': 3.0,
    'frontier_handoff_m': 2.0,
    'frontier_commit_m': 2.5,
    'frontier_commit_sec': 8.0,
    'frontier_commit_bonus_m': 3.0,
    'explore_listen_every_m': 8.0,
    'listen_min_unheard_m2': 15.0,
    'frontier_resume_radius_m': 2.0,
    'frontier_switch_ratio': 0.5,
    'frontier_size_weight': 0.15,
    'frontier_heading_penalty_m': 2.0,
    'whisper_bias_m': 5.0,
    'trajectory_cover_step_m': 1.5,
    'moving_cover_radius_m': 3.5,
    'cover_radius_m': 7.0,
    'listen_stop_sec': 4.0,
    'coverage_res_m': 0.5,
    'coverage_min_patches': 2,
    'coverage_size_weight_m': 0.3,
    'coverage_snap_m': 1.0,
    'coverage_fail_radius_m': 2.5,
    'frontier_attract_bonus_m': 4.0,
    'frontier_min_unheard_m2': 4.0,
    'frontier_gain_weight_m': 3.0,
    'failed_radius_m': 1.0,
    'failed_retry_sec': 90.0,
    'failed_backoff_factor': 3.0,
    'failed_max_attempts': 3,
    'failed_count_radius_m': 1.5,
    'plan_fence_margin_m': 0.0,
    'max_cooldown_resets': 2,
    # costmap
    'costmap_topic': '/global_costmap/costmap',
    'traversability_grid_topic': '/terrain_traversability/grid',
    'odom_topic': '/odom',
    'lethal_cost': 65,
    'path_max_cost': 87,
    'frontier_max_cost': 55,
    'vantage_max_cost': 55,
    'max_unknown_path_m': 1.2,
    'geofence_margin_m': 0.3,
    'fence_return_max_sec': 15.0,
    'slope_hazard_radius_m': 0.65,
    'clearance_m': 0.18,
    'terrain_cost_weight': 0.15,
    'path_slope_weight': 3.0,
    # detection / hunt
    'min_detection_snr_db': 7.0,
    'min_coherence': 0.85,
    'loudness_ref_db': 0.0,
    'loudness_gate_db': 10.0,
    'loudness_spread_db': 5.0,
    'hunt_trigger_range_m': 12.0,
    'moving_tf_max_age_s': 0.5,
    'anchor_wait_sec': 25.0,
    'anchor_listen_sec': 5.0,
    'loudness_prior_sd_db': 4.0,
    'passive_window_sec': 600.0,
    'detections_to_trigger': 2,
    'known_frog_radius_m': 2.0,
    'known_bearing_radius_m': 1.1,
    'frog_keepout_m': 0.9,
    'stationary_only_triangulation': True,
    'stationary_max_vx': 0.05,
    'stationary_max_wz': 0.12,
    'stationary_hold_sec': 0.25,
    'hunt_listen_max_sec': 45.0,
    'hunt_min_new_rays': 3,
    'min_step_separation_m': 0.7,
    'group_link_deg': 3.0,
    'partial_min_parallax_deg': 12.0,
    'lead_max_attempts': 3,
    'lead_retry_sec': 120.0,
    'lead_detour_m': 8.0,
    'lead_listen_sec': 25.0,
    'reject_empty_open_photo': True,
    'pose_sigma_m': 0.08,
    'adaptive_steps': True,
    'step_min_m': 0.8,
    'step_max_m': 1.8,
    'step_angles': 12,
    'keepout_m': 1.2,
    'approach_until_m': 5.0,
    'approach_gain_deg_per_m': 6.0,
    'step_cost_deg_per_m': 4.0,
    'max_steps': 8,
    'min_rays': 6,
    'min_baseline_m': 1.0,
    'min_parallax_deg': 15.0,
    'min_places': 3,
    'max_uncertainty_m': 0.6,
    'min_rays_per_place': 2,
    'max_level_sd_db': 3.0,
    'ray_inlier_deg': 2.0,
    'anchor_tol_deg': 6.0,
    'anchor_slack_max_deg': 8.0,
    'min_fix_range_m': 0.6,
    'max_range_m': 25.0,
    'doa_sigma_deg': 1.0,
    'bout_gap_s': 1.2,
    'nominal_range_max_m': 12.0,
    'hunt_timeout_sec': 420.0,
    'suppress_bearing_sec': 180.0,
    # vantage / camera
    'standoff_ground_m': 1.4,
    'standoff_elevated_m': 2.2,
    'elevated_threshold_m': 0.8,
    'vantage_angles': 16,
    'vantage_extra_radii_m': [0.0, 0.5, 1.0, 1.6],
    'photo_max_range_m': 4.0,
    'approach_max_m': 8.0,
    'approach_moves': 2,
    'pending_photo_check_sec': 15.0,
    'pending_photo_detour_m': 25.0,
    'los_skip_end_m': 0.5,
    'los_cost': 99,
    'no_los_penalty': 10.0,
    'extra_radius_penalty': 1.0,
    'camera_settle_sec': 2.0,
    'still_wait_sec': 4.0,
    'aim_tolerance_deg': 6.0,
    'vantage_listen_sec': 8.0,
    'vantage_confirm_sec': 45.0,
    'elevation_topic': '/terrain_traversability/elevation_cloud',
    'camera_scan_offsets': [0.0, 0.0, 0.15, 0.0, -0.15, 0.0, 0.0, 0.12, 0.0, -0.12],  # (dpan, dtilt) pairs
    'image_topic': '/pt_camera/image_raw',
    'camera_info_topic': '/pt_camera/camera_info',
    # mission
    'max_mission_sec': 3600.0,
    'return_home': True,
    'home_tolerance_m': 1.2,
    'home_max_stages': 30,
    'output_dir': '/root/ugv_ws/coqui_surveys',
    'run_id': '',
    'resume_survey': '',
    'geo_ref': '',       # '' = no lat/lon (GPS-denied). Operator-surveyed 'lat,lon,map_x,map_y,heading_deg' otherwise
    'nav_goal_timeout_sec': 90.0,
    'plan_check_max': 4,
    'global_frame': 'map',
    'base_frame': 'base_footprint',
    'array_frame': 'audio_array_base_link',
    # IMU steep-slope stall detection, obstacle-avoiding slow descent, & continuous safety watchdog
    'slope_recovery_enabled': True,
    'safety_monitor_enabled': True,
    'imu_topic': '/imu',
    'obstacle_grid_topic': '/terrain_traversability/obstacle_grid',
    'slope_cmd_vel_topic': '/cmd_vel_nav',
    'cmd_vel_monitor_topic': '/cmd_vel',
    **sr.SLOPE_DEFAULTS,
}


class CoquiSurveyNode(Node):
    def __init__(self):
        super().__init__('coqui_survey')
        for k, v in PARAMS.items():
            self.declare_parameter(k, v)
        self.cfg = {k: self.get_parameter(k).value for k in PARAMS}
        c = self.cfg
        self.gf, self.bf = c['global_frame'], c['base_frame']
        self.cb = ReentrantCallbackGroup()
        self.bridge = CvBridge()
        self.tf = tf2_ros.Buffer()
        self.tfl = tf2_ros.TransformListener(self.tf, self)
        self.lock = threading.Lock()

        # latest sensor data (written by callbacks, read by the mission thread)
        self.grid_msg = None
        self.trav_grid_msg = None
        self.obs_grid_msg = None
        self.imu_slope = None       # latest sr.imu_slope_info() dict
        self.imu_wx = 0.0
        self.imu_wy = 0.0
        self.imu_wz = 0.0           # latest IMU yaw angular velocity (rad/s)
        self.odom_vx = 0.0
        self.odom_wz = 0.0
        self._stationary_since = None
        self.last_cmd_vel = (0.0, 0.0, 0.0)   # (t, vx, wz)
        self.slope_detector = sr.SlopeStallDetector(c)
        self.safety = sr.SafetyMonitor(c)
        self.safety_abort_reason = None
        self.mission_active = False
        self.status = None          # last triangulation status (dict) since the last reset
        self.status_seq = 0
        self.ray_origins = []       # ray origins received since the last reset
        self.reset_time = 0.0
        self.image = None
        self.image_stamp = 0.0
        self.cam_info = None
        self.pt_state = Vector3()
        self.geo_ref = sp.parse_geo_ref(c['geo_ref'])   # (lat, lon, map_x, map_y, heading_deg) or None
        self.recent_doa = []        # [(t, bearing, loudness, origin_xy, obs, stationary)] near calls of the last 4 s
        self.passive_obs = []       # [(t, origin xyz, dir xyz, loudness)] stationary bearings, for triangulation
        self.whisper_rays = []      # [(t, origin_xy, bearing, loudness)] every bearing (incl. moving) for frontier bias
        self.listening_for_new_calls = False
        self.collecting = False     # True during a hunt: stationary bearings go into self.obs_inbox
        self.obs_inbox = []         # bearings heard since the hunt last looked [(t, origin xyz, dir xyz, loudness)]
        self.pending_call = None    # (t, bearing, origin_xy, obs (t, o, d, loudness), stationary)
        self.suppressed = []        # [(until_t, origin_xy, bearing)] calls we gave up on
        self.leads = ah.LeadBook(c)  # frogs heard but not located
        self.heard = {'calls': 0, 'moving': 0, 'no_tf': 0, 'blended': 0, 'near': 0}   # since the last hearing_stats event
        self._explore_goal = None   # frontier being driven to (commitment)
        self._resume_goal = None    # frontier to drive on to after a listening stop (sp.resume_first)
        self._listen_check_t = 0.0  # next time a drive checks whether a listening stop would hear anything new
        self._since_listen_m = 0.0  # metres driven since the robot last stood and listened
        self._last_odo_xy = None

        self.known = load_known(c['resume_survey'])
        run_id = c['run_id'] or time.strftime('survey_%Y%m%d_%H%M%S_') + uuid.uuid4().hex[:4]
        self.store = SurveyStore(c['output_dir'], run_id, {
            'frame': self.gf, 'survey_area_xy': list(c['survey_area']), 'resumed_from': c['resume_survey'] or None,
            'known_frogs_at_start': len(self.known),
            'note': 'pos is in the map frame (GPS-denied: no GPS is used); lat/lon only when geo_ref was given'})
        self.state = 'INIT'
        self.listened = []          # stationary listening spots (full cover_radius_m)
        self.moving_listened = []   # moving pass samples (narrower moving_cover_radius_m)
        self.cov = None             # sp.CoverageMap of the survey area (created at START)
        self._cov_seen = (0, 0)     # how many of listened / moving_listened are marked heard in self.cov
        self.pending_book = sp.PendingPhotoBook()
        self.pending_photos = self.pending_book.entries   # frogs located whose photo waits for a reachable viewpoint
        self.frontier_stalls = sp.FrontierStallTracker()
        self.plan_rejects = {}      # why plan_length refused goals since the last report: planner/endpoint/geofence/...
        # failed goals: cooldown failed_retry_sec, x failed_backoff_factor on each repeat, dropped after max attempts
        self.failures = sp.FailureBook(c['failed_retry_sec'], c['failed_backoff_factor'], c['failed_max_attempts'],
                                       c['failed_count_radius_m'], c['failed_radius_m'])
        self.cooldown_resets = 0
        self.good_spots = []        # places Nav2 has driven the robot to successfully
        self.last_flat_pose = None  # most recent (x, y, z, yaw) where IMU tilt <= slope_flat_deg
        self.slope_hazards = []     # [(x, y, radius)] tactile IMU-confirmed rollover/stall slope spots
        self.elevation_book = sp.ElevationBook(resolution=0.50, alpha=0.35)
        self._last_elev_book_t = -10.0
        self.nav_fail_streak = 0
        self._active_nav_handle = None
        self._last_cover_xy = None
        self._last_passive_check = 0.0
        self._last_passive_t = -1.0
        self.rejected_fixes = []    # fixes a photo contradicted
        # what RViz shows (publish_markers / build_scene); None = not shown. Own lock: the mission thread and
        # the 1 Hz timer both publish the scene.
        self.viz_lock = threading.Lock()
        self.viz = {'goal': None, 'estimate': None, 'rays': None, 'anchor': None, 'aim': None,
                    'hud_state': self.state, 'hud_info': {}, 'hud_since': 0.0}
        self.hearing_ids = itertools.count()

        sensor = qos_profile_sensor_data
        latched = QoSProfile(depth=1, reliability=QoSReliabilityPolicy.RELIABLE,
                             durability=QoSDurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(OccupancyGrid, c['costmap_topic'], self._grid_cb, 1, callback_group=self.cb)
        self.create_subscription(OccupancyGrid, c['traversability_grid_topic'], self._trav_grid_cb, latched,
                                 callback_group=self.cb)
        self.create_subscription(OccupancyGrid, c['obstacle_grid_topic'], self._obs_grid_cb, latched,
                                 callback_group=self.cb)
        self.create_subscription(Odometry, c['odom_topic'], self._odom_cb, sensor, callback_group=self.cb)
        self.create_subscription(Imu, c['imu_topic'], self._imu_cb, sensor, callback_group=self.cb)
        self.create_subscription(Twist, c['cmd_vel_monitor_topic'], self._cmd_vel_cb, 10, callback_group=self.cb)
        self.create_subscription(String, '/ugv_audio/triangulation_status', self._status_cb, 20,
                                 callback_group=self.cb)
        self.create_subscription(String, '/ugv_audio/call', self._call_cb, 50, callback_group=self.cb)
        self.elev_msg = None
        self.create_subscription(PointCloud2, c['elevation_topic'], self._elev_cb, 1, callback_group=self.cb)
        self.create_subscription(Image, c['image_topic'], self._image_cb, sensor, callback_group=self.cb)
        self.create_subscription(CameraInfo, c['camera_info_topic'], self._caminfo_cb, sensor, callback_group=self.cb)
        self.create_subscription(Vector3, '/coqui_behavior/pan_tilt_state', self._pt_cb, 10, callback_group=self.cb)
        self.slope_cmd_pub = self.create_publisher(Twist, c['slope_cmd_vel_topic'], 10)
        self.emergency_cmd_pub = self.create_publisher(Twist, c['cmd_vel_monitor_topic'], 10)
        self.reset_pub = self.create_publisher(String, '/coqui/reset_triangulation', 10)
        self.look_pub = self.create_publisher(PointStamped, '/coqui_behavior/look_at_point', 10)
        self.ptcmd_pub = self.create_publisher(Vector3, '/coqui_behavior/pan_tilt_cmd', 10)
        self.state_pub = self.create_publisher(String, '/coqui_survey/state', latched)
        self.marker_pub = self.create_publisher(MarkerArray, '/coqui_survey/markers', latched)
        self.hearing_pub = self.create_publisher(
            MarkerArray, '/coqui_survey/hearing',
            QoSProfile(depth=20, reliability=QoSReliabilityPolicy.RELIABLE, durability=QoSDurabilityPolicy.VOLATILE))
        self.photo_pub = self.create_publisher(Image, '/coqui_survey/photo', latched)
        self.clear_global = self.create_client(ClearEntireCostmap, '/global_costmap/clear_entirely_global_costmap',
                                               callback_group=self.cb)
        self.clear_local = self.create_client(ClearEntireCostmap, '/local_costmap/clear_entirely_local_costmap',
                                              callback_group=self.cb)
        self.clear_trav_local = self.create_client(Empty, '/terrain_traversability/clear_local',
                                                   callback_group=self.cb)
        self.clear_trav_global = self.create_client(Empty, '/terrain_traversability/clear_global',
                                                    callback_group=self.cb)
        self.nav = ActionClient(self, NavigateToPose, 'navigate_to_pose', callback_group=self.cb)
        self.planner = ActionClient(self, ComputePathToPose, 'compute_path_to_pose', callback_group=self.cb)
        self.create_timer(1.0, self._viz_timer_cb, callback_group=self.cb)
        self.create_timer(0.1, self._safety_timer_cb, callback_group=self.cb)
        self.create_timer(60.0, self._hearing_stats_cb, callback_group=self.cb)
        self.get_logger().info(f'Coqui survey -> {self.store.dir} (known frogs at start: {len(self.known)})')

    # ===================================================================================== callbacks
    def _grid_cb(self, msg):
        self.grid_msg = msg
        self.safety.record_sensor('costmap', self.now())

    def _trav_grid_cb(self, msg):
        self.trav_grid_msg = msg
        self.safety.record_sensor('traversability', self.now())

    def _obs_grid_cb(self, msg):
        self.obs_grid_msg = msg
        self.safety.record_sensor('traversability', self.now())

    def _odom_cb(self, msg):
        t = self.now()
        vx = float(msg.twist.twist.linear.x)
        wz = float(msg.twist.twist.angular.z)
        self.odom_vx = vx
        self.odom_wz = wz
        still = (abs(vx) <= float(self.cfg['stationary_max_vx'])
                 and abs(wz) <= float(self.cfg['stationary_max_wz'])
                 and abs(self.imu_wz) <= float(self.cfg['stationary_max_wz']))
        if still:
            if self._stationary_since is None and t > 0.0:
                self._stationary_since = t
        else:
            self._stationary_since = None

    def _is_stationary(self, now_t=None):
        if now_t is None:
            now_t = self.now()
        if self._stationary_since is None:
            return False
        return (now_t - self._stationary_since) >= float(self.cfg['stationary_hold_sec'])

    def _imu_cb(self, msg):
        q = msg.orientation
        a = msg.linear_acceleration
        info = sr.imu_slope_info(q.x, q.y, q.z, q.w, a.x, a.y, a.z)
        self.imu_slope = info
        self.imu_wx = float(msg.angular_velocity.x)
        self.imu_wy = float(msg.angular_velocity.y)
        self.imu_wz = float(msg.angular_velocity.z)
        self.slope_detector.update_tilt(info['tilt_deg'], roll_deg=info['roll_deg'])
        self.safety.record_sensor('imu', self.now())
        if abs(self.imu_wz) > float(self.cfg['stationary_max_wz']):
            self._stationary_since = None

    def _safety_timer_cb(self):
        """Continuous 10 Hz mission-wide safety monitor (runs in EVERY state, not just Nav2 goals)."""
        if not self.mission_active or not self.cfg.get('safety_monitor_enabled', True) or not self._clock_ready():
            return
        if self.safety_abort_reason is not None:
            self._emergency_stop()
            return
        now_t = self.now()
        p = self.pose(quiet=True)
        if p is not None:
            self.safety.record_sensor('tf', now_t)
            if self.imu_slope is not None and self.imu_slope['tilt_deg'] <= float(self.cfg['slope_flat_deg']):
                self.last_flat_pose = p
        tilt = self.imu_slope['tilt_deg'] if self.imu_slope is not None else None
        code, detail = self.safety.update(
            now_t,
            pose_xyz=p[:3] if p is not None else None,
            tilt_deg=tilt,
            imu_wx=self.imu_wx,
            imu_wy=self.imu_wy,
        )
        if code is not None:
            self._trigger_safety_abort(f'{code}: {detail}')
            return
        stale = self.safety.check_stale_sensors(now_t)
        if stale is not None:
            self._trigger_safety_abort(f'stale_sensor: {stale}')

    def _emergency_stop(self):
        zero = Twist()
        try:
            self.slope_cmd_pub.publish(zero)
            self.emergency_cmd_pub.publish(zero)
        except Exception:
            pass

    def _trigger_safety_abort(self, reason):
        if self.safety_abort_reason is not None:
            return
        self.safety_abort_reason = reason
        self.get_logger().error(f'[SAFETY ABORT] {reason} — stopping robot and aborting mission!')
        self._emergency_stop()
        try:
            self.store.log_event('safety_abort', reason=reason, t=round(self.now(), 2))
        except Exception:
            pass
        h = self._active_nav_handle
        if h is not None:
            try:
                h.cancel_goal_async()
            except Exception:
                pass

    def _check_safety_abort(self):
        if self.safety_abort_reason is not None:
            self._cancel_active_nav()
            self._emergency_stop()
            raise MissionAbort(f'safety stop ({self.safety_abort_reason})')

    def _cmd_vel_cb(self, msg):
        self.last_cmd_vel = (self.now(), float(msg.linear.x), float(msg.angular.z))

    def _status_cb(self, msg):
        try:
            st = json.loads(msg.data)
        except ValueError:
            return
        with self.lock:
            if self.now() < self.reset_time:
                return
            self.status = st
            self.status_seq += 1
            o = st.get('ray_origin')
            if o and all(math.hypot(o[0] - p[0], o[1] - p[1]) > 0.3 for p in self.ray_origins):
                self.ray_origins.append((o[0], o[1]))

    def _bearing_tf(self, frame, stamp, stationary):
        """TF of the microphone array for a call heard at `stamp`. The call often arrives a few ms before the pose of the
        same instant; a driving robot then takes the newest pose (at most moving_tf_max_age_s old), which is plenty to
        notice a frog. Returning None here is what made the robot deaf whenever its wheels turned."""
        try:
            return self.tf.lookup_transform(self.gf, frame, stamp)
        except Exception:
            pass
        try:
            tf = self.tf.lookup_transform(self.gf, frame, Time())
        except Exception:
            return None
        if stationary or stamp.nanoseconds == 0:
            return tf
        tf_t = Time.from_msg(tf.header.stamp).nanoseconds
        age = abs(stamp.nanoseconds - tf_t) * 1e-9
        return tf if tf_t == 0 or age <= float(self.cfg['moving_tf_max_age_s']) else None

    def _call_cb(self, msg):
        """One detected coqui call from mic_array_localizer (JSON, see its docstring)."""
        try:
            call = json.loads(msg.data)
            az, el, loud = float(call['az']), float(call['el']), float(call['level_db'])
            snr, coherence = float(call['snr_db']), float(call.get('coherence', 1.0))
        except (ValueError, KeyError, TypeError):
            return
        if snr < self.cfg['min_detection_snr_db']:
            return
        active = self.listening_for_new_calls or self.collecting
        t = float(call.get('t', 0.0)) or self.now()
        stationary = self._is_stationary(t)   # standing when the call was captured, not when it got here
        frame = call.get('frame') or self.cfg['array_frame']
        tf = self._bearing_tf(frame, Time(nanoseconds=int(t * 1e9)), stationary)
        with self.lock:
            self.heard['calls'] += 1
            self.heard['moving'] += 0 if stationary else 1
            self.heard['no_tf'] += 1 if tf is None else 0
        if tf is None:
            return
        # 3D bearing in the map frame (array may be tilted on a slope)
        q = tf.transform.rotation
        R = np.array([[1 - 2 * (q.y * q.y + q.z * q.z), 2 * (q.x * q.y - q.z * q.w), 2 * (q.x * q.z + q.y * q.w)],
                      [2 * (q.x * q.y + q.z * q.w), 1 - 2 * (q.x * q.x + q.z * q.z), 2 * (q.y * q.z - q.x * q.w)],
                      [2 * (q.x * q.z - q.y * q.w), 2 * (q.y * q.z + q.x * q.w), 1 - 2 * (q.x * q.x + q.y * q.y)]])
        d = R @ np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
        o = np.array([tf.transform.translation.x, tf.transform.translation.y, tf.transform.translation.z])
        bearing = math.atan2(d[1], d[0])
        origin = (o[0], o[1])
        clean = coherence >= float(self.cfg['min_coherence'])
        # positions come only from a standing robot and from calls that are one frog: two frogs calling at once blend
        # into a bearing that points at neither
        use_for_pos = clean and (stationary or not self.cfg.get('stationary_only_triangulation', True))
        # every bearing is drawn in RViz (show_bearing), coloured by what happens to it below
        if not clean:
            with self.lock:
                self.heard['blended'] += 1
        # not listening right now (photographing, driving home, ...), or two frogs at once while standing. While driving
        # the motors cost coherence too: such a bearing may still stop the robot, it just never becomes a position.
        if not active or (not clean and (stationary or coherence < 0.5 * float(self.cfg['min_coherence']))):
            self.show_bearing(o, d, 'ignored')
            return
        obs = (t, o, d, loud)
        br_radius = float(self.cfg.get('known_bearing_radius_m', self.cfg['known_frog_radius_m']))
        if sp.bearing_points_at_known(origin, bearing, self.known, br_radius, loudness=loud, cfg=self.cfg):
            self.show_bearing(o, d, 'ignored')
            return
        if self.collecting:
            if use_for_pos:
                with self.lock:
                    self.obs_inbox.append(obs)
            self.show_bearing(o, d, 'hunt' if use_for_pos else 'ignored')
            return
        near = sp.call_is_near(loud, self.cfg)
        with self.lock:
            win = self.cfg['passive_window_sec']
            self.whisper_rays = [r for r in self.whisper_rays if t - r[0] < 120.0][-59:] + [(t, origin, bearing, loud)]
            if use_for_pos:
                self.passive_obs = [r for r in self.passive_obs if t - r[0] < win][-399:] + [obs]
            self.heard['near'] += 1 if near else 0
        for until, s_xy, s_bearing in self.suppressed:   # calls we already gave up on from near here
            if t < until and math.hypot(s_xy[0] - origin[0], s_xy[1] - origin[1]) < 3.0 and \
                    abs(sp.wrap(s_bearing - bearing)) < math.radians(20):
                self.show_bearing(o, d, 'ignored')
                return
        lead = self.leads.match(origin, bearing, loud)
        if lead is not None and (self.leads.exhausted(lead) or self.now() - lead['t'] < self.cfg['lead_retry_sec']):
            self.show_bearing(o, d, 'ignored')   # already tried lately; its bearings are banked for the revisit
            return
        self.show_bearing(o, d, 'new')
        # Two tiers by distance (from loudness, not SNR: SNR also falls when the motors are loud): far calls bias
        # frontier exploration and are banked when stationary; near ones stop the robot for a hunt.
        if not near:
            return
        with self.lock:
            self.recent_doa = [r for r in self.recent_doa if t - r[0] < 6.0] + \
                [(t, bearing, loud, origin, obs, use_for_pos)]
            agree = [r for r in self.recent_doa if abs(sp.wrap(r[1] - bearing)) < math.radians(15)
                     and abs(r[2] - loud) <= 6.0]
            if len(agree) >= self.cfg['detections_to_trigger'] and self.pending_call is None:
                self.pending_call = (t, bearing, origin, obs, use_for_pos)

    def _elev_cb(self, msg):
        self.elev_msg = msg     # read on demand (ground_z) and cached into persistent ElevationBook
        now_t = self.now()
        if msg is not None and msg.width > 0 and now_t - self._last_elev_book_t >= 1.0:
            try:
                tf = self.tf.lookup_transform(self.gf, msg.header.frame_id, Time()).transform
                a = np.frombuffer(msg.data, np.float32).reshape(-1, msg.point_step // 4)[::4, :3].astype(float)
                yaw = 2.0 * math.atan2(tf.rotation.z, tf.rotation.w)
                cs, sn = math.cos(yaw), math.sin(yaw)
                px = cs * a[:, 0] - sn * a[:, 1] + tf.translation.x
                py = sn * a[:, 0] + cs * a[:, 1] + tf.translation.y
                pz = a[:, 2] + tf.translation.z
                self.elevation_book.update_points(px, py, pz)
                self._last_elev_book_t = now_t
            except Exception:
                pass

    def ground_z(self, x, y, radius=0.45):
        """Measured terrain height (map) around (x, y), falling back to persistent ElevationBook,
        or None where the robot has never seen the ground."""
        msg = self.elev_msg
        if msg is not None and msg.width > 0:
            try:
                tf = self.tf.lookup_transform(self.gf, msg.header.frame_id, Time()).transform
                a = np.frombuffer(msg.data, np.float32).reshape(-1, msg.point_step // 4)[:, :3].astype(float)
                yaw = 2.0 * math.atan2(tf.rotation.z, tf.rotation.w)
                cs, sn = math.cos(yaw), math.sin(yaw)
                px = cs * a[:, 0] - sn * a[:, 1] + tf.translation.x
                py = sn * a[:, 0] + cs * a[:, 1] + tf.translation.y
                m = np.hypot(px - x, py - y) <= radius
                if int(m.sum()) >= 5:
                    # low percentile: grass and bushes stand on the ground, they are not the ground
                    return float(np.percentile(a[m, 2], 20) + tf.translation.z)
            except Exception:
                pass
        return self.elevation_book.ground_z(x, y, radius=max(radius, 1.0))

    def _image_cb(self, msg):
        self.image = msg
        self.image_stamp = self.now()

    def _caminfo_cb(self, msg):
        self.cam_info = msg

    def _pt_cb(self, msg):
        self.pt_state = msg

    def _viz_timer_cb(self):
        self.publish_markers()   # 1 Hz: keeps the RViz HUD clock and state live (never waits)

    def _hearing_stats_cb(self):
        """Once a minute in events.jsonl: what the microphones gave the mission (is the robot deaf while driving?)."""
        if not self.mission_active or not self._clock_ready():
            return
        with self.lock:
            st, self.heard = self.heard, {k: 0 for k in self.heard}
        self.store.log_event('hearing_stats', t=round(self.now(), 1), **st)

    # ======================================================================================= helpers
    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def _clock_ready(self):
        return (not self.get_parameter('use_sim_time').value) or self.get_clock().now().nanoseconds > 0

    def sleep(self, sec, abort_on_call=False):
        end = self.now() + sec
        while rclpy.ok() and self.now() < end:
            self._check_safety_abort()
            if abort_on_call and self.pending_call is not None:
                return False
            time.sleep(0.05)
        return True

    def pose(self, quiet=False):
        return self.pose_in_frame(self.gf, quiet=quiet)

    def pose_in_frame(self, target_frame, quiet=False):
        try:
            tf = self.tf.lookup_transform(target_frame, self.bf, Time())
        except Exception as e:
            if not quiet:
                self.get_logger().warn(f'no {target_frame}->{self.bf}: {e}', throttle_duration_sec=5.0)
            return None
        t = tf.transform.translation
        return t.x, t.y, t.z, yaw_of(tf.transform.rotation)

    def grid(self):
        if self.grid_msg is None:
            return None
        g = sp.Grid.from_msg(self.grid_msg)
        return sp.apply_hazards(g, self.slope_hazards) if self.slope_hazards else g

    def set_state(self, s, **info):
        self.state = s
        info.update(state=s, t=round(self.now(), 1), frogs_found=len(self.store.frogs))
        self.store.log_event('state', **info)
        if not rclpy.ok():
            return
        self.state_pub.publish(String(data=json.dumps(info)))
        self.get_logger().info(f'[{s}] ' + ', '.join(f'{k}={v}' for k, v in info.items() if k not in ('state', 't')))
        hud = dict(info, listen_s=self.cfg['listen_stop_sec']) if s == 'LISTEN' else dict(info)
        self.publish_markers(hud_state=s, hud_info=hud, hud_since=self.now())   # RViz status HUD

    def time_left(self):
        return self.cfg['max_mission_sec'] - (self.now() - self.t_start)

    def _wait(self, fut, timeout_wall):
        end = time.time() + timeout_wall
        while not fut.done():
            if time.time() > end or not rclpy.ok():
                return None
            time.sleep(0.02)
        return fut.result()

    def _goal_pose(self, x, y, yaw):
        ps = PoseStamped()
        ps.header.frame_id = self.gf
        ps.header.stamp = self.get_clock().now().to_msg()
        ps.pose.position.x, ps.pose.position.y = float(x), float(y)
        ps.pose.orientation.z, ps.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        return ps

    def plan_length(self, x, y):
        """Path length Nav2's planner finds from the robot to (x, y), or None if unreachable."""
        g = ComputePathToPose.Goal()
        g.goal = self._goal_pose(x, y, 0.0)
        g.planner_id = 'GridBased'
        g.use_start = False
        h = self._wait(self.planner.send_goal_async(g), 10.0)
        if h is None or not h.accepted:
            return self._plan_rejected('planner')
        r = self._wait(h.get_result_async(), 15.0)
        if r is None or r.status != GoalStatus.STATUS_SUCCEEDED or not r.result.path.poses:
            return self._plan_rejected('planner')
        pts = [(p.pose.position.x, p.pose.position.y) for p in r.result.path.poses]
        if math.hypot(pts[-1][0] - x, pts[-1][1] - y) > 0.6:   # planner tolerance landed elsewhere
            return self._plan_rejected('endpoint')
        # plans stay inside the area (plan_fence_margin_m), so the controller's corner cutting has the whole
        # geofence_margin_m before a drive is stopped (with both at 0.3 it had 5 cm: forest run 5 crossed at 48.87)
        area = self.cfg['survey_area']
        if sp.path_leaves_area(pts, area, float(self.cfg['plan_fence_margin_m']), sp.outside_area_m(pts[0], area)):
            return self._plan_rejected('geofence')
        g_map = self.grid()
        # Nav2 never plans through obstacles; this catches steep slopes and drop-offs it may still cut across
        # (90 until confirmed lethal), not the inflation it is allowed to pass at > the robot's inscribed radius
        if sp.path_crosses_lethal(pts, g_map, int(self.cfg['path_max_cost'])):
            return self._plan_rejected('steep')
        max_unk = float(self.cfg.get('max_unknown_path_m', 1.2))
        if max_unk > 0.0 and sp.path_unknown_run_m(pts, g_map) > max_unk:
            return self._plan_rejected('unknown')
        return sp.path_terrain_cost(pts, g_map, self.cfg['path_slope_weight'])

    def _plan_rejected(self, why):
        """Count why plan_length refused a goal (logged with goals_unreachable / home_stuck events)."""
        self.plan_rejects[why] = self.plan_rejects.get(why, 0) + 1
        return None

    def best_reachable(self, candidates, extra_cost=None, fast_accept=False, max_checks=None,
                       first_reachable=False):
        """candidates: [(x, y, ...)] in preference order. Plans to up to `max_checks` (default
        `plan_check_max`) and returns (candidate, path_len) with the lowest `(L + extra_cost)`, or
        (None, None). When `first_reachable=True` (priority-ordered return-home staging), returns the
        first plannable candidate. When `fast_accept=True`, early-accepts ONLY when the current best
        cannot be beaten by any remaining candidate under the Euclidean lower bound (eliminating H12
        frontier ping-ponging)."""
        p = self.pose(quiet=True) if fast_accept else None
        limit = int(self.cfg['plan_check_max']) if max_checks is None else int(max_checks)
        return sp.select_best_reachable(
            candidates, self.plan_length,
            robot_xy=None if p is None else (p[0], p[1]),
            extra_cost=extra_cost,
            fast_accept=fast_accept,
            max_checks=limit,
            first_reachable=first_reachable)

    def _active_failed(self):
        return self.failures.active(self.now())

    def _mark_failed(self, pt):
        """Leave pt out for a while (longer each time it fails again); returns the cooldown, inf once dropped."""
        cool = self.failures.mark(pt, self.now())
        if math.isinf(cool):
            self.store.log_event('goal_dropped', t=round(self.now(), 1), at=[round(pt[0], 2), round(pt[1], 2)],
                                 failures=self.failures.failures_near(pt))
        return cool

    def _weak_rays(self):
        """Recent passive bearings [(origin_xy, bearing_rad, snr)] not pointing at known/suppressed frogs."""
        t = self.now()
        win = 120.0
        br_radius = float(self.cfg.get('known_bearing_radius_m', self.cfg['known_frog_radius_m']))
        with self.lock:
            snap = list(self.whisper_rays)
        out = []
        for rt, origin, br, loud in snap:
            if t - rt > win:
                continue
            if sp.bearing_points_at_known(origin, br, self.known, br_radius, loudness=loud, cfg=self.cfg):
                continue
            if any(t < until and math.hypot(s_xy[0] - origin[0], s_xy[1] - origin[1]) < 3.0 and
                   abs(sp.wrap(s_b - br)) < math.radians(20) for until, s_xy, s_b in self.suppressed):
                continue
            out.append((origin, br, loud))
        return out[-20:]

    def _usable_passive(self, limit=200):
        """Banked stationary bearings that do not point at recorded frogs (newest last)."""
        t = self.now()
        win = self.cfg['passive_window_sec']
        br_radius = float(self.cfg.get('known_bearing_radius_m', self.cfg['known_frog_radius_m']))
        with self.lock:
            recent = [r for r in self.passive_obs if t - r[0] < win][-limit:]
        return [r for r in recent if not sp.bearing_points_at_known(
            (float(r[1][0]), float(r[1][1])), math.atan2(float(r[2][1]), float(r[2][0])), self.known, br_radius,
            loudness=r[3], cfg=self.cfg)]

    def _check_passive_trigger(self):
        """Start a hunt if the banked stationary bearings already locate an unrecorded frog completely."""
        t = self.now()
        if self.pending_call is not None or t - self._last_passive_check < 1.5:
            return
        self._last_passive_check = t
        obs = self._usable_passive()
        if len(obs) < int(self.cfg['min_rays']) or obs[-1][0] == self._last_passive_t:
            return
        self._last_passive_t = obs[-1][0]
        # anchor on each recent group of bearings in turn: in a chorus the newest bearing is any frog's
        tried = []
        for k in range(len(obs) - 1, max(-1, len(obs) - 12), -1):
            ob = obs[k]
            br = math.atan2(float(ob[2][1]), float(ob[2][0]))
            if any(abs(sp.wrap(br - b)) < math.radians(6) and math.hypot(ob[1][0] - o[0], ob[1][1] - o[1]) < 0.5
                   for b, o in tried):
                continue
            tried.append((br, ob[1]))
            if any(t < until and math.hypot(s_xy[0] - ob[1][0], s_xy[1] - ob[1][1]) < 3.0 and
                   abs(sp.wrap(s_b - br)) < math.radians(20) for until, s_xy, s_b in self.suppressed):
                continue
            tri, a_obs = sp.check_passive_triangulation(obs[:k] + obs[k + 1:] + [ob], self.known, self.cfg)
            if tri is not None and a_obs is not None and not self._rejected_spot(tri['pos']):
                with self.lock:
                    if self.pending_call is None:
                        self.pending_call = (a_obs[0], br, (float(a_obs[1][0]), float(a_obs[1][1])), a_obs, True)
                return

    def _rejected_spot(self, pos):
        """A photo already showed there is no frog at pos."""
        return any(math.hypot(pos[0] - r[0], pos[1] - r[1]) < 0.8 for r in self.rejected_fixes)

    def _record_cover_pose(self, p, stationary=False):
        if p is None or not self.listening_for_new_calls:
            return
        if stationary:
            self.listened.append((p[0], p[1]))
            if not self.good_spots or math.hypot(p[0] - self.good_spots[-1][0], p[1] - self.good_spots[-1][1]) >= 0.5:
                self.good_spots.append((p[0], p[1]))
            self._last_cover_xy = (p[0], p[1])
            self._since_listen_m = 0.0
            return
        step = self.cfg['trajectory_cover_step_m']
        if self._last_cover_xy is None or math.hypot(p[0] - self._last_cover_xy[0], p[1] - self._last_cover_xy[1]) >= step:
            self._last_cover_xy = (p[0], p[1])
            self.moving_listened.append((p[0], p[1]))

    def _cancel_active_nav(self):
        h = self._active_nav_handle
        self._active_nav_handle = None
        if h is not None:
            try:
                self._wait(h.cancel_goal_async(), 3.0)
            except Exception:
                pass

    def _track_distance(self, p):
        """Metres driven since the robot last stood and listened."""
        if self._last_odo_xy is not None:
            self._since_listen_m += math.hypot(p[0] - self._last_odo_xy[0], p[1] - self._last_odo_xy[1])
        self._last_odo_xy = (p[0], p[1])

    def navigate(self, x, y, yaw, label, abort_on_call=False, handoff_frontier=False, periodic_listen=False):
        """Drive with Nav2. Returns 'SUCCEEDED', 'HANDOFF' (preemptive frontier handoff while moving),
        'FAILED', 'CALL' (cancelled because a new call was heard), 'LISTEN', or 'TIMEOUT'."""
        self.publish_markers(goal=(x, y, yaw, label))
        try:
            res = self._navigate(x, y, yaw, abort_on_call, handoff_frontier, periodic_listen)
        finally:
            if not handoff_frontier or self._active_nav_handle is None:
                self.publish_markers(goal=None)
        if isinstance(res, tuple) and res[0] == 'SLOPE_STALL':
            if res[1] == 'capsized':
                self._emergency_stop()
                raise MissionAbort('capsized during navigation')
            self.slope_descent(reason=res[1], bad_goal=(x, y))
            return 'FAILED'
        return res

    def _navigate(self, x, y, yaw, abort_on_call, handoff_frontier=False, periodic_listen=False):
        self._check_safety_abort()
        area, fence = self.cfg['survey_area'], float(self.cfg['geofence_margin_m'])
        p_pre = self.pose(quiet=True)
        if p_pre is not None and sp.outside_area_m(p_pre, area) > 0.5 * fence:
            # never start a Nav2 goal from beyond the fence: the controller may first roll on outward before it
            # turns (forest run 4 fell off the terrain edge that way, 0.1 m farther out with every new goal)
            self.return_inside_fence(goal=(x, y))
        g = NavigateToPose.Goal()
        g.pose = self._goal_pose(x, y, yaw)
        h = self._wait(self.nav.send_goal_async(g), 10.0)
        if h is None or not h.accepted:
            self._active_nav_handle = None
            self.nav_fail_streak += 1
            return 'FAILED'
        self._active_nav_handle = h
        res_f = h.get_result_async()
        t_start = self.now()
        t_end = t_start + self.cfg['nav_goal_timeout_sec']
        self.slope_detector.reset_motion()
        p_start = self.pose(quiet=True)
        # the limit never grows with the start: a start just outside (within half the margin) gets 5 cm, no more,
        # so goal after goal cannot ratchet the robot outward
        fence_limit = max(fence, 0.0 if p_start is None else sp.outside_area_m(p_start, area)) + 0.05
        while rclpy.ok() and not res_f.done():
            self._check_safety_abort()
            p = self.pose(quiet=True)
            now_t = self.now()
            if p is not None:
                self._track_distance(p)
                if self.imu_slope is not None and self.imu_slope['tilt_deg'] <= float(self.cfg['slope_flat_deg']):
                    self.last_flat_pose = p
            if self.cfg['slope_recovery_enabled'] and p is not None and self.imu_slope is not None:
                cmd_t, cmd_vx, cmd_wz = self.last_cmd_vel
                if now_t - cmd_t > 0.6:
                    cmd_vx, cmd_wz = 0.0, 0.0
                stall = self.slope_detector.update(
                    now_t, p[0], p[1], p[3],
                    self.imu_slope['tilt_deg'], self.imu_wz, cmd_vx, cmd_wz,
                    active=True, roll_deg=self.imu_slope['roll_deg'])
                if stall is not None:
                    self.get_logger().warn(
                        f'IMU detected {stall} on {self.slope_detector.smooth_tilt_deg:.1f} deg slope '
                        f'at ({p[0]:.2f}, {p[1]:.2f}); cancelling Nav2')
                    self._cancel_active_nav()
                    return ('SLOPE_STALL', stall)
            if abort_on_call:
                self._record_cover_pose(p, stationary=False)
                self._check_passive_trigger()
                if self.pending_call is not None:
                    self._cancel_active_nav()
                    return 'CALL'
                if periodic_listen and self.listening_for_new_calls and now_t >= self._listen_check_t and \
                        self._since_listen_m >= self.cfg['explore_listen_every_m']:
                    # stop only where a listen hears ground not heard yet; crossing heard ground it drives on
                    self._listen_check_t = now_t + 1.0
                    if self.listen_worthwhile(p, self.cfg['listen_min_unheard_m2']):
                        self._cancel_active_nav()
                        return 'LISTEN'
            if p is not None and sp.outside_area_m(p, area) > fence_limit:
                # Nav2's replanning or the controller carried the robot out of the survey area: stop before the
                # ground it has no measurement of (beyond the area it may be a void) and let the caller pick again
                self._cancel_active_nav()
                self.store.log_event('geofence', t=round(now_t, 1), at=[round(p[0], 2), round(p[1], 2)],
                                     goal=[round(x, 2), round(y, 2)])
                self.get_logger().warn(f'left the survey area at ({p[0]:.2f}, {p[1]:.2f}): stopping this goal')
                self.return_inside_fence(goal=(x, y))
                self._count_nav_failure(p_start)
                return 'FAILED'
            if handoff_frontier and p is not None and now_t - t_start > 0.8:
                dist_goal = math.hypot(x - p[0], y - p[1])
                driven = 0.0 if p_start is None else math.hypot(p[0] - p_start[0], p[1] - p_start[1])
                if sp.frontier_handoff(dist_goal, driven, now_t - t_start,
                                       sp.frontier_still_unknown((x, y), self.grid(), 1.2), self.cfg,
                                       None if p_start is None else math.hypot(x - p_start[0], y - p_start[1])):
                    # keep robot rolling at speed while explore_step computes and preempts with the next frontier
                    self.nav_fail_streak = 0
                    self.good_spots.append((p[0], p[1]))
                    return 'HANDOFF'
            if now_t > t_end:
                self._cancel_active_nav()
                self._count_nav_failure(p_start)
                return 'TIMEOUT'
            time.sleep(0.05)
        self._active_nav_handle = None
        r = res_f.result()
        ok = r is not None and r.status == GoalStatus.STATUS_SUCCEEDED
        if ok:
            self.nav_fail_streak = 0
            p = self.pose(quiet=True)
            if p is not None:
                self.good_spots.append((p[0], p[1]))
        else:
            if self.cfg['slope_recovery_enabled'] and self.slope_detector.is_capsized():
                return ('SLOPE_STALL', 'capsized')
            if self.cfg['slope_recovery_enabled'] and self.slope_detector.is_steep():
                return ('SLOPE_STALL', 'nav_failed_on_slope')
            self._count_nav_failure(p_start)
        return 'SUCCEEDED' if ok else 'FAILED'

    def _count_nav_failure(self, p_start):
        """A failed goal counts toward UNSTICK only when the robot hardly moved trying to reach it: a robot that drove
        1 m or more is not stuck, the goal was just bad (the caller leaves that goal out)."""
        p = self.pose(quiet=True)
        if p_start is not None and p is not None and math.hypot(p[0] - p_start[0], p[1] - p_start[1]) >= 1.0:
            self.nav_fail_streak = 0
            self.good_spots.append((p[0], p[1]))
            return
        self.nav_fail_streak += 1

    def _publish_slope_cmd(self, vx, wz):
        msg = Twist()
        msg.linear.x = float(vx)
        msg.angular.z = float(wz)
        self.slope_cmd_pub.publish(msg)

    def return_inside_fence(self, goal=None):
        """Drive back into the survey area with direct velocity commands (sp.fence_return_cmd: forward or reverse,
        whichever turns less) when Nav2 has carried the robot beyond the geofence. Nav2 is not used for this: its
        costmap only knows the void past the terrain edge as unknown ground. Returns True once inside."""
        self._cancel_active_nav()
        area = self.cfg['survey_area']
        p0 = self.pose(quiet=True)
        if p0 is None:
            return False
        self.store.log_event('fence_return', t=round(self.now(), 1), at=[round(p0[0], 2), round(p0[1], 2)],
                             out_m=round(sp.outside_area_m(p0, area), 2),
                             goal=None if goal is None else [round(goal[0], 2), round(goal[1], 2)])
        self.get_logger().warn(f'beyond the geofence at ({p0[0]:.2f}, {p0[1]:.2f}): driving back into the area')
        for _ in range(3):   # let any lingering Nav2 command clear before driving /cmd_vel_nav
            self._publish_slope_cmd(0.0, 0.0)
            time.sleep(0.05)
        t0 = self.now()
        prog_xy, prog_t = (p0[0], p0[1]), t0
        done = False
        try:
            while rclpy.ok() and self.now() - t0 < float(self.cfg['fence_return_max_sec']):
                self._check_safety_abort()
                p = self.pose(quiet=True)
                if p is None:
                    time.sleep(0.06)
                    continue
                vx, wz, done = sp.fence_return_cmd(p, area)
                if done:
                    break
                if math.hypot(p[0] - prog_xy[0], p[1] - prog_xy[1]) >= 0.05 or abs(wz) > 0.2:
                    prog_xy, prog_t = (p[0], p[1]), self.now()
                elif self.now() - prog_t > 4.0:
                    break   # blocked (collision monitor, wedged): let the caller choose another goal
                self._publish_slope_cmd(vx, wz)
                time.sleep(0.066)
        finally:
            for _ in range(3):
                self._publish_slope_cmd(0.0, 0.0)
                time.sleep(0.05)
        p = self.pose(quiet=True)
        if not done and p is not None:
            done = sp.inside_depth_m(p, area) >= 0.0
        self.store.log_event('fence_return_end', t=round(self.now(), 1), inside=bool(done),
                             at=None if p is None else [round(p[0], 2), round(p[1], 2)])
        return done

    def slope_descent(self, reason='slope_stall', bad_goal=None):
        """IMU-guided slow downhill descent when skid-steer turning stalls on a steep slope.

        Cancels Nav2 and drives steadily down the IMU gravity fall line (forward if nose-down,
        reverse if nose-up — never spinning in place) while steering around physical obstacles in
        /terrain_traversability/obstacle_grid until the IMU confirms flat ground.
        Returns True if flat ground was reached.
        """
        self._cancel_active_nav()
        self.slope_detector.reset_motion()
        p0 = self.pose(quiet=True)
        if p0 is None or self.imu_slope is None:
            return False
        if bad_goal is not None:
            self._mark_failed(bad_goal)
        self._mark_failed((p0[0], p0[1]))
        if reason in ('rollover_guard', 'turn_stall', 'slope_stall', 'boxed_in_on_slope', 'nav_failed_on_slope'):
            hr = float(self.cfg.get('slope_hazard_radius_m', 0.65))
            if all(math.hypot(p0[0] - hx, p0[1] - hy) > 0.35 for hx, hy, _ in self.slope_hazards):
                self.slope_hazards.append((float(p0[0]), float(p0[1]), hr))
                if len(self.slope_hazards) > 200:
                    self.slope_hazards = self.slope_hazards[-200:]
        retrace_target = self.last_flat_pose
        retrace_active, _ = sr.should_retrace_uphill(p0, retrace_target, self.imu_slope, self.cfg)
        start_tilt = float(self.slope_detector.smooth_tilt_deg)
        t0 = self.now()
        flat_since = None
        drive_sign = None
        prev_wz = 0.0
        dist_traveled = 0.0
        last_xy = (p0[0], p0[1])
        prog_xy = (p0[0], p0[1])
        prog_t = t0
        last_wedge_t = t0
        blocked_since = None
        wedge_until = 0.0
        wedge_dir = 1.0
        wedge_sign = 1
        last_hud_t = 0.0
        outcome = 'limit'

        # Brief settle so any lingering Nav2 velocity command clears before we drive /cmd_vel_nav
        for _ in range(3):
            self._publish_slope_cmd(0.0, 0.0)
            time.sleep(0.05)

        self.set_state('SLOPE_DESCENT', reason=reason, tilt_deg=round(start_tilt, 1),
                       at=[round(p0[0], 2), round(p0[1], 2)],
                       mode='retrace' if retrace_active else 'descent')
        try:
            while rclpy.ok():
                now_t = self.now()
                elapsed = now_t - t0
                p_map = self.pose(quiet=True)
                sinfo = self.imu_slope
                if p_map is None or sinfo is None:
                    time.sleep(0.06)
                    continue

                step_d = math.hypot(p_map[0] - last_xy[0], p_map[1] - last_xy[1])
                if step_d < 1.0:
                    dist_traveled += step_d
                last_xy = (p_map[0], p_map[1])
                if math.hypot(p_map[0] - prog_xy[0], p_map[1] - prog_xy[1]) >= 0.08:
                    prog_xy = (p_map[0], p_map[1])
                    prog_t = now_t

                smooth_tilt = float(self.slope_detector.smooth_tilt_deg)
                if smooth_tilt >= float(self.cfg['slope_max_drivable_deg']):
                    outcome = 'capsized'
                    break
                if smooth_tilt <= float(self.cfg['slope_flat_deg']):
                    if flat_since is None:
                        flat_since = now_t
                    elif now_t - flat_since >= float(self.cfg['slope_flat_confirm_sec']):
                        outcome = 'flat_ground'
                        break
                else:
                    flat_since = None

                if elapsed >= float(self.cfg['slope_descent_max_sec']) or \
                        dist_traveled >= float(self.cfg['slope_descent_max_dist_m']):
                    outcome = 'limit'
                    break

                obs_msg = self.obs_grid_msg
                trav_msg = self.trav_grid_msg
                obs_grid = sp.Grid.from_msg(obs_msg) if obs_msg is not None else None
                obs_frame = (obs_msg.header.frame_id if obs_msg is not None
                             else (trav_msg.header.frame_id if trav_msg is not None else self.gf))
                trav_grid = (sp.Grid.from_msg(trav_msg)
                             if (trav_msg is not None and trav_msg.header.frame_id == obs_frame) else None)
                p_obs = self.pose_in_frame(obs_frame, quiet=True) if obs_frame != self.gf else p_map
                obs_to_map = None
                if p_obs is None:
                    p_obs, obs_grid, trav_grid, obs_frame = p_map, None, None, self.gf
                elif obs_frame != self.gf:
                    try:
                        tfm_om = self.tf.lookup_transform(self.gf, obs_frame, Time())
                        obs_to_map = (tfm_om.transform.translation.x, tfm_om.transform.translation.y,
                                      yaw_of(tfm_om.transform.rotation))
                    except Exception:
                        # Fallback rigid transform inferred from p_map and p_obs
                        dyaw = sp.wrap(p_map[3] - p_obs[3])
                        c_d, s_d = math.cos(dyaw), math.sin(dyaw)
                        tx = p_map[0] - (c_d * p_obs[0] - s_d * p_obs[1])
                        ty = p_map[1] - (s_d * p_obs[0] + c_d * p_obs[1])
                        obs_to_map = (tx, ty, dyaw)
                area_arg = self.cfg['survey_area']

                self._check_safety_abort()
                if retrace_active and retrace_target is not None:
                    vx, wz, r_sign, dbg = sr.choose_retrace_cmd(
                        (p_map[0], p_map[1], p_map[3]), retrace_target[:2], sinfo,
                        obs_grid=obs_grid, cfg=self.cfg,
                        robot_obs_xy_yaw=(p_obs[0], p_obs[1], p_obs[3]))
                    if dbg.get('reached') and smooth_tilt <= float(self.cfg['slope_flat_deg']) + 3.0:
                        outcome = 'flat_ground'
                        break
                    if (dbg.get('reached')
                            or dbg.get('blocked')
                            or elapsed >= float(self.cfg.get('slope_retrace_max_sec', 12.0))
                            or (now_t - prog_t >= 3.0)):
                        # Uphill retrace stalled or hit limit: fall back cleanly to controlled downhill descent
                        retrace_active = False
                        prog_t = now_t
                        blocked_since = None
                    else:
                        drive_sign = r_sign
                if not retrace_active:
                    if now_t < wedge_until:
                        vx = wedge_sign * float(self.cfg['slope_descent_speed_min'])
                        wz = wedge_dir * 0.55
                        dbg = {'blocked': False, 'wedge_escape': True}
                    else:
                        vx, wz, drive_sign, dbg = sr.choose_descent_cmd(
                            sinfo, (p_obs[0], p_obs[1], p_obs[3]), obs_grid,
                            prev_sign=drive_sign, prev_wz=prev_wz, cfg=self.cfg,
                            survey_area=area_arg, obs_to_map=obs_to_map, terrain_grid=trav_grid)
                        if dbg.get('blocked'):
                            if blocked_since is None:
                                blocked_since = now_t
                        else:
                            blocked_since = None
                        # If wedged on a boulder edge (no physical motion for 3.5 s or all arcs blocked 2.0 s),
                        # briefly arc backward/diagonally away from the rock and re-evaluate downhill.
                        if now_t - prog_t >= 12.0:
                            outcome = 'blocked'
                            break
                        wedged = ((now_t - prog_t >= 3.5 and now_t - last_wedge_t >= 3.5)
                                  or (blocked_since is not None and now_t - blocked_since >= 2.0))
                        if wedged:
                            wedge_sign = -(drive_sign or 1)
                            wedge_dir = -wedge_dir
                            wedge_until = now_t + 1.2
                            last_wedge_t = now_t
                            blocked_since = None
                            vx = wedge_sign * float(self.cfg['slope_descent_speed_min'])
                            wz = wedge_dir * 0.55

                prev_wz = wz
                self._publish_slope_cmd(vx, wz)
                if now_t - last_hud_t >= 1.0:
                    last_hud_t = now_t
                    direction = 'forward' if vx >= 0.0 else 'reverse'
                    self.publish_markers(
                        hud_state='SLOPE_DESCENT',
                        hud_info={'reason': reason, 'tilt_deg': round(smooth_tilt, 1), 'direction': direction},
                        hud_since=t0)
                time.sleep(0.065)
        finally:
            for _ in range(5):
                self._publish_slope_cmd(0.0, 0.0)
                time.sleep(0.05)
            self.slope_detector.reset_motion()

        p_end = self.pose(quiet=True) or p0
        end_tilt = float(self.slope_detector.smooth_tilt_deg)
        self.get_logger().info(
            f'[SLOPE_DESCENT] {outcome}: tilt {start_tilt:.1f}->{end_tilt:.1f} deg, '
            f'dist={dist_traveled:.1f} m in {self.now() - t0:.1f} s, '
            f'({p0[0]:.2f},{p0[1]:.2f},{p0[2]:.2f}) -> ({p_end[0]:.2f},{p_end[1]:.2f},{p_end[2]:.2f})')
        self.store.log_event(
            'slope_descent', reason=reason, outcome=outcome,
            start_pose=[round(v, 2) for v in p0[:3]], end_pose=[round(v, 2) for v in p_end[:3]],
            start_tilt_deg=round(start_tilt, 1), end_tilt_deg=round(end_tilt, 1),
            dist_m=round(dist_traveled, 2), duration_s=round(self.now() - t0, 1))
        if outcome == 'capsized':
            self._emergency_stop()
            raise MissionAbort(f'capsized during slope descent (tilt {end_tilt:.1f} deg)')
        if outcome == 'flat_ground':
            self.nav_fail_streak = 0
            self.good_spots.append((p_end[0], p_end[1]))
            self._record_cover_pose(p_end, stationary=False)
            if self.clear_local.wait_for_service(timeout_sec=1.5):
                self._wait(self.clear_local.call_async(ClearEntireCostmap.Request()), 3.0)
            self.sleep(0.8)
            return True
        return False

    def unstick_escape(self, target_xy=None):
        """Back (or pull) ~0.35-0.45 m away from an immediate bumper obstacle using direct /cmd_vel_nav
        commands (still guarded by velocity_smoother and collision_monitor's velocity-aware FootprintApproach)
        before handing recovery back to Nav2. Returns True if the robot moved >= 0.15 m clear."""
        p0 = self.pose(quiet=True)
        if p0 is None:
            return False
        plan = sp.unstick_escape_plan(
            p0, self.grid(), area=self.cfg['survey_area'], target_xy=target_xy,
            obs_cost=self.cfg['path_max_cost'], clearance=self.cfg['clearance_m'])
        if plan is None:
            return False
        self.get_logger().info(
            f"[UNSTICK] escaping bumper lock: vx={plan['vx']:+.2f} m/s, wz={plan['wz']:+.2f} rad/s "
            f"for {plan['dist_m']:.2f} m from ({p0[0]:.2f}, {p0[1]:.2f})")
        for _ in range(3):
            self._publish_slope_cmd(0.0, 0.0)
            time.sleep(0.05)
        t0 = self.now()
        prog_xy, prog_t = (p0[0], p0[1]), t0
        area = self.cfg['survey_area']
        try:
            while rclpy.ok() and self.now() - t0 < 5.0:
                self._check_safety_abort()
                if self.cfg['slope_recovery_enabled'] and self.slope_detector.is_steep():
                    break
                p = self.pose(quiet=True)
                if p is None:
                    time.sleep(0.06)
                    continue
                if sp.inside_depth_m(p, area) < 0.15:
                    break
                if math.hypot(p[0] - p0[0], p[1] - p0[1]) >= plan['dist_m']:
                    break
                if math.hypot(p[0] - prog_xy[0], p[1] - prog_xy[1]) >= 0.04:
                    prog_xy, prog_t = (p[0], p[1]), self.now()
                elif self.now() - prog_t > 2.2:
                    break
                self._publish_slope_cmd(plan['vx'], plan['wz'])
                time.sleep(0.06)
        finally:
            for _ in range(3):
                self._publish_slope_cmd(0.0, 0.0)
                time.sleep(0.05)
        p_end = self.pose(quiet=True) or p0
        moved = math.hypot(p_end[0] - p0[0], p_end[1] - p0[1])
        self.store.log_event('unstick_escape', t=round(self.now(), 1),
                             start=[round(p0[0], 2), round(p0[1], 2)],
                             end=[round(p_end[0], 2), round(p_end[1], 2)],
                             moved_m=round(moved, 2), vx=plan['vx'], wz=plan['wz'])
        if moved >= 0.15:
            self.nav_fail_streak = 0
            if self.clear_local.wait_for_service(timeout_sec=1.5):
                self._wait(self.clear_local.call_async(ClearEntireCostmap.Request()), 3.0)
            self.sleep(0.6)
            return True
        return False

    def unstick(self):
        """After repeated Nav2 failures: if tilted steeply, descend downhill to flat ground via IMU;
        otherwise back clear of any immediate bumper obstacle and drive back (with Nav2) to a recent
        place the robot reached before. Raises MissionAbort if that fails too."""
        self._cancel_active_nav()
        self._check_safety_abort()
        p = self.pose()
        if self.cfg['slope_recovery_enabled'] and self.slope_detector.is_capsized():
            self._emergency_stop()
            raise MissionAbort('capsized before unstick')
        if self.cfg['slope_recovery_enabled'] and self.slope_detector.is_steep():
            if self.slope_descent(reason='unstick_on_slope'):
                return
        back = [s for s in reversed(self.good_spots) if math.hypot(s[0] - p[0], s[1] - p[1]) > 0.8]
        self.set_state('UNSTICK', fails=self.nav_fail_streak, at=[round(p[0], 2), round(p[1], 2)])
        escaped = self.unstick_escape(target_xy=back[0] if back else None)
        p = self.pose(quiet=True) or p
        for spot in back[:3]:
            if self.navigate(spot[0], spot[1], math.atan2(spot[1] - p[1], spot[0] - p[0]), 'unstick') == 'SUCCEEDED':
                return
        if escaped:
            return
        raise MissionAbort(f'stuck at ({p[0]:.2f}, {p[1]:.2f}): Nav2 cannot move the robot')

    def dump_costmap(self, tag):
        """Save the global costmap + robot pose (diagnostics for planning failures)."""
        try:
            g, p = self.grid(), self.pose(quiet=True)
            if g is None:
                return
            d = os.path.join(self.store.dir, 'diag')
            os.makedirs(d, exist_ok=True)
            path = os.path.join(d, f'{tag}_{self.now():.0f}.npz')
            np.savez_compressed(path, cost=g.data, origin=[g.origin_x, g.origin_y], res=g.resolution,
                                pose=p if p else [])
            self.store.log_event('costmap_dump', tag=tag, file=path)
        except Exception as e:
            self.get_logger().warn(f'costmap dump failed: {e}')

    def clear_costmaps(self, include_global=False):
        """Clear local costmap (and only optionally global as a true last resort so frontiers survive)."""
        trav_cli = self.clear_trav_global if include_global else self.clear_trav_local
        if trav_cli.wait_for_service(timeout_sec=1.0):
            self._wait(trav_cli.call_async(Empty.Request()), 3.0)
        clients = (self.clear_local, self.clear_global) if include_global else (self.clear_local,)
        for cli in clients:
            if cli.wait_for_service(timeout_sec=2.0):
                self._wait(cli.call_async(ClearEntireCostmap.Request()), 5.0)
        self.sleep(2.0)   # let the sensors repopulate around the robot

    def reset_triangulation(self):
        with self.lock:
            self.reset_time = self.now() + 0.2
            self.status = None
            self.ray_origins = []
        self.reset_pub.publish(String(data='reset'))
        self.sleep(0.3)

    # ======================================================================================= mission
    def run(self):
        try:
            self._run()
        except MissionAbort as e:
            self.mission_active = False
            self._cancel_active_nav()
            self._emergency_stop()
            self.get_logger().error(f'mission aborted: {e}')
            try:
                self.finish_pending_photos(try_visit=False)   # located frogs are kept, by ear only
            except Exception as e2:
                self.get_logger().warn(f'pending photos not recorded: {e2!r}')
            self.store.set_mission(result=f'aborted: {e}')
            try:
                self.set_state('DONE', result=f'aborted: {e}')
            except Exception:
                pass
        except Exception as e:  # keep the record even on a bug (ignore rclpy teardown on Ctrl-C)
            self.mission_active = False
            if not rclpy.ok():
                return
            self.get_logger().error(f'mission crashed: {e!r}')
            self.store.set_mission(result=f'crashed: {e!r}')
            raise

    def return_home_staged(self):
        """Drive back to `self.home` in rolling-window stages (handles distances >> global_costmap size)."""
        self.set_state('HOME')
        self.listening_for_new_calls = False
        tol = float(self.cfg.get('home_tolerance_m', 1.2))
        max_stages = int(self.cfg.get('home_max_stages', 20))
        home_failed = []
        global_cleared = False
        for stage in range(max_stages):
            if not rclpy.ok():
                break
            self._check_safety_abort()
            p = self.pose(quiet=True)
            if p is None:
                break
            d_home = math.hypot(self.home[0] - p[0], self.home[1] - p[1])
            if d_home <= tol:
                return True, round(d_home, 2)
            breadcrumbs = list(self.good_spots) + [
                s for s in self.listened
                if all(math.hypot(s[0] - g[0], s[1] - g[1]) > 0.5 for g in self.good_spots)
            ]
            cands = sp.next_home_waypoints(
                (p[0], p[1]), (self.home[0], self.home[1]), breadcrumbs, self.grid(), self.cfg,
                failed=home_failed)
            self.plan_rejects = {}
            goal, _ = self.best_reachable(cands, max_checks=14, first_reachable=True)
            if goal is None:
                self.clear_costmaps(include_global=False)
                cands = sp.next_home_waypoints(
                    (p[0], p[1]), (self.home[0], self.home[1]), breadcrumbs, self.grid(), self.cfg,
                    failed=home_failed)
                goal, _ = self.best_reachable(cands, max_checks=14, first_reachable=True)
            if goal is None and not global_cleared:
                # obstacle marks the global costmap keeps from far away (vegetation seen at 4-5 m, misregistered
                # ground) can wall off the way back; forget them once (real obstacles are re-marked within 5 m)
                self.dump_costmap('home_stuck')
                self.store.log_event('home_stuck', t=round(self.now(), 1), at=[round(p[0], 2), round(p[1], 2)],
                                     candidates=len(cands), why=self.plan_rejects)
                global_cleared = True
                home_failed.clear()
                self.clear_costmaps(include_global=True)
                self.sleep(2.0)
                cands = sp.next_home_waypoints(
                    (p[0], p[1]), (self.home[0], self.home[1]), breadcrumbs, self.grid(), self.cfg,
                    failed=home_failed)
                goal, _ = self.best_reachable(cands, max_checks=14, first_reachable=True)
            if goal is None:
                self.store.log_event('home_failed', t=round(self.now(), 1), at=[round(p[0], 2), round(p[1], 2)],
                                     why=self.plan_rejects)
                break
            is_final = math.hypot(goal[0] - self.home[0], goal[1] - self.home[1]) <= tol
            yaw = self.home[3] if is_final else math.atan2(goal[1] - p[1], goal[0] - p[0])
            home_start = (p[0], p[1])
            res = self.navigate(goal[0], goal[1], yaw, 'home' if is_final else f'home stage {stage + 1}')
            if res != 'SUCCEEDED':
                home_failed.append(goal)
                if self.nav_fail_streak >= 3:
                    self.unstick_escape(target_xy=(self.home[0], self.home[1]))
            elif not is_final:
                home_failed.append(home_start)
        p = self.pose(quiet=True)
        final_d = math.hypot(self.home[0] - p[0], self.home[1] - p[1]) if p is not None else float('inf')
        return (final_d <= tol), (round(final_d, 2) if math.isfinite(final_d) else None)

    def _run(self):
        self.set_state('WAIT_FOR_NAV2')
        while rclpy.ok() and (not self._clock_ready()
                              or self.pose(quiet=True) is None or self.grid_msg is None
                              or not self.nav.wait_for_server(timeout_sec=1.0)
                              or not self.planner.wait_for_server(timeout_sec=1.0)):
            time.sleep(0.5)
        # Nav2 accepts goals only once bt_navigator is active; a successful plan proves the planner is up
        cli = self.create_client(GetState, '/bt_navigator/get_state', callback_group=self.cb)
        while rclpy.ok():
            if cli.wait_for_service(timeout_sec=1.0):
                r = self._wait(cli.call_async(GetState.Request()), 5.0)
                if r is not None and r.current_state.label == 'active':
                    break
            time.sleep(1.0)
        p = self.pose()
        wait_plan_end = self.now() + 12.0
        while rclpy.ok() and self.now() < wait_plan_end and \
                self.plan_length(p[0] + 0.5 * math.cos(p[3]), p[1] + 0.5 * math.sin(p[3])) is None:
            if self.cfg['slope_recovery_enabled'] and self.slope_detector.is_steep():
                break
            self.sleep(2.0)
        self.t_start = self.now()
        self.home = self.pose()
        now_t = self.now()
        for s_name in ('imu', 'costmap', 'traversability', 'tf'):
            self.safety.record_sensor(s_name, now_t)
        self.mission_active = True
        self.good_spots.append((self.home[0], self.home[1]))
        self.cov = sp.CoverageMap(self.cfg['survey_area'], float(self.cfg['coverage_res_m']))
        self.store.set_mission(start_pose=[round(v, 3) for v in self.home], result='running')
        area = self.cfg['survey_area']
        self.set_state('START', home=[round(v, 2) for v in self.home[:2]],
                       area_m2=round((area[1] - area[0]) * (area[3] - area[2])))

        self.listen_stop()
        while rclpy.ok() and self.time_left() > 0:
            self._check_safety_abort()
            if self.pending_call is not None:
                self.hunt()
                continue
            if not self.explore_step():
                break
        self.update_coverage(self.grid())
        drivable_m2, heard_m2 = self.cov.stats()
        left_m2 = drivable_m2 - heard_m2
        if self.time_left() <= 0:
            result = 'time limit'
        elif left_m2 >= 1.0:
            result = f'area covered ({left_m2:.0f} m2 of drivable ground seen but not reachable)'
        else:
            result = 'area covered'
        self.finish_pending_photos(try_visit=self.time_left() > 0)
        if self.leads.leads:
            result = f'{result} ({len(self.leads.leads)} frogs heard but not located)'
        self._cancel_active_nav()
        returned_home, home_dist_m = None, None
        if self.cfg['return_home']:
            returned_home, home_dist_m = self.return_home_staged()
            if not returned_home and home_dist_m is not None:
                result = f'{result} (return home failed, {home_dist_m:.1f} m from home)'
        self.mission_active = False
        self.store.set_mission(result=result, duration_s=round(self.now() - self.t_start, 1),
                               frogs_found=len(self.store.frogs), listening_stops=len(self.listened),
                               drivable_m2=round(drivable_m2), heard_m2=round(heard_m2),
                               heard_pct=round(self.cov.heard_pct(), 1),
                               returned_home=returned_home, home_dist_m=home_dist_m)
        self.set_state('DONE', result=result)

    # ------------------------------------------------------------------------------------- explore
    def listen_stop(self):
        """Stand and listen for listen_stop_sec (standing bearings are the only ones that give positions)."""
        p = self.pose()
        self.set_state('LISTEN', at=[round(p[0], 1), round(p[1], 1)])
        self.listening_for_new_calls = True
        heard = not self.sleep(self.cfg['listen_stop_sec'], abort_on_call=True)
        if not heard:
            self._check_passive_trigger()
            heard = self.pending_call is not None
        if not heard:
            self._record_cover_pose(p, stationary=True)
            self.publish_markers()

    def listen_worthwhile(self, p, min_m2):
        """True when at least min_m2 of the ground within cover_radius_m of p is not known blocked and has not been
        heard yet (unseen ground counts: it may be drivable), so standing and listening at p adds to the survey."""
        if self.cov is None or p is None:
            return True
        self.update_coverage(self.grid())
        return self.cov.unheard_area_near((p[0], p[1]), self.cfg['cover_radius_m']) >= float(min_m2)

    def update_coverage(self, grid):
        """Fold the costmap and the places listened from since the last call into self.cov."""
        if self.cov is None:
            return
        if grid is not None:
            self.cov.update(grid, int(self.cfg['lethal_cost']))
        n_st, n_mv = self._cov_seen
        for xy in self.listened[n_st:]:
            self.cov.mark_heard(xy, self.cfg['cover_radius_m'])
        for xy in self.moving_listened[n_mv:]:
            self.cov.mark_heard(xy, self.cfg['moving_cover_radius_m'])
        self._cov_seen = (len(self.listened), len(self.moving_listened))

    def exploration_goals(self, p, grid, failed):
        """Frontiers that can still add to the survey and goals that bring drivable ground not heard yet into earshot,
        best first: [(x, y, kind)] with kind 'frontier' or 'coverage'."""
        now = self.now()
        cands = []
        if grid is not None:
            fr = sp.frontier_candidates((p[0], p[1]), p[3], self.cfg['survey_area'], grid, failed, self.cfg,
                                        weak_rays=self._weak_rays(), coverage=self.cov,
                                        useful_radius=self.cfg['cover_radius_m'], known=self.known,
                                        prev_goal=self._explore_goal,
                                        attractors=[e['pos'][:2] for e in self.pending_photos],
                                        stall_tracker=self.frontier_stalls, now=now)
            cands += [(score, xy, 'frontier') for score, xy, _ in fr]
        cv = sp.coverage_goals((p[0], p[1]), p[3], self.cov, grid, now, self.cfg, known=self.known,
                               breadcrumbs=self.good_spots)
        fr_r = float(self.cfg['failed_radius_m'])
        cands += [(score, xy, 'coverage') for score, xy, _ in cv
                  if all(math.hypot(xy[0] - f[0], xy[1] - f[1]) >= fr_r for f in failed)]
        cands.sort(key=lambda c: c[0])
        return [(xy[0], xy[1], kind) for _, xy, kind in cands]

    def _goal_failed(self, goal, kind):
        """Nav2 could not plan to or reach `goal`: leave that ground out for a while (sp.FailureBook backoff)."""
        cool = self._mark_failed(goal)
        if kind == 'coverage' and self.cov is not None:
            self.cov.mark_unreachable(goal, self.cfg['coverage_fail_radius_m'], self.now() + cool)

    def boxed_in(self, p, grid):
        """True when no plan reaches even free ground 1.2-2.2 m around the robot: the costmap has closed in on it
        (that, not a far goal Nav2 cannot reach, is what RECOVER and UNSTICK are for)."""
        if grid is None:
            return False
        pts = []
        for r in (1.2, 2.2):
            for k in range(8):
                a = p[3] + 2 * math.pi * k / 8
                x, y = p[0] + r * math.cos(a), p[1] + r * math.sin(a)
                if grid.is_free(x, y, self.cfg['clearance_m'], self.cfg['lethal_cost'], allow_unknown=False):
                    pts.append((x, y))
        if not pts:
            return True
        pts.sort(key=lambda c: abs(sp.wrap(math.atan2(c[1] - p[1], c[0] - p[0]) - p[3])))
        return all(self.plan_length(c[0], c[1]) is None for c in pts[:4])

    def explore_step(self):
        """Drive over the drivable ground of the survey area (frontiers + coverage goals, listening all the time).
        Returns False when every drivable patch the robot can reach has been heard."""
        self._check_safety_abort()
        if self.nav_fail_streak >= 3:
            self.unstick()
        p = self.pose()
        grid = self.grid()
        self.listening_for_new_calls = True

        # A frog heard nearby but not located is worth a short detour before driving on
        near_leads = self.leads.due((p[0], p[1]), self.now(), max_dist=self.cfg['lead_detour_m'])
        if near_leads:
            self.revisit_lead(near_leads[0])
            return True
        # A located frog whose photo had to wait: go now if a viewpoint has become reachable
        if self.try_pending_photos(p):
            return True

        self.update_coverage(grid)
        failed = self._active_failed()
        cands = self.exploration_goals(p, grid, failed)
        resume_goal = self._resume_goal
        resumed_active = False
        if resume_goal is not None:   # back from a listening stop: drive on to the same frontier
            res_r = float(self.cfg['frontier_resume_radius_m'])
            cands = sp.resume_first(cands, (p[0], p[1]), resume_goal,
                                    res_r, float(self.cfg['frontier_switch_ratio']))
            self._resume_goal = None
            resumed_active = bool(cands and cands[0][2] == 'frontier'
                                  and math.hypot(cands[0][0] - resume_goal[0], cands[0][1] - resume_goal[1]) <= res_r)
        if not cands:
            now = self.now()
            if (self.failures.retryable(now) or self.cov.any_unreachable(now)
                    or self.frontier_stalls.retryable(now)) and \
                    self.cooldown_resets < int(self.cfg.get('max_cooldown_resets', 2)):
                # what is left was unreachable a while ago: the costmap may have changed since, try it once more
                # (places that failed failed_max_attempts times stay dropped)
                self.cooldown_resets += 1
                self.failures.reset()
                self.cov.clear_unreachable()
                self.frontier_stalls.reset()
                self.get_logger().warn(f'only ground Nav2 could not reach is left: trying it again '
                                       f'({self.cooldown_resets}/{self.cfg["max_cooldown_resets"]})')
                self.clear_costmaps(include_global=False)
                return True
            self._cancel_active_nav()
            # the area is covered; go back to every frog that was heard but not located before saying so
            leads = self.leads.due((p[0], p[1]), float('inf'))
            if leads:
                self.revisit_lead(leads[0])
                return True
            return False

        now_pick = self.now()
        committed = resume_goal if resumed_active else self._explore_goal
        extra_fn = (lambda c, rank: sp.explore_goal_extra_cost(
            c, rank, committed, (p[0], p[1]), self.cfg,
            resumed=resumed_active, stall_tracker=self.frontier_stalls, now=now_pick))
        goal, L = self.best_reachable(cands, extra_cost=extra_fn, fast_accept=True)
        if goal is None:
            self._explore_goal = None
            self._resume_goal = None
            self._cancel_active_nav()
            if self.cfg['slope_recovery_enabled'] and self.slope_detector.is_steep():
                if self.slope_descent(reason='boxed_in_on_slope'):
                    return True
            if self.boxed_in(p, grid):
                self.dump_costmap('boxed_in')
                self.set_state('RECOVER', reason='costmap closed in around the robot', candidates=len(cands))
                self.clear_costmaps(include_global=False)
                if self.boxed_in(self.pose(), self.grid()) and len(self.good_spots) > 1:
                    try:
                        self.unstick()
                    except MissionAbort:
                        self.clear_costmaps(include_global=True)
                return True
            # the robot can move: these goals cannot be reached from here; the next ones get their turn
            tried = cands[:int(self.cfg['plan_check_max'])]
            for c in tried:
                self._goal_failed(c[:2], c[2])
            self.store.log_event('goals_unreachable', t=round(self.now(), 1),
                                 goals=[[round(c[0], 2), round(c[1], 2), c[2]] for c in tried], why=self.plan_rejects)
            self.plan_rejects = {}
            return True

        kind = goal[2]
        mapped_before = self.cov.known_area_m2()
        heard_before = self.cov.heard_area_m2()
        start_xy = (p[0], p[1])
        self.set_state('EXPLORE', mode=kind, goal=[round(goal[0], 1), round(goal[1], 1)], path_m=round(L, 1),
                       heard_pct=round(self.cov.heard_pct()))
        yaw = math.atan2(goal[1] - p[1], goal[0] - p[0])
        self._explore_goal = (goal[0], goal[1]) if kind == 'frontier' else None
        res = self.navigate(goal[0], goal[1], yaw, kind, abort_on_call=True,
                            handoff_frontier=(kind == 'frontier'), periodic_listen=True)
        if res == 'CALL':
            return True
        if res == 'LISTEN':   # it has been driving for a while: stand and listen (the only bearings good for positions)
            self.listen_stop()
            if kind == 'frontier':
                if self.pending_call is not None:
                    self._resume_goal = (goal[0], goal[1])
                    return True
                self.update_coverage(self.grid())
                p_end = self.pose(quiet=True) or p
                _, cooled = self.frontier_stalls.record_attempt(
                    goal[:2], start_xy, (p_end[0], p_end[1]), res,
                    self.cov.known_area_m2() - mapped_before, self.cov.heard_area_m2() - heard_before, self.now())
                if cooled:
                    self._explore_goal = None
                    self._resume_goal = None
                else:
                    self._resume_goal = (goal[0], goal[1])
            return True
        if kind == 'frontier' and res in ('HANDOFF', 'SUCCEEDED') and self.frontier_unseeable(goal):
            # at the frontier and the ground past it is still unseen (a hollow, the far side of a bush, the edge
            # of the terrain): the sensors will not see more from here, so listen here once; that hears the ground
            # around it and the frontier stops being worth another trip
            self._cancel_active_nav()
            self.listen_stop()
            if self.pending_call is not None:
                return True
            self.update_coverage(self.grid())
            p_end = self.pose(quiet=True) or p
            _, cooled = self.frontier_stalls.record_attempt(
                goal[:2], start_xy, (p_end[0], p_end[1]), res,
                self.cov.known_area_m2() - mapped_before, self.cov.heard_area_m2() - heard_before, self.now())
            if cooled:
                self._explore_goal = None
            return True
        if kind == 'frontier':
            self.update_coverage(self.grid())
            p_end = self.pose(quiet=True) or p
            _, cooled = self.frontier_stalls.record_attempt(
                goal[:2], start_xy, (p_end[0], p_end[1]), res,
                self.cov.known_area_m2() - mapped_before, self.cov.heard_area_m2() - heard_before, self.now())
            if cooled:
                self._explore_goal = None
        if res == 'HANDOFF':
            return True
        if res == 'SUCCEEDED':
            if kind == 'frontier':
                self._record_cover_pose(self.pose(quiet=True), stationary=False)
            else:
                self.listen_stop()
        else:
            self._explore_goal = None
            self._resume_goal = None
            self._goal_failed(goal[:2], kind)
            self.store.log_event('goal_failed', mode=kind, goal=[round(goal[0], 2), round(goal[1], 2)], result=res)
        return True

    def frontier_unseeable(self, goal):
        """The robot is at (or handing off from) the frontier `goal` and there is still unseen ground right next to it
        that a listening stop here would hear."""
        q = self.pose(quiet=True)
        if q is None or math.hypot(goal[0] - q[0], goal[1] - q[1]) > float(self.cfg['frontier_handoff_m']) + 0.5:
            return False
        if not sp.frontier_still_unknown((goal[0], goal[1]), self.grid(), 1.2):
            return False
        return self.listen_worthwhile(q, self.cfg['frontier_min_unheard_m2'])

    def revisit_lead(self, lead):
        """Go and listen near a frog that was heard but not located. A call from it starts a normal hunt."""
        p = self.pose()
        goal, L = self.best_reachable(self.leads.listening_places(lead, (p[0], p[1]), self.grid(), self.cfg, self.known))
        self.set_state('REVISIT', lead=lead['id'], attempt=lead['attempts'] + 1,
                       pos=[round(v, 1) for v in lead['pos']], goal=None if goal is None else [round(v, 1) for v in goal])
        lead['t'] = -float('inf')       # its calls may start a hunt now
        self.suppressed = [(u, o, b) for u, o, b in self.suppressed if abs(sp.wrap(
            b - math.atan2(lead['pos'][1] - o[1], lead['pos'][0] - o[0]))) > math.radians(25)]
        self.listening_for_new_calls = True
        if goal is not None:
            yaw = math.atan2(lead['pos'][1] - goal[1], lead['pos'][0] - goal[0])
            if self.navigate(goal[0], goal[1], yaw, lead['id'], abort_on_call=True,
                             periodic_listen=False) == 'CALL':
                return
            self.sleep(self.cfg['lead_listen_sec'], abort_on_call=True)
            self._since_listen_m = 0.0
            if self.pending_call is None:
                self._check_passive_trigger()
            if self.pending_call is not None:
                return
        lead['attempts'] += 1
        lead['t'] = self.now()
        lead['reason'] = 'no reachable listening place' if goal is None else 'silent on revisit'
        self.store.set_unresolved(self.leads.records())

    # ---------------------------------------------------------------------------------------- hunt
    def _take_inbox(self):
        with self.lock:
            obs, self.obs_inbox = self.obs_inbox, []
        return obs

    def _find_anchor(self, rough):
        """The call that started the hunt was heard while driving (or blended with another): stand still until the same
        frog is heard cleanly. Returns (anchor, every clean bearing heard meanwhile)."""
        t0 = self.now()
        heard, t_end = [], t0 + float(self.cfg['anchor_wait_sec'])
        while rclpy.ok() and self.now() < t_end:
            self._check_safety_abort()
            heard += self._take_inbox()
            anchor = ah.pick_anchor(heard, rough, self.cfg)
            if anchor is not None and self.now() - t0 >= float(self.cfg['anchor_listen_sec']):
                return anchor, heard     # not the first call that fits: another frog's may come before the right one's
            time.sleep(0.1)
        return None, heard

    def _hunt_seed(self, anchor, heard):
        """Bearings that may help this hunt: banked ones from the last minutes within 15 m, plus `heard`."""
        seed, seen = [], set()
        for r in self._usable_passive() + list(heard):
            if math.hypot(float(r[1][0]) - float(anchor[1][0]), float(r[1][1]) - float(anchor[1][1])) <= 15.0 \
                    and round(r[0], 3) not in seen:
                seen.add(round(r[0], 3))
                seed.append(r)
        return seed

    def hunt(self):
        """Locate the one frog whose call is pending (acoustic_hunt.HuntTracker decides; this drives)."""
        self._cancel_active_nav()
        t_call, bearing, origin, call, clean = self.pending_call
        self.listening_for_new_calls = False
        self.reset_triangulation()   # localizer's own estimate (RViz only) starts fresh too
        t0 = self.now()
        self._take_inbox()
        self.collecting = True
        self.set_state('HUNT', bearing_deg=round(math.degrees(bearing)), heard_at=[round(float(v), 1) for v in origin])
        anchor, heard = (call, []) if clean else self._find_anchor(call)
        if anchor is None:
            self._end_hunt(None, 'call not heard again after stopping', t0, call, heard)
            return
        tracker = ah.HuntTracker(anchor, self.cfg, self.now(), known=self.known, seed=self._hunt_seed(anchor, heard))
        p = self.pose()
        tracker.at_place((p[0], p[1]), self.now())
        plan_fail, step_failed, shown, outcome = 0, [], -1, 'stopped'
        while rclpy.ok():
            self._check_safety_abort()
            for o in self._take_inbox():
                tracker.add(o)
            action, why = tracker.decide(self.now())
            if len(tracker.obs) != shown:
                shown = len(tracker.obs)
                self.show_hunt(tracker.obs, tracker.triangulate(), (anchor[1], anchor[2]))
            if action == 'end':
                outcome = why
                break
            if action == 'listen':
                time.sleep(0.2)
                continue
            p = self.pose()
            grid = self.grid()
            cands = tracker.step_candidates((p[0], p[1]), grid, avoid=step_failed)
            if not cands:   # nothing seen-free around: allow unseen ground
                cands = tracker.step_candidates((p[0], p[1]), grid, allow_unknown=True, avoid=step_failed)
            goal, L = self.best_reachable([c for _, c in cands], extra_cost=lambda c, rank: 0.5 * rank)
            tracker.steps += 1
            tri, est = tracker.triangulate(), tracker.estimate_xy()
            info = {'step': tracker.steps, 'why': why, 'obs': len(tracker.obs), 'est': [round(v, 2) for v in est]}
            if tri:
                info.update(inliers=tri['inliers'], places=tri['n_origins'], parallax_deg=tri['parallax_deg'],
                            unc_m=tri['uncertainty_m'], level_db=tri['source_level_db'])
            self.set_state('HUNT', **info)
            if goal is None:
                plan_fail += 1
                if plan_fail >= 3:
                    outcome = tracker.finish('no reachable step')
                    break
                self.sleep(2.0)     # the costmap may still be filling in
                tracker.at_place((p[0], p[1]), self.now())
                continue
            yaw = math.atan2(est[1] - goal[1], est[0] - goal[0])
            if self.navigate(goal[0], goal[1], yaw, f'baseline step {tracker.steps}') != 'SUCCEEDED':
                step_failed.append(goal)    # Nav2 could not get there: never pick that spot again
                if self.nav_fail_streak >= 3:
                    outcome = tracker.finish('robot stuck')
                    break
            p = self.pose()
            tracker.at_place((p[0], p[1]), self.now())
        self._end_hunt(tracker, outcome, t0, anchor, heard)

    def _end_hunt(self, tracker, outcome, t0, anchor, heard):
        """Log the hunt, photograph a converged fix, and remember an unresolved frog as a lead."""
        self.collecting = False
        tri = None if tracker is None else tracker.triangulate()
        obs = list(heard) if tracker is None else tracker.obs
        leftover = obs if tracker is None else tracker.leftover()
        with self.lock:   # bearings this hunt did not use are other frogs': keep them for the next hunt
            have = {round(r[0], 3) for r in self.passive_obs}
            self.passive_obs = sorted(self.passive_obs + [o for o in leftover if round(o[0], 3) not in have],
                                      key=lambda o: o[0])[-400:]
        steps = 0 if tracker is None else tracker.steps
        self.store.log_event('hunt_end', t=round(self.now(), 1), outcome=outcome, steps=steps,
                             tri=None if tri is None else {k: v for k, v in tri.items() if k != 'inlier_mask'},
                             duration_s=round(self.now() - t0, 1),
                             places=[] if tracker is None else [[round(v, 2) for v in q] for q in tracker.places],
                             anchor=[round(anchor[0], 2), [round(float(v), 3) for v in anchor[1]],
                                     [round(float(v), 4) for v in anchor[2]], round(float(anchor[3]), 1)],
                             obs=[[round(o[0], 2)] + [round(float(v), 3) for v in o[1]] +
                                  [round(float(v), 4) for v in o[2]] + [round(float(o[3]), 1)] for o in obs])
        self.pending_call = None
        self.recent_doa = []
        status = None
        if outcome.startswith('converged') and tri is not None:
            status, why = self.visit_and_photograph(tracker, steps, self.now() - t0)
            tri = tracker.triangulate() or tri
            if status == 'rejected':
                outcome = f'rejected ({why})'
                if why in ('photo_contradicts_open_ground', 'unseen_and_not_heard_at_the_viewpoint'):
                    self.rejected_fixes.append(tuple(tri['pos']))
            elif status == 'deferred':
                outcome = f'located, photo deferred ({why})'
        located = status in ('recorded', 'deferred')
        if tracker is not None:
            self.listened += ah.coverage_places(tracker.places, located)
        if status == 'recorded':
            self.leads.resolve_near(self.store.frogs[-1]['pos'], self.cfg['known_frog_radius_m'])
        elif status == 'deferred':
            self.leads.resolve_near(tri['pos'], self.cfg['known_frog_radius_m'])
            self.set_state('HUNT_END', outcome=outcome)
        else:
            self._not_located(anchor, tracker, tri, outcome)
        self.store.set_unresolved(self.leads.records())
        self.publish_markers(estimate=None, rays=None, anchor=None)   # RViz: this hunt is over
        self.listening_for_new_calls = True

    def _not_located(self, anchor, tracker, tri, outcome):
        """The hunt (or a photo visit) did not record its frog: stop reacting to that bearing for a while and remember
        the frog as a lead to come back to."""
        a_o = (float(anchor[1][0]), float(anchor[1][1]))
        a_b = math.atan2(float(anchor[2][1]), float(anchor[2][0]))
        self.suppressed.append((self.now() + self.cfg['suppress_bearing_sec'], a_o, a_b))
        if outcome != 'already recorded frog':
            if tracker is None:
                r = min(max(sp.implied_range_m(anchor[3], self.cfg), 2.0), self.cfg['nominal_range_max_m'])
                est, spread = (a_o[0] + r * math.cos(a_b), a_o[1] + r * math.sin(a_b)), 0.4 * r
            else:
                est, spread = tracker.estimate_xy(), 3.0 if tri is None else tri['uncertainty_m']
            ld = self.leads.note(anchor, est, spread, self.now(), outcome)
            self.store.log_event('lead', t=round(self.now(), 1), id=ld['id'], attempts=ld['attempts'],
                                 pos=[round(v, 2) for v in ld['pos']], spread_m=round(ld['spread_m'], 2), why=outcome)
        self.set_state('HUNT_END', outcome=outcome)

    # -------------------------------------------------------------------------------- vantage/photo
    def visit_and_photograph(self, tracker, steps, hunt_s):
        """Drive to a viewpoint within photo_max_range_m, listen there, photograph, record.
        Returns ('recorded' | 'rejected' | 'deferred', why). 'deferred': no viewpoint is reachable yet; the frog is
        kept in self.pending_photos (and masked like a recorded one) until one is."""
        vantage, vantage_los = self.reach_viewpoint(tracker)
        if vantage is None:
            self.defer_photo(tracker, steps, hunt_s)
            return 'deferred', f'no reachable viewpoint within {self.cfg["photo_max_range_m"]:.1f} m yet'
        return self.photograph_and_record(tracker, vantage, vantage_los, steps, hunt_s)

    def reach_viewpoint(self, tracker, approach=True):
        """Drive to a camera viewpoint around the fix, never farther than photo_max_range_m from it. While nothing
        around the frog is mapped (or nothing mapped is reachable) drive to the reachable seen-free spot nearest to it
        (approach_points, at most approach_moves times) so the sensors map its surroundings.
        Returns (vantage description, line of sight on the costmap) or (None, False)."""
        est = tracker.triangulate()['pos']
        p = self.pose()
        kind = sp.classify_frog_height(est[2], self.ground_z(est[0], est[1]), p[2], self.cfg['elevated_threshold_m'])
        self.set_state('VANTAGE', est=[round(v, 2) for v in est], height=kind)
        v_max_cost = int(self.cfg.get('vantage_max_cost', self.cfg['lethal_cost']))
        max_r = float(self.cfg['photo_max_range_m'])
        failed_v, moves = [], 0
        for attempt in range(6):
            self._check_safety_abort()
            p = self.pose()
            grid = self.grid()
            kind = sp.classify_frog_height(est[2], self.ground_z(est[0], est[1]), p[2], self.cfg['elevated_threshold_m'])
            # where the robot stands may already be a viewpoint (after an approach move)
            d_here = math.hypot(est[0] - p[0], est[1] - p[1])
            los_here = kind == 'elevated' or grid is None or not grid.line_blocked(
                (p[0], p[1]), (est[0], est[1]), int(self.cfg.get('los_cost', self.cfg['lethal_cost'])),
                skip_start=self.cfg['clearance_m'], skip_end=self.cfg['los_skip_end_m'])
            if attempt > 0 and self.cfg['keepout_m'] <= d_here <= max_r and los_here:
                return 'reached', True
            cands = sp.vantage_candidates(est, (p[0], p[1]), kind, grid, self.cfg,
                                          allow_unknown=False, known=self.known, max_cost=v_max_cost)
            cands = [c for c in cands if all(math.hypot(c[1][0] - f[0], c[1][1] - f[1]) > 0.5 for f in failed_v)]
            if cands:
                pts = [(v[0], v[1], v[2], los, r) for _, v, r, los in cands]
                goal, L = self.best_reachable(
                    pts, extra_cost=lambda c, rank: 0.0 if c[3] else self.cfg['no_los_penalty'], max_checks=6)
                if goal is not None:
                    self.set_state('VANTAGE', attempt=attempt + 1, goal=[round(goal[0], 2), round(goal[1], 2)],
                                   line_of_sight=goal[3], path_m=round(L, 1))
                    label = f'viewpoint {attempt + 1}' + ('' if goal[3] else ' (no line of sight)')   # RViz only
                    if self.navigate(goal[0], goal[1], goal[2], label) == 'SUCCEEDED':
                        return 'reached' + ('' if goal[3] else ' (no clear line of sight on costmap)'), bool(goal[3])
                    failed_v.append(goal)
                    continue
            if not approach or moves >= int(self.cfg['approach_moves']):
                break
            moves += 1
            app = [a for a in sp.approach_points(est[:2], (p[0], p[1]), grid, self.cfg, known=self.known)
                   if math.hypot(a[0] - p[0], a[1] - p[1]) > 1.0
                   and math.hypot(a[0] - est[0], a[1] - est[1]) < d_here - 0.5]
            goal, L = self.best_reachable(
                app, extra_cost=lambda c, rank: 1.5 * math.hypot(c[0] - est[0], c[1] - est[1]), max_checks=8)
            if goal is None:
                break
            self.set_state('VANTAGE', step='approach', goal=[round(goal[0], 2), round(goal[1], 2)],
                           path_m=round(L, 1))
            self.navigate(goal[0], goal[1], math.atan2(est[1] - goal[1], est[0] - goal[0]), 'approach')
            self.sleep(1.5)     # let the costmap fill in around the frog
        self.dump_costmap('vantage_unreachable')
        return None, False

    def defer_photo(self, tracker, steps, hunt_s, entry=None):
        """Keep a located frog for a later photo. It is masked like a recorded frog (its calls start no hunt) and pulls
        exploration toward it; try_pending_photos takes the photo once a viewpoint is reachable."""
        p = self.pose(quiet=True)
        pose_xy = (p[0], p[1]) if p is not None else None
        entry = self.pending_book.defer(tracker, steps, hunt_s, self.now(), pose_xy, self.known, entry=entry)
        self.store.log_event('photo_deferred', t=round(self.now(), 1), pos=[round(v, 2) for v in entry['pos']],
                             attempts=entry['attempts'])
        self.publish_markers()

    def _release_pending(self, entry):
        """Take a pending frog out of self.known (so its calls reach the viewpoint listening) and out of the list."""
        self.pending_book.release(entry, self.known)

    def visit_pending(self, entry, approach=True):
        """Try to photograph a pending frog now. Returns True when it was recorded or rejected (no longer pending)."""
        self.pending_book.unmask(entry, self.known)
        finalized = False
        try:
            tracker = entry['tracker']
            vantage, los = self.reach_viewpoint(tracker, approach=approach)
            if vantage is None:
                self.defer_photo(tracker, entry['steps'], entry['hunt_s'], entry=entry)
                finalized = True
                return False
            self.pending_book.release(entry, self.known)
            status, why = self.photograph_and_record(tracker, vantage, los, entry['steps'], entry['hunt_s'])
            finalized = True
            if status == 'recorded':
                self.leads.resolve_near(self.store.frogs[-1]['pos'], self.cfg['known_frog_radius_m'])
            else:
                tri = tracker.triangulate()
                if why in ('photo_contradicts_open_ground', 'unseen_and_not_heard_at_the_viewpoint'):
                    self.rejected_fixes.append(tuple(tri['pos']))
                self._not_located(tracker.anchor, tracker, tri, f'rejected ({why})')
            self.store.set_unresolved(self.leads.records())
            return True
        finally:
            if not finalized:
                self.pending_book.ensure_masked(entry, self.known)

    def try_pending_photos(self, p):
        """While exploring: photograph a pending frog as soon as a viewpoint within range is reachable by a path of at
        most pending_photo_detour_m. Checked again after pending_photo_check_sec or 3 m of driving."""
        now = self.now()
        grid = self.grid()
        v_max_cost = int(self.cfg.get('vantage_max_cost', self.cfg['lethal_cost']))
        for entry in list(self.pending_photos):
            moved = math.hypot(p[0] - entry['xy_try'][0], p[1] - entry['xy_try'][1])
            if now - entry['t_try'] < float(self.cfg['pending_photo_check_sec']) and moved < 3.0:
                continue
            entry['t_try'], entry['xy_try'] = now, (p[0], p[1])
            est = entry['pos']
            kind = sp.classify_frog_height(est[2], self.ground_z(est[0], est[1]), p[2], self.cfg['elevated_threshold_m'])
            others = [k for k in self.known if k is not entry['known']]
            cands = sp.vantage_candidates(est, (p[0], p[1]), kind, grid, self.cfg, allow_unknown=False,
                                          known=others, max_cost=v_max_cost)
            if not cands:
                continue
            pts = [(v[0], v[1], v[2], los, r) for _, v, r, los in cands]
            goal, L = self.best_reachable(pts, extra_cost=lambda c, rank: 0.0 if c[3] else self.cfg['no_los_penalty'])
            if goal is None or L > float(self.cfg['pending_photo_detour_m']):
                continue
            self._cancel_active_nav()
            self.listening_for_new_calls = False
            self.visit_pending(entry, approach=False)
            self.listening_for_new_calls = True
            return True
        return False

    def finish_pending_photos(self, try_visit=True):
        """End of the survey: one last full attempt per pending frog (approach included), then record what is still
        out of reach by ear only, without a photo (it was located; a photo from far away shows nothing)."""
        for entry in list(self.pending_photos):
            if try_visit and rclpy.ok() and self.time_left() > 0:
                self.listening_for_new_calls = False
                if self.visit_pending(entry):
                    continue
            self._release_pending(entry)
            tracker = entry['tracker']
            x, y, z, kind = self.frog_point(tracker.triangulate())
            shot = {'found': False, 'img': None, 'bbox': None, 'est': (x, y, z), 'kind': kind}
            vantage = f'not reached (no viewpoint within {self.cfg["photo_max_range_m"]:.1f} m reachable)'
            recorded, why = self.record(tracker, shot, vantage, False, None, entry['steps'], entry['hunt_s'])
            if not recorded:
                self._not_located(tracker.anchor, tracker, tracker.triangulate(), f'rejected ({why})')
        self.store.set_unresolved(self.leads.records())

    def photograph_and_record(self, tracker, vantage, vantage_los, steps, hunt_s):
        """At the viewpoint: listen, photograph (and step around an elevated frog once if it is heard but not seen),
        record. Returns ('recorded' | 'rejected', why)."""
        v_max_cost = int(self.cfg.get('vantage_max_cost', self.cfg['lethal_cost']))
        self.wait_still()
        heard = self.listen_at_viewpoint(tracker, self.cfg['vantage_listen_sec'])
        self.set_state('PHOTO', vantage=vantage, heard_here=heard)
        shot = self.photograph(tracker, vantage)
        if not shot['found'] and heard == 0:
            # not seen and not heard: give it the longest pause a frog takes before deciding it is not there
            heard = self.listen_at_viewpoint(tracker, self.cfg['vantage_confirm_sec'], enough=2)
            if heard:
                shot = self.photograph(tracker, vantage)
        if not shot['found'] and shot.get('kind') == 'elevated' and heard:
            # Elevated frog (bark perch or tabletop) confirmed acoustically right here, yet occluded from
            # this azimuth by the trunk or near lip: step around to the opposite side once for a clear photo.
            p_cur = self.pose()
            est_ref = tracker.triangulate()['pos']
            alt_cands = sp.alternate_side_vantages(
                est_ref, (p_cur[0], p_cur[1]), 'elevated', self.grid(), self.cfg,
                known=self.known, max_cost=v_max_cost)
            alt_pts = [(v[0], v[1], v[2], los, r) for _, v, r, los in alt_cands]
            alt_goal, alt_L = self.best_reachable(
                alt_pts, extra_cost=lambda c, rank: 0.0 if c[3] else self.cfg['no_los_penalty'])
            if alt_goal is not None:
                self.set_state('VANTAGE', step='alt_side', goal=[round(alt_goal[0], 2), round(alt_goal[1], 2)],
                               path_m=round(alt_L, 1))
                if self.navigate(alt_goal[0], alt_goal[1], alt_goal[2], 'viewpoint alt-side') == 'SUCCEEDED':
                    self.wait_still()
                    alt_los = bool(alt_goal[3])
                    alt_vantage = 'reached' + ('' if alt_los else ' (no clear line of sight on costmap)')
                    shot2 = self.photograph(tracker, alt_vantage)
                    if shot2['found']:
                        shot, vantage, vantage_los = shot2, alt_vantage, alt_los
        recorded, why = self.record(tracker, shot, vantage, vantage_los, None if heard is None else heard > 0,
                                    steps, hunt_s)
        return ('recorded' if recorded else 'rejected'), why

    def wait_still(self):
        """Nav2 reports a goal as reached while the robot is still turning (about 1 rad/s): wait until it stands."""
        t_end = self.now() + float(self.cfg['still_wait_sec'])
        while rclpy.ok() and self.now() < t_end and not self._is_stationary():
            self._check_safety_abort()
            time.sleep(0.05)

    def listen_at_viewpoint(self, tracker, max_sec, enough=3):
        """Collect bearings at the viewpoint, where a frog is loud and a bearing is worth centimetres. Only bearings that
        are the frog at the fix refine it (tracker.refine); the others are banked. Returns how many were it (stops after
        `enough`)."""
        p = self.pose()
        tracker.at_place((p[0], p[1]), self.now())
        self._take_inbox()
        self.collecting = True
        heard, other, t_end = 0, [], self.now() + float(max_sec)
        while rclpy.ok() and self.now() < t_end and heard < enough:
            self._check_safety_abort()
            new = self._take_inbox()
            used = tracker.refine(new, (p[0], p[1]))
            heard += len(used)
            other += [o for o in new if not any(o is u for u in used)]
            time.sleep(0.1)
        self.collecting = False
        with self.lock:
            self.passive_obs = (self.passive_obs + other)[-400:]
        tri = tracker.triangulate()
        self.show_hunt(tracker.obs, tri, (tracker.anchor[1], tracker.anchor[2]))
        self.store.log_event('viewpoint_listen', t=round(self.now(), 1), heard=heard, others=len(other),
                             est=[round(v, 3) for v in tri['pos']], unc_m=tri['uncertainty_m'])
        return heard

    def frog_point(self, tri):
        """(x, y, z, kind) to aim at and to record. A frog that is not clearly perched sits on the ground the robot
        measured there; the array's own height estimate is off by decimetres."""
        est = tri['pos']
        p = self.pose(quiet=True)
        g = self.ground_z(est[0], est[1])
        home = getattr(self, 'home', None)
        robot_z = p[2] if p is not None else (g if g is not None else (home[2] if home is not None else est[2]))
        kind = sp.classify_frog_height(est[2], g, robot_z, self.cfg['elevated_threshold_m'])
        z = est[2] if kind == 'elevated' or g is None else g + 0.05
        return float(est[0]), float(est[1]), float(z), kind


    def aim(self, est):
        """Point the camera at est and make sure it does: the aim is computed from one pose, so a robot that still turned
        (or was corrected) while the camera moved leaves it pointing somewhere else."""
        for attempt in range(4):
            self.wait_still()
            self._aim_once(est)
            p = self.pose(quiet=True)
            err = 0.0 if p is None else math.degrees(abs(sp.pan_error((p[0], p[1]), p[3], self.pt_state.x, est)))
            if err <= float(self.cfg['aim_tolerance_deg']):
                return
            self.get_logger().info(f'camera is {err:.0f} deg off after aiming: aiming again')

    def _aim_once(self, est):
        ps = PointStamped()
        ps.header.frame_id = self.gf
        ps.header.stamp = self.get_clock().now().to_msg()
        ps.point = Point(x=float(est[0]), y=float(est[1]), z=float(est[2]) + 0.05)
        self.look_pub.publish(ps)
        p = self.pose(quiet=True)   # RViz: line from the pan-tilt camera to the aim point while photographing
        if p is not None:
            self.publish_markers(aim=((p[0], p[1], p[2] + 0.35), (ps.point.x, ps.point.y, ps.point.z)))
        self._settle()

    def _settle(self):
        t_end = self.now() + 6.0
        self.sleep(0.3)
        while self.now() < t_end and self.pt_state.z > 0.01:
            time.sleep(0.05)
        self.sleep(self.cfg['camera_settle_sec'])

    def point_camera(self, pan, tilt):
        self.ptcmd_pub.publish(Vector3(x=float(pan), y=float(tilt), z=0.0))
        self._settle()

    def grab(self):
        t_req = self.now()
        while self.now() - t_req < 3.0:
            if self.image is not None and self.image_stamp >= t_req:
                return self.bridge.imgmsg_to_cv2(self.image, desired_encoding='bgr8')
            time.sleep(0.05)
        return None if self.image is None else self.bridge.imgmsg_to_cv2(self.image, desired_encoding='bgr8')

    def photograph(self, tracker, vantage):
        """Aim at the fix, search a little around it, centre on the frog when it is seen."""
        x, y, z, kind = self.frog_point(tracker.triangulate())
        est = (x, y, z)
        self.aim(est)
        pan0, tilt0 = self.pt_state.x, self.pt_state.y
        offs = self.cfg['camera_scan_offsets']
        found, img, bbox, centre = False, None, None, None
        for dp, dt in zip(offs[0::2], offs[1::2]):
            if dp or dt:
                self.point_camera(pan0 + dp, tilt0 + dt)
            img = self.grab()
            if img is None:
                continue
            found, bbox, centre, _ = detect_coqui(img)
            if found:
                break
        if found and self.cam_info is not None and centre is not None:
            fx, fy = self.cam_info.k[0], self.cam_info.k[4]
            cx, cy = self.cam_info.k[2], self.cam_info.k[5]
            pan = self.pt_state.x + math.atan2(centre[0] - cx, fx)     # +pan turns the camera right
            tilt = self.pt_state.y + math.atan2(cy - centre[1], fy)    # +tilt pitches up
            self.point_camera(pan, tilt)
            img2 = self.grab()
            if img2 is not None:
                f2, b2, c2, _ = detect_coqui(img2)
                if f2:
                    img, bbox, centre = img2, b2, c2
        return {'found': found, 'img': img, 'bbox': bbox, 'est': est, 'kind': kind}

    def record(self, tracker, shot, vantage, vantage_los, heard_near, steps, hunt_s):
        """Save the frog if it was seen, or heard well enough. Returns (recorded, why)."""
        found, img, bbox, est, kind = (shot[k] for k in ('found', 'img', 'bbox', 'est', 'kind'))
        st = tracker.triangulate()
        p = self.pose(quiet=True)
        ear_only_flush = (img is None and str(vantage).startswith('not reached'))
        accept, accept_reason = sp.should_accept_record(st, found, vantage, vantage_los, self.grid(), self.cfg,
                                                        heard_near=heard_near, height_class=kind)
        if accept and not found and str(vantage).startswith('not reached'):
            accept_reason = 'acoustic_only_no_viewpoint'
        if not accept:
            self.get_logger().warn(
                f'Rejecting unconfirmed frog fix at {[round(float(v), 2) for v in est]} '
                f'({accept_reason}, vantage={vantage}, los={vantage_los})')
            self.store.log_event('frog_rejected', reason=accept_reason,
                                 est=[round(float(v), 3) for v in est], vantage=vantage, los=vantage_los)
            self.publish_markers(aim=None)
            if not ear_only_flush and self.safety_abort_reason is None:
                self.point_camera(0.0, 0.0)
            return False, accept_reason
        rec = {
            'pos': [round(float(v), 3) for v in est],
            'uncertainty_m': st.get('uncertainty_m'),
            'source_level_db': st.get('source_level_db'),
            'height_class': kind,
            'visually_confirmed': bool(found),
            'heard_at_viewpoint': heard_near,
            'accept_reason': accept_reason,
            'vantage': vantage,
            'acoustic': {'bearings_used': st.get('inliers'), 'bearings_heard': st.get('n_obs'),
                         'listening_places': st.get('n_origins'), 'baseline_m': st.get('baseline_m'),
                         'parallax_deg': st.get('parallax_deg'), 'rms_deg': st.get('rms_deg'),
                         'hunt_steps': steps, 'hunt_s': round(hunt_s, 1)},
            'robot_pose_at_photo': None if p is None else [round(v, 3) for v in p],
            'camera_pan_deg': round(math.degrees(self.pt_state.x), 1),
            'camera_tilt_deg': round(math.degrees(self.pt_state.y), 1),
            'sim_time_s': round(self.now(), 1),
            'mission_time_s': round(self.now() - self.t_start, 1),
            'wall_time': time.strftime('%Y-%m-%d %H:%M:%S'),
        }
        if self.geo_ref is not None:
            lat, lon, mx, my, heading = self.geo_ref
            rec['lat'], rec['lon'] = [round(v, 8) for v in sp.local_to_latlon(lat, lon, (mx, my), est[:2], heading)]
        fid = f'coqui_{len(self.store.frogs) + 1:03d}'
        rec['photo'] = None
        if img is not None:
            lines = [(f'{fid}  {"FROG IN VIEW" if found else "frog not visible (occluded?)"}  [{kind}]',
                      (0, 255, 0) if found else (0, 180, 255)),
                     (f'map ({est[0]:.2f}, {est[1]:.2f}, {est[2]:.2f}) +/-{st.get("uncertainty_m", 0):.2f} m',
                      (235, 235, 235)),
                     (f'vantage: {vantage}', (235, 235, 235))]
            out = annotate(img, found, bbox, lines)
            path = self.store.photo_path(fid)
            cv2.imwrite(path, out)
            rec['photo'] = path
            self.photo_pub.publish(self.bridge.cv2_to_imgmsg(out, encoding='bgr8'))
        rec['id'] = fid
        self.store.add_frog(rec)
        self.known.append(rec)
        br_radius = float(self.cfg.get('known_bearing_radius_m', self.cfg['known_frog_radius_m']))
        with self.lock:
            self.passive_obs = [
                r for r in self.passive_obs
                if not sp.bearing_points_at_known(
                    (float(r[1][0]), float(r[1][1])),
                    math.atan2(float(r[2][1]), float(r[2][0])),
                    self.known, br_radius, loudness=r[3], cfg=self.cfg)
            ]
        self.publish_markers(aim=None)   # RViz: the new frog; the camera stops aiming at it
        if not ear_only_flush and self.safety_abort_reason is None:
            self.point_camera(0.0, 0.0)
        self.set_state('RECORDED', id=fid, pos=rec['pos'], visual=found, vantage=vantage)
        return True, accept_reason

    # ------------------------------------------------------------------------------------- markers
    def publish_markers(self, **changes):
        """Update what RViz shows and re-publish the complete scene on /coqui_survey/markers (the 1 Hz timer
        calls it without changes, which keeps the HUD clock live). changes (None hides an item):
        goal (x, y, yaw, label), estimate (pos, uncertainty_m), rays (ray_segments()), anchor (origin, dir),
        aim (from xyz, to xyz), hud_state / hud_info / hud_since (from set_state).
        Never raises and never waits: a visualization bug must not stop or stall the mission."""
        if not rclpy.ok():
            return
        try:
            with self.viz_lock:
                unknown = set(changes) - set(self.viz)
                if unknown:
                    raise KeyError(f'unknown scene items {sorted(unknown)}')
                self.viz.update(changes)
                ma = build_scene(self._scene_data(), self.get_clock().now().to_msg(), self.gf)
                self.marker_pub.publish(ma)
        except Exception as e:  # visualization must never disturb the mission
            if rclpy.ok():
                self.get_logger().warn(f'survey markers not published: {e!r}', throttle_duration_sec=10.0)

    def _scene_data(self):
        """Plain-data snapshot of the scene for build_scene() (called with viz_lock held)."""
        c, v = self.cfg, self.viz
        home = getattr(self, 'home', None)
        cov = getattr(self, 'cov', None)
        patches = [] if cov is None else cov.patches(self.now())
        t_start = getattr(self, 't_start', None)
        if t_start is None:
            mission_s = 0.0
        else:   # the clock stops when the mission is done
            mission_s = (v['hud_since'] if v['hud_state'] == 'DONE' else self.now()) - t_start
        hud = hud_text(v['hud_state'], v['hud_info'], len(self.store.frogs), mission_s,
                       None if cov is None else cov.heard_pct())
        return {'area': c['survey_area'], 'z': home[2] if home else None, 'patches': patches,
                'patch_size': None if cov is None else cov.res,
                'frogs': list(self.known), 'estimate': v['estimate'], 'rays': v['rays'], 'anchor': v['anchor'],
                'goal': v['goal'], 'aim': v['aim'], 'hud': hud, 'base_frame': self.bf}

    def show_hunt(self, obs, tri, anchor):
        """RViz, after each triangulation of a hunt: the bearing rays (green agree with the estimate, red
        rejected, orange before the first fix), the anchor bearing that started the hunt (white) and the
        estimate (yellow)."""
        try:
            rays = ray_segments(obs, None if tri is None else tri['inlier_mask'], None if tri is None else tri['pos'])
            estimate = None if tri is None else (tri['pos'], tri['uncertainty_m'])
        except Exception as e:  # visualization must never disturb the mission
            self.get_logger().warn(f'hunt rays not drawn: {e!r}', throttle_duration_sec=10.0)
            rays, estimate = None, None
        self.publish_markers(rays=rays, anchor=anchor, estimate=estimate)

    def show_bearing(self, origin, direction, use):
        """RViz: one heard bearing on /coqui_survey/hearing (see hearing_marker); use 'new', 'hunt' or 'ignored'."""
        if not rclpy.ok():
            return
        try:
            m = hearing_marker(origin, direction, use, next(self.hearing_ids) % 50,
                               self.get_clock().now().to_msg(), self.gf)
            self.hearing_pub.publish(MarkerArray(markers=[m]))
        except Exception as e:  # visualization must never disturb the mission
            if rclpy.ok():
                self.get_logger().warn(f'hearing marker not published: {e!r}', throttle_duration_sec=10.0)


# ------------------------------------------------------------------------------------------------ RViz
# Colour language (r, g, b, a): what the robot recorded is green, its current estimate yellow, the Nav2 goal blue.
WHITE = (1.0, 1.0, 1.0, 1.0)
FROG_PHOTO_RGBA = (0.1, 1.0, 0.2, 0.9)          # recorded and seen in the photo
FROG_ACOUSTIC_RGBA = (0.6, 0.9, 0.2, 0.9)       # recorded by ear only
ESTIMATE_RGB = (1.0, 0.85, 0.0)
GOAL_RGB = (0.2, 0.5, 1.0)
ANCHOR_RGBA = (1.0, 1.0, 1.0, 0.9)
AIM_RGBA = (1.0, 0.6, 0.1, 0.9)
RAY_RGBA = {'inlier': (0.1, 1.0, 0.2, 0.9), 'outlier': (1.0, 0.25, 0.2, 0.6), 'pending': (1.0, 0.6, 0.1, 0.9)}
PATCH_RGBA = {'heard': (0.6, 0.6, 0.6, 0.35), 'open': (0.55, 0.8, 1.0, 0.45), 'unreachable': (1.0, 0.25, 0.2, 0.5)}
HEARING_RGBA = {'new': (0.0, 0.9, 1.0, 0.9), 'hunt': (1.0, 0.6, 0.1, 0.9), 'ignored': (0.6, 0.6, 0.6, 0.5)}


def build_scene(data, stamp, gf):
    """The complete /coqui_survey/markers scene from plain data (no node needed): DELETEALL first, then every
    marker, all in frame gf except the HUD. data keys, all optional:
      area [xmin, xmax, ymin, ymax] and coverage patches [(x, y, 'heard'|'open'|'unreachable')] of patch_size m,
      drawn at z (the ground height; None before the start: not drawn), frogs [survey records], estimate (pos,
      uncertainty_m), rays [(start, end, 'inlier'|'outlier'|'pending')], anchor (origin, dir),
      goal (x, y, yaw, label), aim (from xyz, to xyz), hud [lines] drawn above the robot in base_frame."""
    ma = MarkerArray()
    clear = Marker()
    clear.header.frame_id, clear.header.stamp, clear.action = gf, stamp, Marker.DELETEALL
    ma.markers.append(clear)

    def mk(ns, i, typ, rgba, scale):
        m = Marker()
        m.header.frame_id, m.header.stamp, m.ns, m.id, m.type = gf, stamp, ns, i, typ
        m.pose.orientation.w = 1.0
        m.scale.x, m.scale.y, m.scale.z = (float(v) for v in scale)
        m.color.r, m.color.g, m.color.b, m.color.a = (float(v) for v in rgba)
        return m

    def pt(v, dz=0.0):
        return Point(x=float(v[0]), y=float(v[1]), z=float(v[2]) + dz)

    z = None if data.get('z') is None else float(data['z'])
    if z is not None:
        if data.get('area') is not None:
            xmin, xmax, ymin, ymax = (float(v) for v in data['area'])
            area = mk('area', 0, Marker.LINE_STRIP, (1.0, 1.0, 1.0, 0.6), (0.08, 0.0, 0.0))
            area.points = [Point(x=x, y=y, z=z) for x, y in
                           ((xmin, ymin), (xmax, ymin), (xmax, ymax), (xmin, ymax), (xmin, ymin))]
            ma.markers.append(area)
        size = 0.9 * float(data.get('patch_size') or 0.5)
        by_status = {}
        for x, y, status in data.get('patches') or []:
            by_status.setdefault(status if status in PATCH_RGBA else 'open', []).append((x, y))
        for i, status in enumerate(('heard', 'open', 'unreachable')):   # one CUBE_LIST per colour
            if by_status.get(status):
                m = mk('coverage', i, Marker.CUBE_LIST, PATCH_RGBA[status], (size, size, 0.02))
                m.points = [Point(x=float(x), y=float(y), z=z + 0.03) for x, y in by_status[status]]
                ma.markers.append(m)
    for i, f in enumerate(data.get('frogs') or []):
        try:
            pos = pt(f['pos'])
        except (KeyError, IndexError, TypeError, ValueError):   # malformed record from a resumed survey file
            continue
        seen = bool(f.get('visually_confirmed'))
        pending = bool(f.get('photo_pending'))
        rgba = FROG_PHOTO_RGBA if seen else (ESTIMATE_RGB + (0.9,) if pending else FROG_ACOUSTIC_RGBA)
        s = mk('frogs', i, Marker.SPHERE, rgba, (0.35, 0.35, 0.35))
        s.pose.position = pos
        t = mk('frog_labels', i, Marker.TEXT_VIEW_FACING, WHITE, (0.0, 0.0, 0.20))
        t.pose.position = Point(x=pos.x, y=pos.y, z=pos.z + 0.38)
        note, kind = ('photo' if seen else ('photo pending' if pending else 'no photo')), f.get('height_class')
        t.text = f"{f.get('id', 'frog')}\n" + (f'{kind}, {note}' if kind else note)
        ma.markers += [s, t]
    est_pos = None
    if data.get('estimate') is not None:
        est_pos, unc = data['estimate']
        unc = float('nan') if unc is None else float(unc)
        size = max(0.25, min(unc, 2.0)) if math.isfinite(unc) else 1.0
        s = mk('estimate', 0, Marker.SPHERE, ESTIMATE_RGB + (0.5,), (size, size, size))
        s.pose.position = pt(est_pos)
        t = mk('estimate_label', 0, Marker.TEXT_VIEW_FACING, ESTIMATE_RGB + (1.0,), (0.0, 0.0, 0.20))
        t.pose.position = pt(est_pos, size / 2 + 0.22)
        t.text = f'estimate +/-{unc:.2f} m' if math.isfinite(unc) else 'estimate'
        ma.markers += [s, t]
    rays = data.get('rays') or []
    for i, kind in enumerate(('inlier', 'outlier', 'pending')):
        points = [pt(p) for seg in rays if seg[2] == kind for p in seg[:2]]
        if points:
            m = mk('rays', i, Marker.LINE_LIST, RAY_RGBA[kind], (0.02, 0.0, 0.0))
            m.points = points
            ma.markers.append(m)
    if data.get('anchor') is not None:
        seg = ray_segments([(0.0, data['anchor'][0], data['anchor'][1], 0.0)], None, est_pos)
        if seg:
            m = mk('anchor_ray', 0, Marker.LINE_LIST, ANCHOR_RGBA, (0.04, 0.0, 0.0))
            m.points = [pt(seg[0][0]), pt(seg[0][1])]
            ma.markers.append(m)
    if data.get('goal') is not None:
        x, y, yaw, label = data['goal']
        gz = 0.0 if z is None else z
        a = mk('goal', 0, Marker.ARROW, GOAL_RGB + (0.9,), (0.6, 0.12, 0.12))
        a.pose.position = Point(x=float(x), y=float(y), z=gz + 0.3)
        a.pose.orientation.z, a.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        t = mk('goal_label', 0, Marker.TEXT_VIEW_FACING, GOAL_RGB + (1.0,), (0.0, 0.0, 0.20))
        t.pose.position = Point(x=float(x), y=float(y), z=gz + 0.6)
        t.text = str(label)
        ma.markers += [a, t]
    if data.get('aim') is not None:
        m = mk('aim', 0, Marker.LINE_STRIP, AIM_RGBA, (0.03, 0.0, 0.0))
        m.points = [pt(data['aim'][0]), pt(data['aim'][1])]
        ma.markers.append(m)
    hud = data.get('hud')
    if hud:
        t = mk('hud', 0, Marker.TEXT_VIEW_FACING, WHITE, (0.0, 0.0, 0.18))
        t.header.frame_id = data.get('base_frame') or 'base_footprint'
        t.header.stamp = MsgTime()     # latest TF, re-applied every frame: the text rides above the robot
        t.frame_locked = True
        t.pose.position.z = 1.15
        t.text = hud if isinstance(hud, str) else '\n'.join(hud)
        ma.markers.append(t)
    return ma


def hearing_marker(origin, direction, use, idx, stamp, gf, length=4.0):
    """One /coqui_survey/hearing arrow (ns 'doa', id idx, lives 2 s): a bearing drawn from the mic array origin
    `length` m along its map-frame direction, coloured by what the mission did with it: 'new' cyan (considered
    as a new call), 'hunt' orange (collected for the current hunt), anything else grey (ignored)."""
    o = [float(v) for v in origin[:3]]
    e = [o[k] + length * float(direction[k]) for k in range(3)]
    m = Marker()
    m.header.frame_id, m.header.stamp, m.ns, m.id, m.type = gf, stamp, 'doa', int(idx), Marker.ARROW
    m.pose.orientation.w = 1.0
    m.scale.x, m.scale.y, m.scale.z = 0.03, 0.1, 0.2       # shaft diameter, head diameter, head length
    m.color.r, m.color.g, m.color.b, m.color.a = HEARING_RGBA.get(use, HEARING_RGBA['ignored'])
    m.lifetime = MsgDuration(sec=2)
    m.points = [Point(x=o[0], y=o[1], z=o[2]), Point(x=e[0], y=e[1], z=e[2])]
    return m


def main(args=None):
    from rclpy._rclpy_pybind11 import RCLError
    rclpy.init(args=args)
    node = CoquiSurveyNode()
    ex = MultiThreadedExecutor(num_threads=4)
    ex.add_node(node)
    worker = threading.Thread(target=node.run, daemon=True)
    worker.start()
    try:
        ex.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    except RCLError:
        if rclpy.ok():
            raise
    finally:
        node.store.log_event('shutdown')
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
