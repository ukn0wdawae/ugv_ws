#!/usr/bin/env python3
"""Live ROS 2 Humble verification of nav2_collision_monitor FootprintApproach directionality.

Spawns the real `nav2_collision_monitor` C++ node (no Gazebo needed, ~6 s) with our merged
`nav2_survey_base.yaml` parameters and empirically verifies that:
  1. Front obstacle (`x = +0.17 m`): forward Twist (`vx = +0.30 m/s`) is stopped (`0.0 m/s`)
     before the `[±0.15, ±0.12]` footprint makes contact.
  2. Front obstacle (`x = +0.17 m`): `BackUp` reverse Twist (`vx = -0.15 m/s`) passes through at
     full `-0.15 m/s` (proving `BackUp` is NOT deadlocked by obstacles ahead of the nose).
  3. Rear obstacle (`x = -0.16 m`): `BackUp` reverse Twist (`vx = -0.15 m/s`) is stopped (`0.0 m/s`)
     before the rear bumper makes contact, while forward escape (`vx = +0.30 m/s`) passes through.
  4. Side-corner obstacle (`x = +0.10 m, y = +0.128 m`): CCW `Spin` (`wz = +1.0 rad/s` sweeping into
     the obstacle) is stopped (`0.0 rad/s`), while CW `Spin` (`wz = -1.0 rad/s` away) passes through.
"""
import argparse
import ast
import os
import signal
import subprocess
import tempfile
import time

import numpy as np
import yaml

from ament_index_python.packages import get_package_prefix
import rclpy
from geometry_msgs.msg import Point32, PolygonStamped, TransformStamped, Twist
from lifecycle_msgs.msg import Transition
from lifecycle_msgs.srv import ChangeState
from rclpy.node import Node
from sensor_msgs.msg import PointCloud2, PointField
import tf2_ros


def make_pc2(pts, frame, stamp):
    pts = np.asarray(pts, dtype=np.float32).reshape(-1, 3)
    m = PointCloud2()
    m.header.frame_id = frame
    m.header.stamp = stamp
    m.height = 1
    m.width = len(pts)
    m.fields = [
        PointField(name='x', offset=0, datatype=PointField.FLOAT32, count=1),
        PointField(name='y', offset=4, datatype=PointField.FLOAT32, count=1),
        PointField(name='z', offset=8, datatype=PointField.FLOAT32, count=1),
    ]
    m.is_bigendian = False
    m.point_step = 12
    m.row_step = 12 * len(pts)
    m.is_dense = True
    m.data = pts.tobytes()
    return m


def rewrite_for_wall_time(nav2_path):
    doc = yaml.safe_load(open(nav2_path, encoding='utf-8'))
    cm = dict(doc['collision_monitor']['ros__parameters'])
    cm['use_sim_time'] = False
    footprint_str = doc['local_costmap']['local_costmap']['ros__parameters']['footprint']
    footprint_pts = ast.literal_eval(footprint_str)
    out = {'collision_monitor': {'ros__parameters': cm}}
    fd, path = tempfile.mkstemp(prefix='test_cm_', suffix='.yaml')
    with os.fdopen(fd, 'w') as f:
        yaml.safe_dump(out, f, sort_keys=False)
    return path, footprint_pts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--nav2-params', default='src/ugv_main/ugv_coqui_behavior/config/nav2_survey_base.yaml')
    args = ap.parse_args()

    params_path, footprint_pts = rewrite_for_wall_time(args.nav2_params)
    # Own the node directly so cleanup cannot leave a child of ros2 run
    # answering lifecycle calls in the next test.
    binary = os.path.join(get_package_prefix('nav2_collision_monitor'), 'lib',
                          'nav2_collision_monitor', 'collision_monitor')
    proc = subprocess.Popen([binary, '--ros-args', '--params-file', params_path],
                            stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
    rclpy.init()
    node = Node('test_collision_monitor_directionality')
    try:
        pub_fp = node.create_publisher(PolygonStamped, '/local_costmap/published_footprint', 10)
        pub_obs = node.create_publisher(PointCloud2, '/terrain_traversability/obstacles', 10)
        pub_cmd = node.create_publisher(Twist, '/cmd_vel_smoothed', 10)
        tf_br = tf2_ros.TransformBroadcaster(node)

        out_msgs = []
        node.create_subscription(Twist, '/cmd_vel', lambda m: out_msgs.append(m), 10)

        cli = node.create_client(ChangeState, '/collision_monitor/change_state')
        if not cli.wait_for_service(timeout_sec=10.0):
            raise RuntimeError('collision_monitor lifecycle service did not appear')

        def publish_env(obs_pts):
            now = node.get_clock().now().to_msg()
            t = TransformStamped()
            t.header.stamp = now
            t.header.frame_id = 'odom'
            t.child_frame_id = 'base_footprint'
            t.transform.rotation.w = 1.0
            tf_br.sendTransform(t)

            fp = PolygonStamped()
            fp.header.stamp = now
            fp.header.frame_id = 'base_footprint'
            fp.polygon.points = [Point32(x=float(x), y=float(y), z=0.0) for x, y in footprint_pts]
            pub_fp.publish(fp)

            pub_obs.publish(make_pc2(obs_pts, 'base_footprint', now))

        far_clear = [[5.0, 5.0, 0.2]]
        for trans_id in (Transition.TRANSITION_CONFIGURE, Transition.TRANSITION_ACTIVATE):
            publish_env(far_clear)
            req = ChangeState.Request()
            req.transition.id = trans_id
            fut = cli.call_async(req)
            t0 = time.time()
            while not fut.done() and time.time() - t0 < 8.0:
                publish_env(far_clear)
                rclpy.spin_once(node, timeout_sec=0.05)
            if not fut.done() or not fut.result().success:
                raise RuntimeError(f'Failed collision_monitor transition {trans_id}')

        def eval_cmd(obs_pts, vx, wz, settle_cycles=6):
            for _ in range(settle_cycles):
                publish_env(obs_pts)
                rclpy.spin_once(node, timeout_sec=0.03)
                time.sleep(0.03)
            out_msgs.clear()
            cmd = Twist()
            cmd.linear.x = float(vx)
            cmd.angular.z = float(wz)
            for _ in range(6):
                publish_env(obs_pts)
                pub_cmd.publish(cmd)
                t_end = time.time() + 0.04
                while time.time() < t_end:
                    rclpy.spin_once(node, timeout_sec=0.01)
            assert out_msgs, f'No /cmd_vel output received for cmd=({vx}, {wz})'
            return out_msgs[-1]

        # 1) 5 obstacle points 2 cm ahead of +0.15 m front bumper (x = +0.17 m)
        front_obs = [[0.17, y, 0.2] for y in (-0.06, -0.03, 0.0, 0.03, 0.06)]
        fwd_into_front = eval_cmd(front_obs, vx=0.30, wz=0.0)
        assert abs(fwd_into_front.linear.x) < 1e-4, (
            f'Expected hard stop (0.0) driving forward into front obstacle, got vx={fwd_into_front.linear.x}')

        # 2) Same front obstacle at x = +0.17 m, BackUp reversing away at vx = -0.15 m/s -> MUST NOT DEADLOCK!
        backup_from_front = eval_cmd(front_obs, vx=-0.15, wz=0.0)
        assert abs(backup_from_front.linear.x - (-0.15)) < 1e-3, (
            f'BackUp deadlocked or throttled by front obstacle! Expected -0.15, got vx={backup_from_front.linear.x}')

        # 3) 5 obstacle points 1 cm behind -0.15 m rear bumper (x = -0.16 m) -> BackUp MUST stop!
        rear_obs = [[-0.16, y, 0.2] for y in (-0.06, -0.03, 0.0, 0.03, 0.06)]
        backup_into_rear = eval_cmd(rear_obs, vx=-0.15, wz=0.0)
        assert abs(backup_into_rear.linear.x) < 1e-4, (
            f'Expected hard stop (0.0) backing into rear obstacle, got vx={backup_into_rear.linear.x}')

        fwd_from_rear = eval_cmd(rear_obs, vx=0.30, wz=0.0)
        assert abs(fwd_from_rear.linear.x - 0.30) < 1e-3, (
            f'Forward escape from rear obstacle blocked! Expected +0.30, got vx={fwd_from_rear.linear.x}')

        # 4) Side-corner obstacle at (x=+0.10, y=+0.126..+0.128) just outside +0.12 left side:
        #    CCW Spin (wz = +1.0 rad/s) sweeps front-left edge into it -> STOP; CW Spin (-1.0) -> CLEAR
        corner_obs = [[x, 0.127, 0.2] for x in (0.08, 0.09, 0.10, 0.11, 0.12)]
        spin_into_corner = eval_cmd(corner_obs, vx=0.0, wz=1.0)
        assert abs(spin_into_corner.angular.z) < 1e-4, (
            f'Expected hard stop (0.0) spinning into corner obstacle, got wz={spin_into_corner.angular.z}')

        spin_away_corner = eval_cmd(corner_obs, vx=0.0, wz=-1.0)
        assert abs(spin_away_corner.angular.z - (-1.0)) < 1e-3, (
            f'Spinning away from corner obstacle blocked! Expected -1.0, got wz={spin_away_corner.angular.z}')

        print('PASS: nav2_collision_monitor FootprintApproach verified '
              '(forward stop, BackUp escape without deadlock, rear BackUp stop, Spin corner stop)!')
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
        proc.send_signal(signal.SIGINT)
        try:
            proc.wait(timeout=4.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        if os.path.exists(params_path):
            os.remove(params_path)


if __name__ == '__main__':
    main()
