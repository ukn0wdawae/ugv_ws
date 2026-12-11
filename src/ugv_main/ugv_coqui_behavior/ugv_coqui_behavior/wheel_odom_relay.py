#!/usr/bin/env python3
"""Wheel odometry -> a body velocity the 3D EKF can use (/wheel/odom -> /wheel/odom_3d).

The wheels only measure forward speed. A wheeled robot also does not fly or slide sideways, and a 3D filter needs to be
told so: with vy and vz left unmeasured the estimated height wanders off. This relay republishes the twist with
  vx  as measured, its uncertainty growing with speed and with turning (skid-steer wheels slip when they turn),
      with the direction taken from the wheel pose (see signed_speed: Gazebo reports backing up as driving forward)
  vy  0, loosely (the wheels do slide a little sideways)
  vz  0, tightly (the base stays on the ground; climbing comes from the pitch of the body, not from vz)
The yaw rate is dropped: six skid-steering wheels measure it badly and the gyro measures it well.
"""
import math

import rclpy
from nav_msgs.msg import Odometry
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data

BIG = 1e6


def body_twist_covariance(vx, wz, sigma_vx=0.02, slip_frac=0.06, turn_slip=0.04, sigma_vy=0.03, sigma_vz=0.01):
    """Diagonal (vx, vy, vz, wx, wy, wz) variances of the wheel measurement."""
    s_vx = sigma_vx + slip_frac * abs(vx) + turn_slip * abs(wz)
    s_vy = sigma_vy + turn_slip * abs(wz)
    return s_vx ** 2, s_vy ** 2, sigma_vz ** 2, BIG, BIG, BIG


def signed_speed(vx, prev_xy, xy, yaw):
    """Forward speed with the sign of the wheel pose's own motion along the heading.

    gazebo_ros_diff_drive (wheel encoder mode) integrates its pose correctly but reports twist.linear.x as
    sqrt(dx^2 + dy^2) / dt, which is never negative. Reversing 0.59 m came out of the EKF as 0.59 m forward, so every
    back-up moved the rover's believed position (and the terrain map with it) the wrong way by twice the distance. Odometry
    that already reports a negative speed, or carries no pose, passes through unchanged."""
    if prev_xy is None or vx <= 0.0:
        return vx
    along = (xy[0] - prev_xy[0]) * math.cos(yaw) + (xy[1] - prev_xy[1]) * math.sin(yaw)
    return -vx if along < -1e-6 else vx


class WheelOdomRelay(Node):
    def __init__(self):
        super().__init__('wheel_odom_relay')
        d = self.declare_parameter
        self.scale = float(d('vx_scale', 1.0).value)     # calibrate on hardware: true / measured straight-line distance
        self.kw = {k: float(d(k, v).value) for k, v in
                   (('sigma_vx', 0.02), ('slip_frac', 0.06), ('turn_slip', 0.04), ('sigma_vy', 0.03), ('sigma_vz', 0.01))}
        self.prev_xy = None
        self.pub = self.create_publisher(Odometry, '/wheel/odom_3d', qos_profile_sensor_data)
        self.create_subscription(Odometry, '/wheel/odom', self.on_odom, qos_profile_sensor_data)

    def on_odom(self, msg):
        tw = msg.twist.twist
        pos, q = msg.pose.pose.position, msg.pose.pose.orientation
        yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        xy = (pos.x, pos.y)
        tw.linear.x = self.scale * signed_speed(tw.linear.x, self.prev_xy, xy, yaw)
        self.prev_xy = xy
        tw.linear.y = tw.linear.z = 0.0
        cov = [0.0] * 36
        for i, v in enumerate(body_twist_covariance(tw.linear.x, tw.angular.z, **self.kw)):
            cov[7 * i] = float(v)
        msg.twist.covariance = cov
        self.pub.publish(msg)


def main(args=None):
    from rclpy._rclpy_pybind11 import RCLError
    rclpy.init(args=args)
    node = WheelOdomRelay()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    except RCLError:
        if rclpy.ok():
            raise
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
