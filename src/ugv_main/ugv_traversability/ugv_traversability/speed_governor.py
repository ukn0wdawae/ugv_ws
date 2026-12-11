"""ROS 2 node: slows the path-following command for uneven ground (controller_server -> here -> velocity_smoother).

Subscribes
  cmd_vel_path                              geometry_msgs/Twist   what Nav2's controller wants
  /terrain_traversability/drive_speed_limit std_msgs/Float32      highest speed for the ground ahead (see rocking.py)
Publishes
  cmd_vel_nav                               geometry_msgs/Twist   the same arc, driven no faster than the limit

Nav2's own /speed_limit is not used: it also cuts the controller's turning speed and shortens its trajectories. With
0.18 m/s next to a curb DWB could not turn round any more and wiggled on the spot for 50 s. Here the controller plans as
always and its command is scaled as a whole, so the curvature stays and turning on the spot is untouched. Recoveries and
the slope descent publish to cmd_vel_nav themselves and are not affected.
"""
import time

import rclpy
from geometry_msgs.msg import Twist
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from std_msgs.msg import Float32

from .rocking import govern


class SpeedGovernor(Node):
    def __init__(self):
        super().__init__('speed_governor')
        # without news from the terrain node the command passes unchanged (costmaps and collision_monitor still guard it)
        self.timeout = float(self.declare_parameter('limit_timeout_s', 1.0).value)
        topic = self.declare_parameter('limit_topic', '/terrain_traversability/drive_speed_limit').value
        self.limit = None
        self.pub = self.create_publisher(Twist, 'cmd_vel_nav', 1)
        self.create_subscription(Float32, topic, self.on_limit, 1)
        self.create_subscription(Twist, 'cmd_vel_path', self.on_cmd, 1)

    def on_limit(self, msg):
        self.limit = (time.monotonic(), float(msg.data))

    def on_cmd(self, msg):
        fresh = self.limit is not None and time.monotonic() - self.limit[0] < self.timeout
        msg.linear.x, msg.angular.z = govern(msg.linear.x, msg.angular.z, self.limit[1] if fresh else None)
        self.pub.publish(msg)


def main(args=None):
    from rclpy._rclpy_pybind11 import RCLError
    rclpy.init(args=args)
    node = SpeedGovernor()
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
