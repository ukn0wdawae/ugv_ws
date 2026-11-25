#!/usr/bin/env bash
# Pooled from docker/legacy_code/.hilltest.sh: isolated headless hill terrain contact test
# (idle at spawn, north/south cracks, boundary wall, uphill climb along switchback path).
# Run inside Docker container from ugv_ws root.
set -eo pipefail
WS_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
WORLD="${1:-$WS_ROOT/src/ugv_main/ugv_gazebo/worlds/hill_coqui_survey.world}"
OUT_DIR="${2:-$WS_ROOT/tests/results/hill_terrain_$(date +%Y%m%d_%H%M%S)}"
mkdir -p "$OUT_DIR"

export GAZEBO_IP="${GAZEBO_IP:-127.0.0.1}"
export GAZEBO_MASTER_URI="${GAZEBO_MASTER_URI:-http://127.0.0.1:11498}"
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-82}"
export ROS_LOCALHOST_ONLY="${ROS_LOCALHOST_ONLY:-1}"
source /opt/ros/humble/setup.bash
source "$WS_ROOT/install/setup.bash"
export GAZEBO_MODEL_DATABASE_URI=""
export GAZEBO_MODEL_PATH="$WS_ROOT/gazebo_models:/root/.gazebo/models:$WS_ROOT/src/ugv_main/ugv_gazebo/models:$WS_ROOT/src/ugv_main:/usr/share/gazebo-11/models"
export UGV_MODEL=ugv_pro_audio

TMP_WORLD="$OUT_DIR/hill_with_state.world"
python3 - "$WORLD" "$TMP_WORLD" <<'PY'
import re, sys
t = open(sys.argv[1], encoding='utf-8').read()
plug = ("<plugin name='gazebo_ros_state' filename='libgazebo_ros_state.so'>"
        "<ros><namespace>/</namespace></ros><update_rate>50</update_rate></plugin>")
if 'libgazebo_ros_state.so' not in t:
    t = re.sub(r"(<world\s+name=['\"][^'\"]+['\"]>)", r"\1" + plug, t, count=1)
open(sys.argv[2], 'w', encoding='utf-8').write(t)
PY

gzserver "$TMP_WORLD" -slibgazebo_ros_init.so -slibgazebo_ros_factory.so > "$OUT_DIR/gz.log" 2>&1 &
GZ=$!
trap 'kill $GZ 2>/dev/null || true; sleep 2; kill -9 $GZ 2>/dev/null || true' EXIT

# Wait until gzserver finishes loading all world models and initializes gazebo_ros_state
for _ in $(seq 1 90); do
  ros2 service list 2>/dev/null | grep -qx '/set_entity_state' && break
  sleep 1
done

ros2 run ugv_gazebo spawn_entity_clean.py -entity ugv_pro_audio -timeout 120 \
  -file "$WS_ROOT/src/ugv_main/ugv_gazebo/models/ugv_pro_audio/model.sdf" \
  -x 43.0 -y -12.88 -z 2.45 -Y -3.0 > "$OUT_DIR/spawn.log" 2>&1

python3 - <<'PY' | tee "$OUT_DIR/hill_terrain.txt"
import math
import sys
import time
import rclpy
from gazebo_msgs.msg import EntityState
from gazebo_msgs.srv import SetEntityState
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Imu


def quat_to_rpy(q):
    x, y, z, w = q.x, q.y, q.z, q.w
    roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x))))
    yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return roll, pitch, yaw


class HillRunner(Node):
    def __init__(self):
        super().__init__('hill_terrain_test', parameter_overrides=[
            rclpy.parameter.Parameter('use_sim_time', rclpy.Parameter.Type.BOOL, True)])
        self.cmd = self.create_publisher(Twist, '/cmd_vel', 10)
        self.gt = None
        self.imu_rates = []
        self.recording_imu = False
        self.create_subscription(Odometry, '/ugv_gt_odom', self._on_gt, qos_profile_sensor_data)
        self.create_subscription(Imu, '/imu/raw', self._on_imu, qos_profile_sensor_data)
        self.cli = self.create_client(SetEntityState, '/set_entity_state')

    def _on_gt(self, msg):
        self.gt = msg

    def _on_imu(self, msg):
        if self.recording_imu:
            self.imu_rates.append((abs(msg.angular_velocity.x), abs(msg.angular_velocity.y)))

    def now_s(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def spin_sim(self, sim_s, vx=0.0, wz=0.0):
        while rclpy.ok() and (self.now_s() == 0.0 or self.gt is None):
            rclpy.spin_once(self, timeout_sec=0.05)
        t0 = self.now_s()
        tw = Twist()
        tw.linear.x = float(vx)
        tw.angular.z = float(wz)
        while rclpy.ok() and self.now_s() - t0 < sim_s:
            self.cmd.publish(tw)
            rclpy.spin_once(self, timeout_sec=0.05)

    def wait_ready(self):
        deadline = time.monotonic() + 30.0
        while rclpy.ok() and time.monotonic() < deadline:
            self.cmd.publish(Twist())
            rclpy.spin_once(self, timeout_sec=0.05)
            if self.now_s() > 1.0 and self.gt is not None and self.cmd.get_subscription_count() >= 1:
                break
        if self.gt is None:
            raise RuntimeError('ugv_pro_audio /ugv_gt_odom never became active')
        self.spin_sim(1.0, 0.0, 0.0)

    def place(self, x, y, z, yaw):
        if not self.cli.wait_for_service(timeout_sec=30.0):
            raise RuntimeError('/set_entity_state unavailable')
        self.cmd.publish(Twist())
        req = SetEntityState.Request()
        st = EntityState()
        st.name = 'ugv_pro_audio'
        st.pose.position.x, st.pose.position.y, st.pose.position.z = float(x), float(y), float(z)
        st.pose.orientation.z = math.sin(yaw * 0.5)
        st.pose.orientation.w = math.cos(yaw * 0.5)
        st.reference_frame = 'world'
        req.state = st
        for attempt in range(5):
            fut = self.cli.call_async(req)
            rclpy.spin_until_future_complete(self, fut, timeout_sec=10.0)
            if fut.result() and fut.result().success:
                break
            self.spin_sim(0.5, 0.0, 0.0)
        else:
            raise RuntimeError(f'SetEntityState failed: {fut.result()}')
        self.spin_sim(1.5, 0.0, 0.0)

    def pose_tuple(self):
        t_req = self.now_s()
        self.gt = None
        while rclpy.ok():
            rclpy.spin_once(self, timeout_sec=0.05)
            if self.gt is not None:
                ts = self.gt.header.stamp.sec + self.gt.header.stamp.nanosec * 1e-9
                if ts >= t_req + 0.04:
                    break
        p = self.gt.pose.pose.position
        r, pt, yw = quat_to_rpy(self.gt.pose.pose.orientation)
        return p.x, p.y, p.z, r, pt, yw

    def fmt_pose(self, tup=None):
        x, y, z, r, pt, yw = tup or self.pose_tuple()
        return f'{x:.4f} {y:.4f} {z:.4f} {math.degrees(r):.2f}deg {math.degrees(pt):.2f}deg {math.degrees(yw):.2f}deg'

    def drive(self, vx, wz, sim_s):
        self.imu_rates.clear()
        self.recording_imu = True
        self.spin_sim(sim_s, vx, wz)
        self.recording_imu = False
        self.spin_sim(1.0, 0.0, 0.0)
        if not self.imu_rates:
            return 0.0, 0.0, 0.0, 0.0
        rx = sorted(math.degrees(v[0]) for v in self.imu_rates)
        ry = sorted(math.degrees(v[1]) for v in self.imu_rates)
        n = len(rx)
        return sum(rx) / n, rx[int(0.95 * n)], sum(ry) / n, ry[int(0.95 * n)]


rclpy.init()
node = HillRunner()
errors = []
try:
    node.wait_ready()
    print('== 1) idle at spawn (43, -12.88), 6 s [x y z roll pitch yaw]', flush=True)
    node.place(43.0, -12.88, 2.45, -3.0)
    p0 = node.pose_tuple()
    print('  t=0:', node.fmt_pose(p0), flush=True)
    node.spin_sim(6.0, 0.0, 0.0)
    p1 = node.pose_tuple()
    print('  t=6:', node.fmt_pose(p1), flush=True)
    idle_drift = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
    if not (idle_drift < 0.08 and p1[2] > 2.2):
        errors.append(f'Idle instability: drift={idle_drift:.3f}m z={p1[2]:.3f}')

    print('== 2) cross north seam at x=43 heading +y, 0.2 m/s 6 s', flush=True)
    node.place(43.0, -12.7, 2.45, 1.5708)
    s2_0 = node.pose_tuple()
    print('  start:', node.fmt_pose(s2_0), flush=True)
    w2 = node.drive(0.2, 0.0, 6.0)
    s2_1 = node.pose_tuple()
    print(f'  end:   {node.fmt_pose(s2_1)} | dy={s2_1[1]-s2_0[1]:+.3f}m | wobble |wx|={w2[0]:.2f}/{w2[1]:.2f} |wy|={w2[2]:.2f}/{w2[3]:.2f} deg/s (mean/p95)', flush=True)
    if not (s2_1[1] - s2_0[1] > 0.85):
        errors.append(f'North seam snag: dy={s2_1[1]-s2_0[1]:.3f}m')

    print('== 3) cross south seam at x=44 heading -y, 0.2 m/s 6 s', flush=True)
    node.place(44.0, -13.0, 2.45, -1.5708)
    s3_0 = node.pose_tuple()
    print('  start:', node.fmt_pose(s3_0), flush=True)
    w3 = node.drive(0.2, 0.0, 6.0)
    s3_1 = node.pose_tuple()
    print(f'  end:   {node.fmt_pose(s3_1)} | dy={s3_1[1]-s3_0[1]:+.3f}m | wobble |wx|={w3[0]:.2f}/{w3[1]:.2f} |wy|={w3[2]:.2f}/{w3[3]:.2f} deg/s (mean/p95)', flush=True)
    if not (s3_0[1] - s3_1[1] > 0.85):
        errors.append(f'South seam snag: dy={s3_1[1]-s3_0[1]:.3f}m')

    print('== 4) east into boundary wall (inner face x=49.0), 0.26 m/s 10 s', flush=True)
    node.place(47.5, -12.9, 2.35, 0.0)
    s4_0 = node.pose_tuple()
    print('  start:', node.fmt_pose(s4_0), flush=True)
    node.drive(0.26, 0.0, 10.0)
    s4_1 = node.pose_tuple()
    print(f'  end:   {node.fmt_pose(s4_1)} | wall stopped at x={s4_1[0]:.3f} (< 49.05)', flush=True)
    if not (s4_1[0] < 49.05):
        errors.append(f'Boundary wall breached: x={s4_1[0]:.3f}')

    print('== 5) uphill along path from spawn (heading -x), 0.26 m/s 12 s', flush=True)
    node.place(43.0, -12.88, 2.45, -3.0)
    s5_0 = node.pose_tuple()
    print('  start:', node.fmt_pose(s5_0), flush=True)
    w5 = node.drive(0.26, 0.0, 12.0)
    s5_1 = node.pose_tuple()
    dist5 = math.hypot(s5_1[0] - s5_0[0], s5_1[1] - s5_0[1])
    print(f'  end:   {node.fmt_pose(s5_1)} | dist={dist5:.3f}m dz={s5_1[2]-s5_0[2]:+.3f}m | wobble |wx|={w5[0]:.2f}/{w5[1]:.2f} |wy|={w5[2]:.2f}/{w5[3]:.2f} deg/s (mean/p95)', flush=True)
    if not (dist5 > 2.4):
        errors.append(f'Uphill climb stalled: dist={dist5:.3f}m')
    if errors:
        for err in errors:
            print(f'FAIL: {err}', file=sys.stderr, flush=True)
        sys.exit(1)
    print('ALL 5 HILL TERRAIN CHECKS PASSED', flush=True)
finally:
    node.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()
PY
echo "Hill terrain test complete: $OUT_DIR/hill_terrain.txt"
