"""Collect 1:1 pixel-aligned (RGB, unified 7-class mask) pairs across Gazebo worlds.

This script runs inside the ``ugv-gazebo`` container (with ROS 2 Humble sourced)
and captures paired training/validation imagery across all 4 NEGS-UGV worlds:
``forest``, ``hill``, ``park``, and ``lake``.

How 1:1 pixel alignment is guaranteed
-------------------------------------
1. A deterministic list of diverse 6-DoF camera poses ``(x, y, z, roll, pitch, yaw)``
   is generated at realistic ``3d_camera_link`` height (0.28–0.42 m above ground)
   covering trails, open ground, tall grass (``altaniv``), bushes, trees, rocks,
   park furniture, and lake shoreline views.
2. Two temporary Gazebo world copies are created:
   - **RGB pass** (``<world>_coqui_survey.world`` or ``<world>.world``): injects
     ``libgazebo_ros_state.so`` and spawns a lightweight gravity-free kinematic
     camera rig (``semantic_cam_rig``) whose intrinsics match ``ugv_pro_audio``'s
     ``3d_camera_link`` (``horizontal_fov = 1.02974``, ``clip = [0.05, 30.0]``).
   - **Tagged pass** (``<world>_tagged.world``): injects ``libgazebo_ros_state.so``,
     overrides ``<scene><background>0 1 1 1</background><shadows>0</shadows></scene>``
     (unique cyan sky so ``park_tagged``'s grey lamps never collide with sky),
     disables Gaussian camera noise, and spawns the exact same camera rig.
3. Each pass teleports ``semantic_cam_rig`` through the exact same pose sequence
   via ``/set_entity_state``, waits for a fresh ``sensor_msgs/Image`` frame after
   the teleport timestamp, and writes pixel-aligned outputs:
   - ``<out>/<world>/rgb/pose_XXXX.png``
   - ``<out>/<world>/tagged_rgb/pose_XXXX.png``
   - ``<out>/<world>/mask/pose_XXXX.png`` (uint8 unified 7-class IDs)
   - ``<out>/<world>/mask_vis/pose_XXXX.png`` (colorized QA overlay)
   - ``<out>/<world>/poses.json`` and ``<out>/<world>/splits.json`` (spatially
     blocked train/val/test split with zero nearby-viewpoint leakage).

Use ``--dry-run`` to test pose generation and world XML patching without launching
Gazebo.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

from offroad_ml.taxonomy import (
    GAZEBO_CUSTOM_SKY_RGB,
    colorize_mask,
    gazebo_rgb_to_unified,
)

# Exact 3d_camera_link optical parameters from ugv_pro_audio/model.sdf
UGV_CAMERA_HFOV_RAD = 1.02974
UGV_CAMERA_CLIP_NEAR = 0.05
UGV_CAMERA_CLIP_FAR = 30.0
CAMERA_ENTITY_NAME = "semantic_cam_rig"
CAMERA_TOPIC = "/semantic_cam/image_raw"
CAMERA_DEPTH_TOPIC = "/semantic_cam/depth/image_raw"


@dataclass(frozen=True)
class CameraPose:
    pose_id: int
    world: str
    x: float
    y: float
    z: float
    roll: float
    pitch: float
    yaw: float
    split: str
    tag: str = "random_ground"


@dataclass(frozen=True)
class WorldSurveyConfig:
    name: str
    bounds_xy: Tuple[float, float, float, float]  # xmin, xmax, ymin, ymax
    default_ground_z: float
    water_level_z: Optional[float] = None
    black_is_obstacle: bool = False


WORLD_CONFIGS: Dict[str, WorldSurveyConfig] = {
    "forest": WorldSurveyConfig(
        name="forest",
        bounds_xy=(18.5, 47.5, -14.5, 14.5),
        default_ground_z=2.65,
    ),
    "hill": WorldSurveyConfig(
        name="hill",
        bounds_xy=(-38.0, 46.0, -15.5, 15.5),
        default_ground_z=5.0,
    ),
    "park": WorldSurveyConfig(
        name="park",
        bounds_xy=(-45.0, 47.0, -23.0, 20.0),
        default_ground_z=2.99,
        black_is_obstacle=True,
    ),
    "lake": WorldSurveyConfig(
        name="lake",
        bounds_xy=(-28.5, 21.0, -20.5, 15.5),
        default_ground_z=4.53,
        water_level_z=3.521,
    ),
}


def rpy_to_quat(roll: float, pitch: float, yaw: float) -> Tuple[float, float, float, float]:
    """Convert Euler (roll, pitch, yaw) in radians to quaternion (x, y, z, w)."""
    cr, sr = math.cos(roll * 0.5), math.sin(roll * 0.5)
    cp, sp = math.cos(pitch * 0.5), math.sin(pitch * 0.5)
    cy, sy = math.cos(yaw * 0.5), math.sin(yaw * 0.5)
    qx = sr * cp * cy - cr * sp * sy
    qy = cr * sp * cy + sr * cp * sy
    qz = cr * cp * sy - sr * sp * cy
    qw = cr * cp * cy + sr * sp * sy
    return (qx, qy, qz, qw)


def resolve_world_files(ws_root: Path, world_name: str) -> Tuple[Path, Path]:
    """Resolve ``(rgb_world_path, tagged_world_path)`` for a NEGS-UGV world."""
    worlds_dir = ws_root / "src" / "ugv_main" / "ugv_gazebo" / "worlds"
    legacy_dir = worlds_dir / "legacy_code"

    rgb_candidates = [
        worlds_dir / f"{world_name}_coqui_survey.world",
        worlds_dir / f"{world_name}.world",
        legacy_dir / f"{world_name}.world",
    ]
    tagged_candidates = [
        worlds_dir / f"{world_name}_tagged_survey.world",
        worlds_dir / f"{world_name}_tagged.world",
        legacy_dir / f"{world_name}_tagged_survey.world",
        legacy_dir / f"{world_name}_tagged.world",
    ]

    rgb_path = next((p for p in rgb_candidates if p.is_file()), None)
    tagged_path = next((p for p in tagged_candidates if p.is_file()), None)
    if rgb_path is None:
        raise FileNotFoundError(
            f"Could not find RGB world for '{world_name}' in {[str(p) for p in rgb_candidates]}"
        )
    if tagged_path is None:
        raise FileNotFoundError(
            f"Could not find tagged world for '{world_name}' in {[str(p) for p in tagged_candidates]}"
        )
    return rgb_path, tagged_path


def load_terrain_height_grid(
    ws_root: Path, world_name: str
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
    """Load ``(grid_z, grid_meta, obstacles)`` from ``world_scenes.npz`` if available."""
    npz_path = (
        ws_root
        / "src"
        / "ugv_main"
        / "ugv_audio"
        / "config"
        / "sim_truth"
        / "world_scenes.npz"
    )
    if not npz_path.is_file():
        return None, None, None
    data = np.load(npz_path, allow_pickle=True)
    z_key = f"{world_name}_grid_z"
    m_key = f"{world_name}_grid_meta"
    o_key = f"{world_name}_obstacles"
    if z_key not in data or m_key not in data:
        return None, None, None
    obstacles = data[o_key] if o_key in data else None
    return data[z_key], data[m_key], obstacles


def parse_dae_terrain_vertices(
    ws_root: Path, world_path: Path, model_names: Sequence[str]
) -> Optional[np.ndarray]:
    """Fallback: parse scaled terrain mesh vertices from a world's ``.dae`` model."""
    text = re.sub(r"<state\b.*?</state>", "", world_path.read_text(encoding="utf-8"), flags=re.S)
    for mname in model_names:
        m = re.search(rf"<model\s+name=['\"]{re.escape(mname)}['\"]>(.*?)</model>", text, re.S)
        if not m:
            continue
        body = m.group(1)
        uri_m = re.search(r"<uri>model://([^<]+)</uri>", body)
        if not uri_m:
            continue
        scale_m = re.search(r"<scale>([^<]+)</scale>", body)
        scale = np.array([float(v) for v in scale_m.group(1).split()], dtype=np.float64) if scale_m else np.ones(3)
        pose_m = re.search(r"<pose[^>]*>([^<]+)</pose>", body)
        offset = (
            np.array([float(v) for v in pose_m.group(1).split()[:3]], dtype=np.float64)
            if pose_m
            else np.zeros(3)
        )
        mesh_path = ws_root / "gazebo_models" / uri_m.group(1)
        if not mesh_path.is_file() or mesh_path.suffix.lower() != ".dae":
            continue
        root = ET.parse(mesh_path).getroot()
        verts = []
        for elem in root.iter():
            if elem.tag.endswith("float_array") and "positions" in elem.attrib.get("id", "").lower():
                vals = np.fromstring(elem.text or "", sep=" ", dtype=np.float64)
                if vals.size >= 3 and vals.size % 3 == 0:
                    verts.append(vals.reshape(-1, 3))
        if verts:
            pts = np.concatenate(verts, axis=0) * scale[None, :] + offset[None, :]
            return pts
    return None


def sample_height_and_slope(
    x: float,
    y: float,
    *,
    grid_z: Optional[np.ndarray],
    grid_meta: Optional[np.ndarray],
    mesh_pts: Optional[np.ndarray],
    default_z: float,
) -> Optional[Tuple[float, float, float]]:
    """Return ``(z_ground, dz_dx, dz_dy)`` or ``None`` if outside valid terrain."""
    if grid_z is not None and grid_meta is not None:
        x0, y0, dx, dy = [float(v) for v in grid_meta[:4]]
        fx = (x - x0) / dx
        fy = (y - y0) / dy
        ix = int(math.floor(fx))
        iy = int(math.floor(fy))
        ny, nx = grid_z.shape
        if ix < 1 or iy < 1 or ix >= nx - 2 or iy >= ny - 2:
            return None
        z00 = float(grid_z[iy, ix])
        z10 = float(grid_z[iy, ix + 1])
        z01 = float(grid_z[iy + 1, ix])
        z11 = float(grid_z[iy + 1, ix + 1])
        if not all(math.isfinite(v) for v in (z00, z10, z01, z11)):
            return None
        tx, ty = fx - ix, fy - iy
        z = (1 - tx) * (1 - ty) * z00 + tx * (1 - ty) * z10 + (1 - tx) * ty * z01 + tx * ty * z11
        dz_dx = ((z10 - z00) * (1 - ty) + (z11 - z01) * ty) / dx
        dz_dy = ((z01 - z00) * (1 - tx) + (z11 - z10) * tx) / dy
        return z, dz_dx, dz_dy

    if mesh_pts is not None and len(mesh_pts) > 0:
        d2 = (mesh_pts[:, 0] - x) ** 2 + (mesh_pts[:, 1] - y) ** 2
        idx = int(np.argmin(d2))
        if d2[idx] > 4.0:
            return None
        return float(mesh_pts[idx, 2]), 0.0, 0.0

    return default_z, 0.0, 0.0


def assign_spatial_split(x: float, y: float, bounds_xy: Tuple[float, float, float, float]) -> str:
    """Deterministically assign train/val/test by spatial X-band so views never leak.

    Partitions the world along the X axis into spatially disjoint bands:
      - ``test``:  last 15% of X range (with 1.5 m buffer discarded during sampling if desired)
      - ``val``:   preceding 15% of X range
      - ``train``: remaining 70% of X range
    """
    xmin, xmax, _, _ = bounds_xy
    frac = (x - xmin) / max(xmax - xmin, 1e-6)
    if frac >= 0.85:
        return "test"
    if frac >= 0.70:
        return "val"
    return "train"


def generate_camera_poses(
    ws_root: Path,
    world_name: str,
    *,
    num_poses: int = 120,
    seed: int = 42,
    camera_height_range: Tuple[float, float] = (0.28, 0.42),
    min_obstacle_clearance_m: float = 0.85,
) -> List[CameraPose]:
    """Generate diverse, collision-free, spatially-split 6-DoF camera poses."""
    if world_name not in WORLD_CONFIGS:
        raise ValueError(f"Unknown world '{world_name}'. Expected one of {sorted(WORLD_CONFIGS)}")
    cfg = WORLD_CONFIGS[world_name]
    rng = np.random.default_rng(seed)

    grid_z, grid_meta, obstacles = load_terrain_height_grid(ws_root, world_name)
    mesh_pts = None
    if grid_z is None:
        rgb_world, _ = resolve_world_files(ws_root, world_name)
        mesh_pts = parse_dae_terrain_vertices(
            ws_root, rgb_world, ("terreno_lago", "terrain", "hill", "parque")
        )

    xmin, xmax, ymin, ymax = cfg.bounds_xy
    poses: List[CameraPose] = []
    attempts = 0
    max_attempts = max(num_poses * 40, 2000)

    while len(poses) < num_poses and attempts < max_attempts:
        attempts += 1
        x = float(rng.uniform(xmin, xmax))
        y = float(rng.uniform(ymin, ymax))

        # Leave a 1.0 m spatial buffer around split boundaries (0.70 and 0.85 of X)
        x_span = xmax - xmin
        val_edge = xmin + 0.70 * x_span
        test_edge = xmin + 0.85 * x_span
        if abs(x - val_edge) < 1.0 or abs(x - test_edge) < 1.0:
            continue

        hs = sample_height_and_slope(
            x,
            y,
            grid_z=grid_z,
            grid_meta=grid_meta,
            mesh_pts=mesh_pts,
            default_z=cfg.default_ground_z,
        )
        if hs is None:
            continue
        z_ground, dz_dx, dz_dy = hs

        # Keep camera above water surface in lake world
        if cfg.water_level_z is not None and z_ground < cfg.water_level_z + 0.15:
            continue

        # Reject extreme cliff slopes (>28 deg)
        slope_mag = math.hypot(dz_dx, dz_dy)
        if slope_mag > math.tan(math.radians(28.0)):
            continue

        # Reject poses inside rigid obstacle footprints
        if obstacles is not None and len(obstacles) > 0:
            dx_o = obstacles[:, 0] - x
            dy_o = obstacles[:, 1] - y
            radii = obstacles[:, 2] if obstacles.shape[1] >= 3 else np.full(len(obstacles), 0.5)
            if np.any(np.hypot(dx_o, dy_o) < (radii + min_obstacle_clearance_m)):
                continue

        yaw = float(rng.uniform(-math.pi, math.pi))
        # Align camera base pitch/roll roughly with terrain slope + realistic UGV suspension jitter
        slope_forward = dz_dx * math.cos(yaw) + dz_dy * math.sin(yaw)
        slope_left = -dz_dx * math.sin(yaw) + dz_dy * math.cos(yaw)
        base_pitch = -math.atan(slope_forward)
        base_roll = math.atan(slope_left)

        pitch = float(np.clip(base_pitch + rng.uniform(math.radians(-6.0), math.radians(12.0)), -0.35, 0.45))
        roll = float(np.clip(base_roll + rng.uniform(math.radians(-3.0), math.radians(3.0)), -0.25, 0.25))
        cam_h = float(rng.uniform(camera_height_range[0], camera_height_range[1]))
        split = assign_spatial_split(x, y, cfg.bounds_xy)

        poses.append(
            CameraPose(
                pose_id=len(poses),
                world=world_name,
                x=round(x, 4),
                y=round(y, 4),
                z=round(z_ground + cam_h, 4),
                roll=round(roll, 4),
                pitch=round(pitch, 4),
                yaw=round(yaw, 4),
                split=split,
            )
        )

    return poses


def build_camera_rig_sdf(
    *,
    width: int = 640,
    height: int = 480,
    with_noise: bool = True,
    update_rate: float = 15.0,
) -> str:
    """Return SDF XML for a kinematic floating camera rig matching ``3d_camera_link``."""
    noise_xml = (
        """
          <noise>
            <type>gaussian</type>
            <mean>0.0</mean>
            <stddev>0.007</stddev>
          </noise>"""
        if with_noise
        else ""
    )
    return f"""
    <model name="{CAMERA_ENTITY_NAME}">
      <static>false</static>
      <pose>0 0 10 0 0 0</pose>
      <link name="camera_link">
        <gravity>0</gravity>
        <kinematic>1</kinematic>
        <inertial>
          <mass>0.05</mass>
          <inertia>
            <ixx>1e-4</ixx><ixy>0</ixy><ixz>0</ixz>
            <iyy>1e-4</iyy><iyz>0</iyz><izz>1e-4</izz>
          </inertia>
        </inertial>
        <sensor name="semantic_cam" type="depth">
          <always_on>true</always_on>
          <visualize>false</visualize>
          <update_rate>{update_rate:.1f}</update_rate>
          <camera name="ugv_realsense_r200">
            <horizontal_fov>{UGV_CAMERA_HFOV_RAD}</horizontal_fov>
            <image>
              <width>{width}</width>
              <height>{height}</height>
              <format>R8G8B8</format>
            </image>
            <clip>
              <near>{UGV_CAMERA_CLIP_NEAR}</near>
              <far>{UGV_CAMERA_CLIP_FAR}</far>
            </clip>{noise_xml}
          </camera>
          <plugin name="semantic_cam_driver" filename="libgazebo_ros_camera.so">
            <ros>
              <remapping>~/image_raw:={CAMERA_TOPIC}</remapping>
              <remapping>~/depth/image_raw:={CAMERA_DEPTH_TOPIC}</remapping>
            </ros>
            <camera_name>semantic_cam</camera_name>
            <frame_name>3d_camera_link</frame_name>
          </plugin>
        </sensor>
      </link>
    </model>
"""


def build_patched_world_xml(
    world_path: Path,
    *,
    is_tagged: bool,
    width: int = 640,
    height: int = 480,
) -> str:
    """Create a patched world XML string with ``libgazebo_ros_state.so`` and camera rig."""
    text = world_path.read_text(encoding="utf-8")

    # Inject gazebo_ros_state plugin if missing so /set_entity_state is available
    if "libgazebo_ros_state.so" not in text:
        state_plugin = (
            '\n    <plugin name="gazebo_ros_state" filename="libgazebo_ros_state.so">\n'
            "      <ros><namespace>/</namespace></ros>\n"
            "      <update_rate>20.0</update_rate>\n"
            "    </plugin>\n"
        )
        idx = text.rindex("</world>")
        text = text[:idx] + state_plugin + text[idx:]

    if is_tagged:
        # Override scene background to unique cyan (0, 255, 255) and disable shadows so
        # park_tagged's grey lamps (0.7 0.7 0.7) never collide with sky background.
        sky_r, sky_g, sky_b = [c / 255.0 for c in GAZEBO_CUSTOM_SKY_RGB]
        clean_scene = (
            "<scene>\n"
            "      <ambient>0 0 0 1</ambient>\n"
            f"      <background>{sky_r:.4f} {sky_g:.4f} {sky_b:.4f} 1</background>\n"
            "      <shadows>0</shadows>\n"
            "      <origin_visual>0</origin_visual>\n"
            "    </scene>"
        )
        if re.search(r"<scene>.*?</scene>", text, flags=re.S):
            text = re.sub(r"<scene>.*?</scene>", clean_scene, text, count=1, flags=re.S)
        else:
            idx = text.rindex("</world>")
            text = text[:idx] + "\n    " + clean_scene + "\n" + text[idx:]

    cam_sdf = build_camera_rig_sdf(width=width, height=height, with_noise=(not is_tagged))
    idx = text.rindex("</world>")
    text = text[:idx] + cam_sdf + "\n  " + text[idx:]
    return text


def _build_gazebo_env(ws_root: Path) -> Dict[str, str]:
    env = os.environ.copy()
    model_dirs = [
        str(ws_root / "gazebo_models"),
        str(ws_root / "src" / "ugv_main" / "ugv_gazebo" / "models"),
        os.path.expanduser("~/.gazebo/models"),
    ]
    existing = [p for p in env.get("GAZEBO_MODEL_PATH", "").split(":") if p]
    for d in reversed(model_dirs):
        if os.path.isdir(d) and d not in existing:
            existing.insert(0, d)
    env["GAZEBO_MODEL_PATH"] = ":".join(existing)
    env["GAZEBO_MODEL_DATABASE_URI"] = ""
    return env


def _capture_pass_in_gazebo(
    patched_world_xml: str,
    poses: Sequence[CameraPose],
    out_images_dir: Path,
    *,
    ws_root: Path,
    out_depth_dir: Optional[Path] = None,
    settle_sim_sec: float = 0.25,
    frame_timeout_sec: float = 15.0,
) -> List[Path]:
    """Launch headless ``gzserver``, teleport camera through ``poses``, and save PNGs."""
    # Deferred ROS 2 imports so offline unit tests & --dry-run work in .venv_ml without rclpy
    import rclpy
    from gazebo_msgs.msg import EntityState
    from gazebo_msgs.srv import SetEntityState
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Image as RosImage

    out_images_dir.mkdir(parents=True, exist_ok=True)
    if out_depth_dir is not None:
        out_depth_dir.mkdir(parents=True, exist_ok=True)
    fd, tmp_world_path = tempfile.mkstemp(prefix="semantic_collect_", suffix=".world")
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(patched_world_xml)

    env = _build_gazebo_env(ws_root)
    gz_cmd = [
        "gzserver",
        "--verbose",
        tmp_world_path,
        "-s",
        "libgazebo_ros_init.so",
        "-s",
        "libgazebo_ros_factory.so",
    ]
    proc = subprocess.Popen(
        gz_cmd,
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        preexec_fn=os.setsid,
    )

    saved_paths: List[Path] = []
    rclpy.init()

    class _CollectorNode(Node):
        def __init__(self) -> None:
            super().__init__(
                "gazebo_semantic_pair_collector",
                parameter_overrides=[
                    rclpy.parameter.Parameter("use_sim_time", rclpy.Parameter.Type.BOOL, True)
                ],
            )
            self.latest_img: Optional[Tuple[float, np.ndarray]] = None
            self.latest_depth: Optional[Tuple[float, np.ndarray]] = None
            self.create_subscription(RosImage, CAMERA_TOPIC, self._on_img, qos_profile_sensor_data)
            if out_depth_dir is not None:
                self.create_subscription(
                    RosImage, CAMERA_DEPTH_TOPIC, self._on_depth, qos_profile_sensor_data
                )
            self.set_state_cli = self.create_client(SetEntityState, "/set_entity_state")

        def _on_img(self, msg: RosImage) -> None:
            stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
            arr = np.frombuffer(msg.data, dtype=np.uint8).reshape((msg.height, msg.width, 3))
            if msg.encoding.lower() == "bgr8":
                arr = arr[..., ::-1].copy()
            else:
                arr = arr.copy()
            self.latest_img = (stamp, arr)

        def _on_depth(self, msg: RosImage) -> None:
            stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
            if msg.encoding == "32FC1":
                arr = np.frombuffer(msg.data, dtype=np.float32).reshape((msg.height, msg.width)).copy()
            elif msg.encoding == "16UC1":
                arr = (
                    np.frombuffer(msg.data, dtype=np.uint16)
                    .reshape((msg.height, msg.width))
                    .astype(np.float32)
                    / 1000.0
                )
            else:
                return
            self.latest_depth = (stamp, arr)

        def now_s(self) -> float:
            return self.get_clock().now().nanoseconds * 1e-9

        def teleport(self, pose: CameraPose) -> None:
            req = SetEntityState.Request()
            st = EntityState()
            st.name = CAMERA_ENTITY_NAME
            st.reference_frame = "world"
            st.pose.position.x = float(pose.x)
            st.pose.position.y = float(pose.y)
            st.pose.position.z = float(pose.z)
            qx, qy, qz, qw = rpy_to_quat(pose.roll, pose.pitch, pose.yaw)
            st.pose.orientation.x = qx
            st.pose.orientation.y = qy
            st.pose.orientation.z = qz
            st.pose.orientation.w = qw
            req.state = st
            fut = self.set_state_cli.call_async(req)
            rclpy.spin_until_future_complete(self, fut, timeout_sec=10.0)
            if not fut.result() or not fut.result().success:
                raise RuntimeError(f"Failed teleporting {CAMERA_ENTITY_NAME} to pose {pose.pose_id}")

    node = _CollectorNode()
    try:
        if not node.set_state_cli.wait_for_service(timeout_sec=60.0):
            raise RuntimeError("Timed out waiting for /set_entity_state in gzserver.")
        t0 = time.monotonic()
        while node.latest_img is None and (time.monotonic() - t0) < 60.0:
            rclpy.spin_once(node, timeout_sec=0.1)
        if node.latest_img is None:
            raise RuntimeError(f"Timed out waiting for initial image on {CAMERA_TOPIC}.")

        for pose in poses:
            node.teleport(pose)
            target_stamp = node.now_s() + settle_sim_sec
            node.latest_img = None
            node.latest_depth = None
            wall_start = time.monotonic()
            while (time.monotonic() - wall_start) < frame_timeout_sec:
                rclpy.spin_once(node, timeout_sec=0.05)
                img_ok = node.latest_img is not None and node.latest_img[0] >= target_stamp
                depth_ok = out_depth_dir is None or (
                    node.latest_depth is not None and node.latest_depth[0] >= target_stamp
                )
                if img_ok and depth_ok:
                    break
            if node.latest_img is None:
                raise RuntimeError(f"No camera frame received for pose {pose.pose_id}")
            out_path = out_images_dir / f"pose_{pose.pose_id:04d}.png"
            Image.fromarray(node.latest_img[1]).save(out_path)
            if out_depth_dir is not None and node.latest_depth is not None:
                np.save(out_depth_dir / f"pose_{pose.pose_id:04d}.npy", node.latest_depth[1])
            saved_paths.append(out_path)
    finally:
        node.destroy_node()
        rclpy.shutdown()
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            proc.wait(timeout=10.0)
        except Exception:  # noqa: BLE001
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except Exception:  # noqa: BLE001
                pass
        Path(tmp_world_path).unlink(missing_ok=True)

    return saved_paths


def collect_world_pairs(
    ws_root: Path,
    out_root: Path,
    world_name: str,
    *,
    num_poses: int = 120,
    width: int = 640,
    height: int = 480,
    seed: int = 42,
    dry_run: bool = False,
) -> Dict[str, object]:
    """Run two-pass RGB + tagged semantic mask collection for a single Gazebo world."""
    rgb_world, tagged_world = resolve_world_files(ws_root, world_name)
    poses = generate_camera_poses(ws_root, world_name, num_poses=num_poses, seed=seed)
    rgb_xml = build_patched_world_xml(rgb_world, is_tagged=False, width=width, height=height)
    tagged_xml = build_patched_world_xml(tagged_world, is_tagged=True, width=width, height=height)

    world_out = out_root / world_name
    world_out.mkdir(parents=True, exist_ok=True)
    poses_json = world_out / "poses.json"
    poses_json.write_text(json.dumps([asdict(p) for p in poses], indent=2), encoding="utf-8")

    splits: Dict[str, List[str]] = {"train": [], "val": [], "test": []}
    for p in poses:
        splits[p.split].append(f"pose_{p.pose_id:04d}.png")
    (world_out / "splits.json").write_text(json.dumps(splits, indent=2), encoding="utf-8")

    summary: Dict[str, object] = {
        "world": world_name,
        "rgb_world": str(rgb_world),
        "tagged_world": str(tagged_world),
        "num_poses": len(poses),
        "split_counts": {k: len(v) for k, v in splits.items()},
        "dry_run": dry_run,
    }
    if dry_run:
        summary["rgb_xml_bytes"] = len(rgb_xml)
        summary["tagged_xml_bytes"] = len(tagged_xml)
        return summary

    rgb_dir = world_out / "rgb"
    tagged_dir = world_out / "tagged_rgb"
    depth_dir = world_out / "depth"
    mask_dir = world_out / "mask"
    vis_dir = world_out / "mask_vis"
    mask_dir.mkdir(parents=True, exist_ok=True)
    vis_dir.mkdir(parents=True, exist_ok=True)

    _capture_pass_in_gazebo(rgb_xml, poses, rgb_dir, ws_root=ws_root)
    tagged_paths = _capture_pass_in_gazebo(
        tagged_xml, poses, tagged_dir, ws_root=ws_root, out_depth_dir=depth_dir
    )

    cfg = WORLD_CONFIGS[world_name]
    for tp in tagged_paths:
        tagged_arr = np.asarray(Image.open(tp).convert("RGB"), dtype=np.uint8)
        depth_p = depth_dir / f"{tp.stem}.npy"
        depth_arr = np.load(depth_p) if depth_p.is_file() else None
        mask = gazebo_rgb_to_unified(
            tagged_arr,
            depth_m=depth_arr,
            sky_rgb=GAZEBO_CUSTOM_SKY_RGB,
            black_is_obstacle=cfg.black_is_obstacle,
        )
        Image.fromarray(mask, mode="L").save(mask_dir / tp.name)
        Image.fromarray(colorize_mask(mask), mode="RGB").save(vis_dir / tp.name)

    summary["captured_pairs"] = len(tagged_paths)
    return summary


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    default_ws = Path(__file__).resolve().parents[3]
    parser = argparse.ArgumentParser(
        description="Collect 1:1 pixel-aligned (RGB, 7-class mask) pairs across Gazebo worlds."
    )
    parser.add_argument(
        "--worlds",
        nargs="+",
        default=["forest", "hill", "park", "lake"],
        choices=sorted(WORLD_CONFIGS.keys()),
        help="Worlds to capture.",
    )
    parser.add_argument("--ws-root", type=Path, default=default_ws, help="Path to ugv_ws root.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=default_ws / "datasets" / "gazebo_sim",
        help="Output directory for gazebo_sim dataset.",
    )
    parser.add_argument("--num-poses", type=int, default=120, help="Poses per world.")
    parser.add_argument("--width", type=int, default=640, help="Image width.")
    parser.add_argument("--height", type=int, default=480, help="Image height.")
    parser.add_argument("--seed", type=int, default=42, help="RNG seed for pose sampling.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Generate poses and verify world XML patching without launching Gazebo.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    results = []
    for idx, world in enumerate(args.worlds):
        res = collect_world_pairs(
            args.ws_root,
            args.out_dir,
            world,
            num_poses=args.num_poses,
            width=args.width,
            height=args.height,
            seed=args.seed + idx * 1000,
            dry_run=args.dry_run,
        )
        results.append(res)
    print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
