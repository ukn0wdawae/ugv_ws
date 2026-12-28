"""Lean ROS 2 semantic traversability segmentation node (zero PyTorch import!).

Designed to run via ``/root/ugv_ws/.venv_ml/bin/python`` using TensorRT 10.x or ONNX Runtime
via ``offroad_ml.deploy.runtime.create_segmenter`` (plus a CPU-only ``'mock'`` backend for
offline CI/unit testing without a GPU).

Subscribes
  <image_topic>   sensor_msgs/Image  (default /camera/image_raw, rgb8/bgr8/rgba8/bgra8)
Publishes
  <mask_topic>    sensor_msgs/Image  (default /semantic_traversability/mask, 8UC2:
                                      ch0=class_id [0..6], ch1=uint8(conf*255),
                                      preserving exact input header.stamp & header.frame_id)
  <overlay_topic> sensor_msgs/Image  (default /semantic_traversability/overlay, rgb8,
                                      lazy: computed & published only when subscribed)
"""

from __future__ import annotations

import array
import os
import sys
import time
from typing import Optional, Tuple

import numpy as np

from .semantic_fusion import (
    SEM_NUM_CLASSES,
    SEM_PALETTE_RGB,
    SEM_SKY_VOID,
    SEM_SMOOTH_TRAIL,
    SEM_TRAVERSABLE_GROUND,
    pack_semantic_mask_8uc2,
)


# =============================================================================
# Pure-NumPy ROS Image <-> NumPy helpers (zero cv_bridge dependency)
# =============================================================================


def ros_image_to_numpy(
    data,
    height: int,
    width: int,
    step: int,
    encoding: str,
) -> Tuple[np.ndarray, str]:
    """Decode a ROS ``sensor_msgs/Image`` payload into ``(image uint8 [H, W, C], input_format)``.

    Returns ``input_format`` compatible with ``offroad_ml.deploy.runtime.BaseSegmenter``
    (``'rgb'``, ``'bgr'``, ``'rgba'``, or ``'bgra'``).
    """
    enc = str(encoding).lower()
    enc_map = {
        'rgb8': (3, 'rgb'),
        'bgr8': (3, 'bgr'),
        'rgba8': (4, 'rgba'),
        'bgra8': (4, 'bgra'),
        '8uc3': (3, 'bgr'),
        '8uc4': (4, 'bgra'),
    }
    if enc not in enc_map:
        raise ValueError(f'Unsupported sensor_msgs/Image encoding {encoding!r}')
    channels, fmt = enc_map[enc]
    h, w = int(height), int(width)
    row_step = int(step) if step and int(step) > 0 else w * channels
    raw = bytes(data) if not isinstance(data, (bytes, bytearray, memoryview, np.ndarray)) else data
    buf = np.frombuffer(raw, dtype=np.uint8)
    need = h * row_step
    if buf.size < need:
        raise ValueError(f'Image buffer too small: {buf.size} B < {need} B ({h}x{w}x{channels}, step={row_step})')
    rows = buf[:need].reshape(h, row_step)
    img = np.ascontiguousarray(rows[:, :w * channels].reshape(h, w, channels), dtype=np.uint8)
    return img, fmt


def render_semantic_overlay(
    image: np.ndarray,
    class_ids: np.ndarray,
    *,
    input_format: str = 'rgb',
    alpha: float = 0.45,
) -> np.ndarray:
    """Alpha-blend an RGB/BGR input image with the unified 7-class palette -> ``(H, W, 3)`` RGB uint8."""
    fmt = input_format.lower()
    if fmt in ('bgr', 'bgra'):
        rgb = image[..., 2::-1]
    else:
        rgb = image[..., :3]
    clipped = np.clip(class_ids, 0, SEM_NUM_CLASSES - 1).astype(np.intp)
    color = SEM_PALETTE_RGB[clipped]
    a = float(np.clip(alpha, 0.0, 1.0))
    blended = (1.0 - a) * rgb.astype(np.float32) + a * color.astype(np.float32)
    return np.ascontiguousarray(np.clip(np.rint(blended), 0.0, 255.0), dtype=np.uint8)


# =============================================================================
# CPU-only Mock Segmenter (for CI & offline tests without GPU)
# =============================================================================


class MockSegmenter:
    """Lightweight CPU-only mock segmenter matching ``BaseSegmenter.predict_full``."""

    def __init__(self, mock_class_id: int = -1, mock_confidence: float = 0.90) -> None:
        self.backend_name = 'mock'
        self.mock_class_id = int(mock_class_id)
        self.mock_confidence = float(np.clip(mock_confidence, 0.0, 1.0))

    def predict_mask(
        self,
        image: np.ndarray,
        *,
        input_format: str = 'rgb',
        output_size: Optional[Tuple[int, int]] = None,
    ) -> Tuple[np.ndarray, np.ndarray, float]:
        t0 = time.perf_counter()
        h, w = output_size if output_size is not None else (int(image.shape[0]), int(image.shape[1]))
        if 0 <= self.mock_class_id < SEM_NUM_CLASSES:
            cls = np.full((h, w), self.mock_class_id, dtype=np.uint8)
        else:
            # Deterministic horizon split: sky (top 1/3), traversable_ground (mid), smooth_trail (bottom 1/3)
            cls = np.full((h, w), SEM_TRAVERSABLE_GROUND, dtype=np.uint8)
            cls[: h // 3, :] = SEM_SKY_VOID
            cls[(2 * h) // 3 :, :] = SEM_SMOOTH_TRAIL
        conf = np.full((h, w), self.mock_confidence, dtype=np.float32)
        elapsed_ms = (time.perf_counter() - t0) * 1e3
        return cls, conf, elapsed_ms

    def close(self) -> None:
        pass


def _ensure_offroad_ml_importable() -> None:
    """Ensure ``offroad_ml`` is on ``sys.path`` if not already editable-installed."""
    try:
        import offroad_ml  # noqa: F401
        return
    except ImportError:
        pass
    candidates = [
        '/root/ugv_ws/offroad_traversability_ml',
        os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..', '..', 'offroad_traversability_ml')),
    ]
    for path in candidates:
        if os.path.isdir(os.path.join(path, 'offroad_ml')) and path not in sys.path:
            sys.path.insert(0, path)
            return


def build_runtime_segmenter(
    backend: str,
    model_path: str = '',
    *,
    input_size: Optional[Tuple[int, int]] = None,
    mock_class_id: int = -1,
):
    """Instantiate either :class:`MockSegmenter` or ``offroad_ml.deploy.runtime.create_segmenter``."""
    b = str(backend).strip().lower()
    if b == 'mock':
        return MockSegmenter(mock_class_id=mock_class_id)
    if not model_path:
        raise ValueError(f'model_path must be set for semantic backend {backend!r}')
    _ensure_offroad_ml_importable()
    from offroad_ml.deploy.runtime import create_segmenter

    kwargs = {}
    if input_size is not None:
        kwargs['input_size'] = input_size
    return create_segmenter(b, model_path, **kwargs)


def run_segmenter_on_frame(
    segmenter,
    image: np.ndarray,
    *,
    input_format: str = 'rgb',
    output_size: Optional[Tuple[int, int]] = None,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Run either ``MockSegmenter`` or an ``offroad_ml`` ``BaseSegmenter`` on one frame."""
    if hasattr(segmenter, 'predict_mask'):
        return segmenter.predict_mask(image, input_format=input_format, output_size=output_size)
    res = segmenter.predict_full(
        image,
        input_format=input_format,
        output_size=output_size,
        return_logits=False,
    )
    return res.class_ids, res.confidence, float(res.inference_ms)


# =============================================================================
# ROS 2 Node
# =============================================================================


def _build_node_class():
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import QoSDurabilityPolicy, QoSProfile, QoSReliabilityPolicy, qos_profile_sensor_data
    from sensor_msgs.msg import Image

    class SemanticSegmentationNode(Node):
        def __init__(self):
            super().__init__('semantic_segmentation')
            d = self.declare_parameter
            self.image_topic = str(d('image_topic', '/camera/image_raw').value)
            self.mask_topic = str(d('mask_topic', '/semantic_traversability/mask').value)
            self.overlay_topic = str(d('overlay_topic', '/semantic_traversability/overlay').value)
            self.backend = str(d('backend', 'tensorrt_fp16').value)
            self.model_path = str(d('model_path', '').value)
            self.max_fps = max(0.1, float(d('max_fps', 6.0).value))
            self.overlay_alpha = float(d('overlay_alpha', 0.45).value)
            self.mock_class_id = int(d('mock_class_id', -1).value)
            in_h = int(d('input_height', 0).value)
            in_w = int(d('input_width', 0).value)
            input_size = (in_h, in_w) if (in_h > 0 and in_w > 0) else None

            self._min_period = 1.0 / self.max_fps
            self._last_infer_mono = 0.0
            self._window_start = time.monotonic()
            self._window_lat_ms = []
            self._total_frames = 0

            self.segmenter = build_runtime_segmenter(
                self.backend,
                self.model_path,
                input_size=input_size,
                mock_class_id=self.mock_class_id,
            )

            pub_qos = QoSProfile(
                depth=2,
                reliability=QoSReliabilityPolicy.RELIABLE,
                durability=QoSDurabilityPolicy.VOLATILE,
            )
            self.pub_mask = self.create_publisher(Image, self.mask_topic, pub_qos)
            self.pub_overlay = self.create_publisher(Image, self.overlay_topic, pub_qos)
            self.sub_img = self.create_subscription(
                Image, self.image_topic, self.on_image, qos_profile_sensor_data
            )
            self.create_timer(10.0, self._report_status)
            self.get_logger().info(
                f'semantic_segmentation ready: backend={self.backend}, model={self.model_path or "<mock>"}, '
                f'max_fps={self.max_fps:.1f}, sub={self.image_topic} -> pub={self.mask_topic}'
            )

        def on_image(self, msg: Image) -> None:
            now = time.monotonic()
            if (now - self._last_infer_mono) < self._min_period:
                return
            self._last_infer_mono = now

            try:
                img, fmt = ros_image_to_numpy(msg.data, msg.height, msg.width, msg.step, msg.encoding)
                cls_ids, conf, infer_ms = run_segmenter_on_frame(
                    self.segmenter,
                    img,
                    input_format=fmt,
                    output_size=(int(msg.height), int(msg.width)),
                )
            except Exception as exc:
                self.get_logger().error(f'Semantic inference failed: {exc}', throttle_duration_sec=5.0)
                return

            packed = pack_semantic_mask_8uc2(cls_ids, conf)
            mask_msg = Image()
            mask_msg.header = msg.header  # exact input stamp & frame_id
            mask_msg.height = int(packed.shape[0])
            mask_msg.width = int(packed.shape[1])
            mask_msg.encoding = '8UC2'
            mask_msg.is_bigendian = False
            mask_msg.step = int(packed.shape[1] * 2)
            mask_msg.data = array.array('B', packed.tobytes())
            self.pub_mask.publish(mask_msg)

            if self.pub_overlay.get_subscription_count() > 0:
                ov = render_semantic_overlay(img, cls_ids, input_format=fmt, alpha=self.overlay_alpha)
                ov_msg = Image()
                ov_msg.header = msg.header
                ov_msg.height = int(ov.shape[0])
                ov_msg.width = int(ov.shape[1])
                ov_msg.encoding = 'rgb8'
                ov_msg.is_bigendian = False
                ov_msg.step = int(ov.shape[1] * 3)
                ov_msg.data = array.array('B', ov.tobytes())
                self.pub_overlay.publish(ov_msg)

            self._total_frames += 1
            self._window_lat_ms.append(float(infer_ms))

        def _report_status(self) -> None:
            now = time.monotonic()
            dt = max(now - self._window_start, 1e-6)
            n = len(self._window_lat_ms)
            if n == 0:
                self.get_logger().info(
                    f'[semantic_segmentation] backend={self.backend} frames=0 total={self._total_frames} '
                    f'(waiting on {self.image_topic})'
                )
            else:
                arr = np.asarray(self._window_lat_ms, dtype=np.float64)
                fps = n / dt
                mean_ms = float(np.mean(arr))
                p95_ms = float(np.percentile(arr, 95))
                self.get_logger().info(
                    f'[semantic_segmentation] backend={self.backend} fps={fps:.2f} '
                    f'infer_ms mean={mean_ms:.2f} p95={p95_ms:.2f} frames={self._total_frames}'
                )
            self._window_lat_ms.clear()
            self._window_start = now

        def destroy_node(self):
            if getattr(self, 'segmenter', None) is not None:
                try:
                    self.segmenter.close()
                except Exception:
                    pass
                self.segmenter = None
            return super().destroy_node()

    return SemanticSegmentationNode, rclpy


def main(args=None):
    from rclpy._rclpy_pybind11 import RCLError
    from rclpy.executors import ExternalShutdownException

    SemanticSegmentationNode, rclpy = _build_node_class()
    rclpy.init(args=args)
    node = SemanticSegmentationNode()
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
