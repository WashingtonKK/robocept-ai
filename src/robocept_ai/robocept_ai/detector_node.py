"""
Object detection ROS 2 node.

Subscribes to camera images, runs an ML model, and publishes
Detection2DArray messages. Optionally publishes an annotated
overlay image for visualization.
"""

import time

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from vision_msgs.msg import (
    Detection2D,
    Detection2DArray,
    ObjectHypothesisWithPose,
)
from cv_bridge import CvBridge


class DetectorNode(Node):

    def __init__(self):
        super().__init__('detector_node')

        # Parameters.
        self.declare_parameter('model_path', '')
        self.declare_parameter('model_type', 'onnx')
        self.declare_parameter('confidence_threshold', 0.5)
        self.declare_parameter('input_width', 640)
        self.declare_parameter('input_height', 640)
        self.declare_parameter('class_names_file', '')
        self.declare_parameter('publish_overlay', False)
        self.declare_parameter('inference_rate_hz', 10.0)

        self.model_path = self.get_parameter('model_path').value
        self.model_type = self.get_parameter('model_type').value
        self.conf_threshold = self.get_parameter('confidence_threshold').value
        self.input_w = self.get_parameter('input_width').value
        self.input_h = self.get_parameter('input_height').value
        self.class_names_file = self.get_parameter('class_names_file').value
        self.publish_overlay = self.get_parameter('publish_overlay').value
        self.inference_rate = self.get_parameter('inference_rate_hz').value

        self.bridge = CvBridge()
        self.runner = None
        self.last_inference_time = 0.0
        self.min_interval = 1.0 / max(self.inference_rate, 1.0)

        # Load class names.
        self.class_names = self._load_class_names()

        # Load model.
        if self.model_path:
            self._load_model()
        else:
            self.get_logger().warn(
                'No model_path configured. '
                'Detector will publish empty detections. '
                'Set model_path in config/detector.yaml.'
            )

        # Publishers.
        self.det_pub = self.create_publisher(
            Detection2DArray, '/robocept/detections', 10,
        )
        if self.publish_overlay:
            self.overlay_pub = self.create_publisher(
                Image, '/robocept/ai/overlay', 10,
            )

        # Subscriber.
        self.image_sub = self.create_subscription(
            Image, '/robocept/camera/color/image_raw',
            self._image_callback, 10,
        )

        self.get_logger().info('Detector node started.')

    def _load_class_names(self) -> list[str]:
        if not self.class_names_file:
            return []
        try:
            with open(self.class_names_file, 'r') as f:
                return [line.strip() for line in f if line.strip()]
        except FileNotFoundError:
            self.get_logger().warn(
                f'Class names file not found: {self.class_names_file}'
            )
            return []

    def _load_model(self):
        from robocept_ai.model_runner import OnnxRunner, TfliteRunner

        if self.model_type == 'onnx':
            self.runner = OnnxRunner(
                self.model_path, self.class_names,
                self.conf_threshold, self.input_w, self.input_h,
            )
        elif self.model_type == 'tflite':
            self.runner = TfliteRunner(
                self.model_path, self.class_names,
                self.conf_threshold, self.input_w, self.input_h,
            )
        else:
            self.get_logger().error(
                f'Unknown model_type: {self.model_type}. '
                'Supported: onnx, tflite'
            )
            return

        try:
            self.runner.load()
            self.get_logger().info(
                f'Loaded {self.model_type} model from {self.model_path}'
            )
        except Exception as e:
            self.get_logger().error(f'Failed to load model: {e}')
            self.runner = None

    def _image_callback(self, msg: Image):
        # Rate limit inference.
        now = time.monotonic()
        if now - self.last_inference_time < self.min_interval:
            return
        self.last_inference_time = now

        # Convert ROS Image → OpenCV BGR.
        try:
            cv_image = self.bridge.imgmsg_to_cv2(msg, 'bgr8')
        except Exception as e:
            self.get_logger().error(
                f'cv_bridge conversion failed: {e}',
                throttle_duration_sec=5.0,
            )
            return

        img_h, img_w = cv_image.shape[:2]

        # Run inference.
        det_array = Detection2DArray()
        det_array.header = msg.header

        if self.runner is not None:
            detections = self.runner.detect(cv_image)
            for det in detections:
                d2d = Detection2D()
                d2d.header = msg.header

                hyp = ObjectHypothesisWithPose()
                hyp.hypothesis.class_id = str(det.class_id)
                hyp.hypothesis.score = det.confidence
                d2d.results.append(hyp)

                # Convert normalized coords to pixel coords for bbox.
                cx = (det.x_min + det.x_max) / 2.0
                cy = (det.y_min + det.y_max) / 2.0
                w = det.x_max - det.x_min
                h = det.y_max - det.y_min
                d2d.bbox.center.position.x = cx * img_w
                d2d.bbox.center.position.y = cy * img_h
                d2d.bbox.size_x = w * img_w
                d2d.bbox.size_y = h * img_h

                det_array.detections.append(d2d)

        self.det_pub.publish(det_array)

        # Optional overlay.
        if self.publish_overlay and self.runner is not None:
            self._publish_overlay(cv_image, detections, msg.header)

    def _publish_overlay(self, image, detections, header):
        import cv2
        for det in detections:
            img_h, img_w = image.shape[:2]
            x1 = int(det.x_min * img_w)
            y1 = int(det.y_min * img_h)
            x2 = int(det.x_max * img_w)
            y2 = int(det.y_max * img_h)
            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
            label = f'{det.class_name} {det.confidence:.2f}'
            cv2.putText(
                image, label, (x1, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1,
            )
        overlay_msg = self.bridge.cv2_to_imgmsg(image, 'bgr8')
        overlay_msg.header = header
        self.overlay_pub.publish(overlay_msg)


def main(args=None):
    rclpy.init(args=args)
    node = DetectorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
