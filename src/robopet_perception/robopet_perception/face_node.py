"""
Face recognition node for RoboPet (F1Tenth).

Finds faces in the RealSense colour image (YuNet), turns each one into a
128-number embedding (SFace) and names it with our softmax classifier
(models/face_classifier.npz, trained by tools/face_training/train_classifier.py).
A face too far from that person's average embedding is called "unknown".
Uses only numpy, so scikit-learn is not needed on the car.

Topics:
    Subscribes: /camera/camera/color/image_raw (sensor_msgs/Image)
    Publishes:  /face/name (std_msgs/String): name of the most confident face,
                    "unknown", or "none" when no face is seen
                /face/annotated (sensor_msgs/Image): colour image with boxes and names
                /face/detections (std_msgs/String): JSON with the frame stamp and, per face,
                    name, name_conf (softmax probability of that person), face_conf
                    (YuNet score that it is a face) and box [x, y, w, h] in image pixels

Parameters:
    face_dir: folder holding models/ (default: this package's installed share folder)
    min_conf: below this cosine similarity the face is called "unknown" (default 0.4)
    every_n: process every Nth frame to save CPU (default 3)
"""

import json
import os
from typing import List, Optional, Tuple

import cv2
import rclpy

from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
import numpy as np
from ament_index_python.packages import get_package_share_directory

from sensor_msgs.msg import Image
from std_msgs.msg import String
from cv_bridge import CvBridge

# YuNet minimum face score (0-1)
DETECT_SCORE = 0.9

# YuNet non-maximum suppression threshold, merges overlapping boxes
DETECT_NMS = 0.3

class FaceNode(Node):
    """
    Detect and name faces in the RealSense colour image.

    Attributes:
        bridge: CvBridge for Image -> numpy conversion.
        detector: YuNet face detector.
        recognizer: SFace model (face -> 128-number embedding).
        W: Softmax weights, one row per person.
        b: Softmax biases, one per person.
        names: Person names, one per row of W.
        centroids: Each person's average embedding, scaled to length 1.
        frame_count: Number of colour frames received.
        last_name: Last published name.
    """
    def __init__(self) -> None:
        super().__init__('face_node')

        self.declare_parameter('face_dir', get_package_share_directory('robopet_perception'))
        self.declare_parameter('min_conf', 0.4)
        self.declare_parameter('every_n', 3)
        face_dir = self.get_parameter('face_dir').value
        self.min_conf = self.get_parameter('min_conf').value
        self.every_n = self.get_parameter('every_n').value

        self.bridge = CvBridge()
        self.frame_count = 0
        self.last_name = None

        # Input size is set per frame in image_callback, so (0, 0) here
        self.detector = cv2.FaceDetectorYN.create(
            os.path.join(face_dir, 'models', 'face_detection_yunet_2022mar.onnx'),
            '', (0, 0), DETECT_SCORE, DETECT_NMS)
        self.recognizer = cv2.FaceRecognizerSF.create(
            os.path.join(face_dir, 'models', 'face_recognition_sface_2021dec.onnx'), '')

        # Trained softmax weights and each person's average embedding
        clf = np.load(os.path.join(face_dir, 'models', 'face_classifier.npz'))
        self.W = clf['W']
        self.b = clf['b']
        self.names = clf['names'].tolist()
        self.centroids = clf['centroids']

        # Publisher for the name of the most confident face
        self.name_publisher = self.create_publisher(
            String,
            '/face/name',
            10
        )

        # Publisher for the colour image with boxes and names drawn on
        self.image_publisher = self.create_publisher(
            Image,
            '/face/annotated',
            10
        )

        # Publisher for every face's name, scores and box, used to match faces to bodies
        self.detections_publisher = self.create_publisher(
            String,
            '/face/detections',
            10
        )

        # Subscription for the RGB feed. Sensor QoS matches either a reliable
        # or a best-effort camera driver.
        self.image_subscription = self.create_subscription(
            Image,
            '/camera/camera/color/image_raw',
            self.image_callback,
            qos_profile_sensor_data
        )

        self.get_logger().info(
            f"Face Node started. People: {self.names}")

    def image_callback(self, msg: Image) -> None:
        """
        Detect, name and draw every face in one colour frame (every Nth frame).

        Args:
            msg: Incoming colour image.
        """
        self.frame_count += 1
        if self.frame_count % self.every_n != 0:
            return

        try:
            frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        except Exception as e:
            self.get_logger().error(f"Failed to convert colour frame: {e}")
            return

        h, w = frame.shape[:2]
        self.detector.setInputSize((w, h))
        _, faces = self.detector.detect(frame)

        best_name, best_conf = 'none', 0.0
        results = []
        detections = []
        if faces is not None:
            for f in faces:
                name, conf = self.classify(frame, f)
                self.draw(frame, f, name, conf)
                detections.append((f, name, conf))

                results.append(f"{name} (name_conf {conf:.2f}, face_conf {f[14]:.2f})")
                if conf > best_conf:
                    best_name, best_conf = name, conf

        self.name_publisher.publish(String(data=best_name))
        self.publish_detections(msg, detections)

        out = self.bridge.cv2_to_imgmsg(frame, encoding='bgr8')
        out.header = msg.header
        self.image_publisher.publish(out)

        # Log every face each frame; log "none" only once when faces disappear
        if results:
            self.get_logger().info("faces: " + ", ".join(results))
        elif self.last_name != 'none':
            self.get_logger().info("faces: none")
        self.last_name = best_name

    def publish_detections(self, msg: Image,
                           detections: List[Tuple[np.ndarray, str, float]]) -> None:
        """
        Publish every face in the frame as JSON. An empty list means no faces.

        Args:
            msg: Colour image the faces came from (its stamp is copied).
            detections: (YuNet row, name, confidence) for each face.
        """
        faces = []
        for f, name, conf in detections:
            faces.append({
                'name': name,
                'name_conf': round(conf, 3),
                'face_conf': round(float(f[14]), 3),
                'box': [int(v) for v in f[0:4]],
            })

        data = {
            'stamp': {'sec': msg.header.stamp.sec, 'nanosec': msg.header.stamp.nanosec},
            'faces': faces,
        }
        self.detections_publisher.publish(String(data=json.dumps(data)))

    def classify(self, frame: np.ndarray, face: np.ndarray) -> Tuple[str, float]:
        """
        Name one detected face.

        Args:
            frame: Colour frame (uint8, BGR).
            face: One YuNet row (box, 5 landmarks, score).

        Returns:
            (name, softmax probability); name is "unknown" when the cosine
            similarity to that person's average embedding is below min_conf.
        """
        # Same steps as training: align, embed, scale to length 1
        aligned = self.recognizer.alignCrop(frame, face)
        feat = self.recognizer.feature(aligned).flatten()
        feat = feat / np.linalg.norm(feat)

        z = self.W @ feat + self.b
        probs = np.exp(z - z.max())
        probs /= probs.sum()
        best = int(probs.argmax())

        # Softmax always picks someone, so reject faces far from that person
        sim = float(self.centroids[best] @ feat)
        name = self.names[best] if sim >= self.min_conf else 'unknown'
        return str(name), float(probs[best])

    def draw(self, frame: np.ndarray, face: np.ndarray, name: str, conf: float) -> None:
        """
        Draw a box and label on the frame (green = known, red = unknown).

        Args:
            frame: Colour frame, drawn on in place.
            face: One YuNet row.
            name: Predicted name.
            conf: Softmax probability of the predicted person.
        """
        x, y, bw, bh = face[0:4].astype(int)
        colour = (0, 0, 255) if name == 'unknown' else (0, 255, 0)
        cv2.rectangle(frame, (x, y), (x + bw, y + bh), colour, 2)
        cv2.putText(frame, f"{name} {conf:.2f}", (x, y - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, colour, 2)


def main(args: Optional[List[str]] = None) -> None:
    rclpy.init(args=args)
    face_node = FaceNode()

    rclpy.spin(face_node)
    face_node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
