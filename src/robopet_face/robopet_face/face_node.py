"""
Face recognition node for RoboPet (F1Tenth).

Finds faces in the RealSense colour image (YuNet), turns each one into a
128-number fingerprint (SFace) and names it with an SVM trained on our
recorded faces (embeddings.npz from tools/face_training/extract_embeddings.py).

The SVM is trained here at startup from embeddings.npz instead of loading
face_classifier.joblib, so it works even if the car's scikit-learn version
differs from the laptop's. Training takes about a second.

Topics:
    Subscribes: /camera/camera/color/image_raw (sensor_msgs/Image)
    Publishes:  /face/name (std_msgs/String): name of the most confident face,
                    "unknown", or "none" when no face is seen
                /face/annotated (sensor_msgs/Image): colour image with boxes and names

Parameters:
    face_dir: folder holding models/ and data/embeddings.npz (default ~/robopet_face)
    min_conf: below this SVM probability the face is called "unknown" (default 0.7)
    every_n: process every Nth frame to save CPU (default 3)

Usage:
    ros2 run robopet_face face_node
    ros2 run robopet_face face_node --ros-args -p face_dir:=/home/user/robopet_face
"""

import os
from typing import List, Optional

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from std_msgs.msg import String
from cv_bridge import CvBridge
from sklearn.svm import SVC

# YuNet settings: score threshold and non-maximum suppression threshold
DETECT_SCORE = 0.9
DETECT_NMS = 0.3


class FaceNode(Node):
    """
    Detect and name faces in the colour camera feed.

    Attributes:
        bridge: CvBridge for Image -> numpy conversion.
        detector: YuNet face detector (where is a face?).
        recognizer: SFace model (face -> 128-number fingerprint).
        clf: SVM that maps a fingerprint to a person's name.
        frame_count: Number of colour frames received.
        last_name: Last published name, to log only when it changes.
    """
    def __init__(self) -> None:
        super().__init__('face_node')

        self.declare_parameter('face_dir', os.path.expanduser('~/robopet_face'))
        self.declare_parameter('min_conf', 0.7)
        self.declare_parameter('every_n', 3)
        face_dir = self.get_parameter('face_dir').value
        self.min_conf = self.get_parameter('min_conf').value
        self.every_n = self.get_parameter('every_n').value

        self.bridge = CvBridge()
        self.frame_count = 0
        self.last_name = None

        # Input size is set per frame in image_callback, so (0, 0) here
        self.detector = cv2.FaceDetectorYN.create(
            os.path.join(face_dir, 'models', 'face_detection_yunet_2023mar.onnx'),
            '', (0, 0), DETECT_SCORE, DETECT_NMS)
        self.recognizer = cv2.FaceRecognizerSF.create(
            os.path.join(face_dir, 'models', 'face_recognition_sface_2021dec.onnx'), '')

        # Train the classifier from the saved fingerprints (same as train_classifier.py)
        data = np.load(os.path.join(face_dir, 'data', 'embeddings.npz'))
        feats = data['feats'] / np.linalg.norm(data['feats'], axis=1, keepdims=True)
        self.clf = SVC(kernel='linear', probability=True)
        self.clf.fit(feats, data['people'])

        self.name_publisher = self.create_publisher(String, '/face/name', 10)
        self.image_publisher = self.create_publisher(Image, '/face/annotated', 10)

        # Same topic and QoS as lap_counter_node
        self.image_subscription = self.create_subscription(
            Image,
            '/camera/camera/color/image_raw',
            self.image_callback,
            qos_profile_sensor_data
        )

        self.get_logger().info(
            f"Face Node started. People: {list(self.clf.classes_)}, "
            f"{len(feats)} training faces.")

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
        if faces is not None:
            for f in faces:
                name, conf = self.classify(frame, f)
                self.draw(frame, f, name, conf)
                if conf > best_conf:
                    best_name, best_conf = name, conf

        self.name_publisher.publish(String(data=best_name))

        out = self.bridge.cv2_to_imgmsg(frame, encoding='bgr8')
        out.header = msg.header
        self.image_publisher.publish(out)

        if best_name != self.last_name:
            self.get_logger().info(f"face: {best_name} ({best_conf:.2f})")
            self.last_name = best_name

    def classify(self, frame: np.ndarray, face: np.ndarray):
        """
        Name one detected face.

        Args:
            frame: BGR image.
            face: One YuNet row (box, 5 landmarks, score).

        Returns:
            (name, confidence); name is "unknown" when confidence < min_conf.
        """
        # Same steps as training: align, fingerprint, scale to length 1
        aligned = self.recognizer.alignCrop(frame, face)
        feat = self.recognizer.feature(aligned).flatten()
        feat = feat / np.linalg.norm(feat)

        probs = self.clf.predict_proba([feat])[0]
        best = int(probs.argmax())
        name = self.clf.classes_[best] if probs[best] >= self.min_conf else 'unknown'
        return str(name), float(probs[best])

    def draw(self, frame: np.ndarray, face: np.ndarray, name: str, conf: float) -> None:
        """
        Draw a box and label on the frame (green = known, red = unknown).

        Args:
            frame: BGR image, drawn on in place.
            face: One YuNet row.
            name: Predicted name.
            conf: Classifier probability.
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
