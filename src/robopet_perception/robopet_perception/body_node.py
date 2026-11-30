"""
Body node for RoboPet (F1Tenth): body detection + owner tracking, using face_node's results.

face_node recognises faces (YuNet + SFace + SVM) and publishes them on /face/detections.
This node does the rest, on every processed colour frame:
  1. Bodies: YOLOv8n finds people (works from any side, no face needed).
  2. Faces from face_node: each face (name, scores, box) is attached to the body box that
     contains it. face_node runs on every 3rd frame, so its newest result (up to face_max_age
     old, matched by the image timestamp) is used.
  3. Owner tracking. owner_node decides WHO the owner is (/owner/name); this node finds them:
       - nothing is followed until owner_node names someone.
       - once face_node names the owner in LOCK_FRAMES results in a row, the body containing
         that face is followed (state FACE). When owner_node names someone new, the old track
         is dropped and the new owner is locked onto the same way.
       - when the face can't be recognised (turned away, too far, "unknown", no face at all),
         the owner is the body that matches the owner's clothes colours and is closest to where
         a Kalman filter predicts the owner (state BODY). The car's own motion (from /odom) is
         removed from that prediction.
       - a face face_node names as SOMEONE ELSE we know is never taken as the owner.
  4. Output for fsm_node: bearing and range of the CENTRE of the owner's body box.

Topics:
    Subscribes: /face/detections (std_msgs/String): face_node's JSON
                    {"stamp": {"sec", "nanosec"}, "faces": [{"name", "name_conf", "face_conf", "box"}]}
                /camera/camera/color/image_raw                   (sensor_msgs/Image)
                /camera/camera/aligned_depth_to_color/image_raw  (sensor_msgs/Image, depth aligned to colour)
                /camera/camera/color/camera_info                 (sensor_msgs/CameraInfo)
                /odom                                            (nav_msgs/Odometry, optional)
                /owner/name (std_msgs/String, transient local): the owner's name, from owner_node
                /gesture/hand (std_msgs/String): hand_sign_node's JSON {"label", "confidence",
                    "held", "box", "crop"}, only drawn on /body/annotated
                /fsm_state (std_msgs/String): fsm_node's state, only drawn on /body/annotated
    Publishes:  owner_info_topic (std_msgs/Float32MultiArray), /owner_info by default:
                    data = [bearing (rad), range (m)] of the owner's body centre, the format
                    fsm_node expects. bearing: + = left, 0 = straight ahead.
                    range: straight-line distance from the camera, from the D435i depth reading
                    (range = depth / cos(bearing)). Never NaN: if the camera has no depth reading
                    at the owner this frame, the last reading (up to range_hold s old) is reused,
                    otherwise the tracker's own estimate.
                    Only published on frames where the owner was found (FACE or BODY). Silence
                    means the owner is not visible: fsm_node goes to SEARCH after owner_timeout.
                /owner/angle (std_msgs/Float32): bearing in DEGREES (for watching / debugging)
                /owner/depth (std_msgs/Float32): the raw D435i depth reading at the body centre (m),
                    NaN when the camera had no reading (for watching / debugging)
                /owner/state (std_msgs/String): SEARCHING / FACE / BODY / COASTING / LOST
                /owner/box (std_msgs/String): JSON {"box": [x, y, w, h]} of the owner's body in
                    image pixels, for hand_sign_node to crop around their hands
                /people/nearest (std_msgs/Float32): distance (m) from the camera to the nearest
                    detected person of any identity, every processed frame; inf when nobody is seen
                /body/annotated (sensor_msgs/Image): the camera picture with everything highlighted:
                    every body (name, hand sign, YOLO confidence, angle, depth), every face from
                    face_node (name + confidence), the hand and its sign, the current owner in
                    green, and a status panel. Only drawn when
                    someone is watching it (rqt_image_view), or set show_window:=true.

Parameters:
    yolo_path: YOLOv8n ONNX file (default: models/yolov8n.onnx in this package's share folder)
    face_topic: face_node's detections topic (default /face/detections)
    face_max_age: face_node results older than this (s, vs the colour frame) are ignored
    max_rate: frames processed per second at most (default 10); only the newest frame is used
    cam_x, cam_pitch_deg: camera position (m ahead of base_link) and upward tilt
"""

import json
import os
import time
from typing import List, Optional, Tuple

import cv2
import numpy as np
import rclpy
from ament_index_python.packages import get_package_share_directory
from cv_bridge import CvBridge
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import Float32, Float32MultiArray, String

# ---- owner tracking settings
PERSON_CONF = 0.45        # YOLO person score threshold
WEAK_CONF = 0.25          # weaker person boxes: only used to keep following the owner nearby
LOCK_FRAMES = 3           # owner's face named in this many face_node results in a row to lock on
APP_HOLD = 0.6            # clothes colour match needed while following (0 = identical, 1 = nothing alike)
REACQUIRE_LOOK = 0.35     # stricter colour match after losing the owner, and for weak boxes
MAX_JUMP = 1.0            # m: how far from the predicted position a body may be ...
MAX_OWNER_SPEED = 2.0     # ... plus this many m/s times the time the owner has been unseen
COAST_TIME = 0.7          # s with no match before LOST
LOST_HOLD = 0.5           # s in LOST before SEARCHING
REACQUIRE_TIME = 10.0     # s after LOST in which the owner can be found again by clothes alone
SIG_RATE = 0.1            # clothes colour update rate while the owner's face is recognised
SIG_RATE_BODY = 0.03      # slower update while following by body only
GALLERY_MAX, GALLERY_EVERY, GALLERY_NEW = 12, 0.5, 0.15   # saved views of the owner's clothes
COLOUR_FOLLOW_TIME = 1.0  # s the owner can be followed by clothes colour alone if YOLO misses them
COLOUR_MIN = 0.3
MIN_DEPTH, MAX_DEPTH = 0.3, 6.0   # m, usable D435i depth


# =============================================================== helpers
class PersonDetector:
    """YOLOv8n (ONNX) through OpenCV DNN; returns person boxes [x, y, w, h, score].

    Works with two kinds of yolov8n.onnx:
      * the usual Ultralytics export (output 1 x 84 x N: boxes already decoded), which needs
        OpenCV >= 4.7, and
      * a "raw head" export (output 1 x 144 x N: 64 box-distribution values + 80 class scores per
        anchor, before decoding), which also runs on OpenCV 4.5.4 (Jetson / Ubuntu 22.04). The box
        decoding YOLOv8 normally does inside the model is done here in numpy instead.
    """

    STRIDES = (8, 16, 32)
    REG_MAX = 16

    def __init__(self, path: str, size: int = 320) -> None:
        self.net, self.size = cv2.dnn.readNetFromONNX(path), size
        # anchor centres (in grid cells) and strides for every output column, same order as YOLOv8
        pts, strides = [], []
        for s in self.STRIDES:
            n = size // s
            sy, sx = np.meshgrid(np.arange(n) + 0.5, np.arange(n) + 0.5, indexing='ij')
            pts.append(np.stack([sx.ravel(), sy.ravel()], 1))
            strides.append(np.full(n * n, s, np.float32))
        self.anchors, self.strides = np.concatenate(pts).astype(np.float32), np.concatenate(strides)
        self.bins = np.arange(self.REG_MAX, dtype=np.float32)

    def decode_raw(self, raw: np.ndarray) -> np.ndarray:
        """Raw head (144 x N) -> (N x 5) rows of [cx, cy, w, h, person score] in input pixels."""
        dist = raw[:4 * self.REG_MAX].reshape(4, self.REG_MAX, -1)
        dist = np.exp(dist - dist.max(1, keepdims=True))
        dist = (dist / dist.sum(1, keepdims=True) * self.bins[None, :, None]).sum(1)   # (4, N): left, top, right, bottom
        x1y1 = self.anchors.T - dist[:2]
        x2y2 = self.anchors.T + dist[2:]
        cxcy, wh = (x1y1 + x2y2) / 2 * self.strides, (x2y2 - x1y1) * self.strides
        score = 1 / (1 + np.exp(-raw[4 * self.REG_MAX]))                                  # class 0 = person
        return np.vstack([cxcy, wh, score]).T

    def __call__(self, img: np.ndarray, min_conf: float) -> List[List[float]]:
        h, w = img.shape[:2]
        s = self.size / max(h, w)
        pad = np.full((self.size, self.size, 3), 114, np.uint8)
        pad[:int(h * s), :int(w * s)] = cv2.resize(img, (int(w * s), int(h * s)))
        self.net.setInput(cv2.dnn.blobFromImage(pad, 1 / 255, swapRB=True))
        out = self.net.forward()[0]
        if out.shape[0] == 4 * self.REG_MAX + 80:      # raw-head export (OpenCV 4.5.4 friendly)
            rows = self.decode_raw(out)
        else:                                          # usual export: cx, cy, w, h, 80 class scores
            rows = out.T[:, :5]
        keep = rows[:, 4] > min_conf
        b, sc = rows[keep, :4] / s, rows[keep, 4]
        boxes = [[float(x - bw / 2), float(y - bh / 2), float(bw), float(bh)] for x, y, bw, bh in b]
        idx = cv2.dnn.NMSBoxes(boxes, sc.tolist(), min_conf, 0.45)
        return [boxes[i] + [float(sc[i])] for i in np.array(idx).flatten()]


def shirt_area(box, img_shape) -> Tuple[int, int, int, int]:
    """Torso band from the box's top edge, in units of box width (about shoulder width).
    Works for full bodies, close-ups and boxes cut off by the frame edge."""
    x, y, w, h = [int(v) for v in box[:4]]
    head = 0 if y <= 3 else int(0.55 * w)
    x0, x1 = max(0, x + int(0.2 * w)), min(img_shape[1], x + int(0.8 * w))
    y0 = max(0, y + head)
    y1 = min(img_shape[0], y + h, y0 + max(int(1.0 * w), 4))
    return x0, y0, x1, y1


def torso_signature(img: np.ndarray, box) -> Optional[np.ndarray]:
    """Hue/saturation histogram of the clothes on the torso (grey/dark pixels ignored)."""
    x0, y0, x1, y1 = shirt_area(box, img.shape)
    if x1 - x0 < 4 or y1 - y0 < 4:
        return None
    hsv = cv2.cvtColor(img[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (0, 40, 40), (180, 255, 255))
    hist = cv2.calcHist([hsv], [0, 1], mask, [16, 8], [0, 180, 0, 256])
    return cv2.normalize(hist, hist, 1, 0, cv2.NORM_L1)


def sig_dist(a, b) -> float:
    return 1.0 if a is None or b is None else float(cv2.compareHist(a, b, cv2.HISTCMP_BHATTACHARYYA))


class Kalman:
    """Constant-velocity filter on the owner's (x forward, y left) position in the car frame."""

    def __init__(self, z, R) -> None:
        self.x = np.array([z[0], z[1], 0.0, 0.0])
        self.P = np.diag([R[0, 0], R[1, 1], 1.0, 1.0])
        self.H = np.hstack([np.eye(2), np.zeros((2, 2))])

    def ego(self, dx, dy, dyaw) -> None:
        """The car moved (dx, dy) and turned dyaw: re-express the owner in the new car frame."""
        c, s = np.cos(-dyaw), np.sin(-dyaw)
        Rm = np.array([[c, -s], [s, c]])
        self.x[:2] = Rm @ (self.x[:2] - np.array([dx, dy]))
        self.x[2:] = Rm @ self.x[2:]
        T = np.zeros((4, 4)); T[:2, :2] = Rm; T[2:, 2:] = Rm
        self.P = T @ self.P @ T.T

    def predict(self, dt, accel=2.0) -> None:
        F = np.eye(4); F[0, 2] = F[1, 3] = dt
        a, b, c = dt ** 4 / 4, dt ** 3 / 2, dt ** 2
        Q = accel ** 2 * np.array([[a, 0, b, 0], [0, a, 0, b], [b, 0, c, 0], [0, b, 0, c]])
        self.x, self.P = F @ self.x, F @ self.P @ F.T + Q

    def gate(self, z, R) -> float:
        S = self.H @ self.P @ self.H.T + R
        nu = z - self.H @ self.x
        return float(nu @ np.linalg.solve(S, nu))

    def update(self, z, R) -> None:
        S = self.H @ self.P @ self.H.T + R
        nu = z - self.H @ self.x
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x, self.P = self.x + K @ nu, (np.eye(4) - K @ self.H) @ self.P


# =============================================================== the node
class BodyNode(Node):
    """Find bodies, pick the owner using face_node's names, and publish the owner's bearing + range."""

    def __init__(self) -> None:
        super().__init__('body_node')

        dp = self.declare_parameter
        dp('yolo_path', os.path.join(get_package_share_directory('robopet_perception'), 'models', 'yolov8n.onnx'))
        dp('face_topic', '/face/detections')
        dp('face_max_age', 0.3)       # s: face_node results further than this from the colour frame are ignored
        dp('max_rate', 10.0)
        dp('color_topic', '/camera/camera/color/image_raw')
        dp('depth_topic', '/camera/camera/aligned_depth_to_color/image_raw')
        dp('info_topic', '/camera/camera/color/camera_info')
        dp('odom_topic', '/odom')
        dp('cam_x', 0.30)             # m, camera ahead of base_link
        dp('cam_pitch_deg', 10.0)     # camera tilted up
        dp('depth_mode', 'center')    # center: 5x5 pixels at the body centre; patch: middle 20% of the box
        dp('show_window', False)      # also show the annotated picture in a window (monitor on the car)
        dp('owner_info_topic', '/owner_info')   # what fsm_node subscribes to (its owner_topic)
        dp('range_hold', 0.5)         # s a previous depth reading may be reused when the camera has none
        dp('log_period', 1.0)         # s between status lines in the terminal (0 = off)
        g = lambda n: self.get_parameter(n).value
        self.owner_names = []             # [owner's name] once owner_node sends it
        self.face_max_age = g('face_max_age')
        self.min_period = 1.0 / max(g('max_rate'), 1e-3)
        self.cam_x, self.pitch, self.depth_mode = g('cam_x'), np.radians(g('cam_pitch_deg')), g('depth_mode')
        self.show_window = g('show_window')
        self.range_hold = g('range_hold')
        self.log_period, self.last_log, self.loop_fps = g('log_period'), 0.0, 0.0
        self.last_range, self.last_range_t = None, -1e9
        self.fps = 0.0

        # ---- body detector (faces come from face_node)
        self.bridge = CvBridge()
        self.person = PersonDetector(g('yolo_path'))

        # ---- publishers / subscribers
        self.info_pub = self.create_publisher(Float32MultiArray, g('owner_info_topic'), 10)
        self.angle_pub = self.create_publisher(Float32, '/owner/angle', 10)
        self.depth_pub = self.create_publisher(Float32, '/owner/depth', 10)
        self.state_pub = self.create_publisher(String, '/owner/state', 10)
        # owner's body box, so hand_sign_node can look for hands only around the owner
        self.box_pub = self.create_publisher(String, '/owner/box', 10)
        # distance to the nearest person of ANY identity, for fsm_node's person check
        self.nearest_pub = self.create_publisher(Float32, '/people/nearest', 10)
        self.image_pub = self.create_publisher(Image, '/body/annotated', 1)
        self.create_subscription(String, g('face_topic'), self.on_faces, 10)
        self.create_subscription(Image, g('color_topic'), self.on_color, qos_profile_sensor_data)
        self.create_subscription(Image, g('depth_topic'), self.on_depth, qos_profile_sensor_data)
        self.create_subscription(CameraInfo, g('info_topic'), self.on_info, qos_profile_sensor_data)
        self.create_subscription(Odometry, g('odom_topic'), self.on_odom, 10)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(String, '/owner/name', self.on_owner_name, latched)
        self.create_subscription(String, '/gesture/hand', self.on_hand, 10)
        self.create_subscription(String, '/fsm_state', self.on_fsm_state, 10)

        # ---- state
        self.color = self.depth = self.K = None
        self.face_msg = None              # newest face_node result: (image time s, [faces])
        self.hand_msg = None              # newest hand_sign_node result: (arrival time s, dict)
        self.fsm_msg = None               # newest fsm_node state: (arrival time s, name)
        self.last_face_t = None           # image time of the face_node result already counted for lock-on
        self.odom_now = self.odom_used = None
        self.last_proc, self.last_stamp = 0.0, None
        self.reset_track()
        self.create_timer(0.01, self.process)

        self.seen_names = set()
        self.get_logger().info(
            f"Body node started. Waiting for the owner on /owner/name, "
            f"faces from {g('face_topic')}.")

    def reset_track(self) -> None:
        self.kf, self.state, self.since = None, 'SEARCHING', time.time()
        self.streak, self.last, self.lost_at = 0, -1e9, -1e9
        self.current_owner = None         # which registered owner is being followed
        self.streaks = {}                 # registered owner -> face_node results in a row naming them
        self.anchor_sig, self.run_sig, self.gallery, self.gallery_t = None, None, [], 0.0
        self.last_box, self.last_det_t, self.last_pos = None, -1e9, None
        self.why = ''

    # ---------------------------------------------------- callbacks: keep only the newest message
    def on_color(self, msg: Image) -> None:
        self.color = msg

    def on_depth(self, msg: Image) -> None:
        self.depth = msg

    def on_faces(self, msg: String) -> None:
        """Keep face_node's newest result, with its faces in the form the tracker uses."""
        try:
            data = json.loads(msg.data)
            t = data['stamp']['sec'] + data['stamp']['nanosec'] * 1e-9
            faces = [{'name': f['name'], 'conf': float(f['name_conf']),
                      'face_conf': float(f.get('face_conf', 0.0)),
                      'box': [float(v) for v in f['box']]} for f in data['faces']]
        except (ValueError, KeyError, TypeError) as e:
            self.get_logger().warn(f"Bad /face/detections message: {e}", throttle_duration_sec=5.0)
            return
        self.face_msg = (t, faces)
        for f in faces:                     # tell the user once if the owner's name never shows up
            if f['name'] not in self.seen_names:
                self.seen_names.add(f['name'])
                self.get_logger().info(f"face_node reports '{f['name']}'")

    def on_owner_name(self, msg: String) -> None:
        """owner_node picked the owner: follow only them, starting a fresh track."""
        name = msg.data.strip()
        if not name or self.owner_names == [name]:
            return
        self.owner_names = [name]
        if name != self.current_owner:
            self.reset_track()
        self.get_logger().info(f"owner_node: following '{name}'")

    def on_hand(self, msg: String) -> None:
        """Keep hand_sign_node's newest result (only used for drawing)."""
        try:
            self.hand_msg = (time.time(), json.loads(msg.data))
        except ValueError:
            pass

    def on_fsm_state(self, msg: String) -> None:
        self.fsm_msg = (time.time(), msg.data)

    def owner_label(self) -> str:
        return self.owner_names[0] if self.owner_names else 'none from owner_node yet'

    def on_info(self, msg: CameraInfo) -> None:
        self.K = (msg.k[0], msg.k[4], msg.k[2], msg.k[5])      # fx, fy, cx, cy

    def on_odom(self, msg: Odometry) -> None:
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        yaw = np.arctan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        self.odom_now = (p.x, p.y, yaw)

    def ego_delta(self) -> Tuple[float, float, float]:
        """How far the car moved and turned since the last processed frame (previous car frame)."""
        if self.odom_now is None:
            return 0.0, 0.0, 0.0
        if self.odom_used is None:
            self.odom_used = self.odom_now
            return 0.0, 0.0, 0.0
        (x0, y0, a0), (x1, y1, a1) = self.odom_used, self.odom_now
        c, s = np.cos(-a0), np.sin(-a0)
        self.odom_used = self.odom_now
        return (float(c * (x1 - x0) - s * (y1 - y0)), float(s * (x1 - x0) + c * (y1 - y0)),
                float(np.arctan2(np.sin(a1 - a0), np.cos(a1 - a0))))

    # ---------------------------------------------------- measurement at the body centre
    def centre_depth(self, depth: Optional[np.ndarray], box) -> Optional[float]:
        """One actual D435i reading at the body box centre (m), or None if the camera has none there."""
        if depth is None:
            return None
        H, W = depth.shape
        x, y, w, h = box[:4]
        cu, cv = int(round(x + w / 2)), int(round(y + h / 2))
        if self.depth_mode == 'patch':
            hw, hh, q, need = max(2, int(0.1 * w)), max(2, int(0.1 * h)), 0.25, 10
        else:
            hw, hh, q, need = 2, 2, 0.5, 3
        d = depth[max(0, cv - hh):min(H, cv + hh + 1), max(0, cu - hw):min(W, cu + hw + 1)].ravel()
        d = d[(d > MIN_DEPTH) & (d < MAX_DEPTH)]          # 0 = no reading
        if d.size < need:
            return None
        d = np.sort(d)
        return float(d[int(q * (d.size - 1))])             # a real reading, never blended

    def measure(self, det: dict, depth: Optional[np.ndarray]) -> None:
        """Angle + depth at the body centre, and the owner position (car frame) for the Kalman filter."""
        fx, fy, cx, cy = self.K
        x, y, w, h = det['box'][:4]
        u, v = x + w / 2, y + h / 2
        Z = self.centre_depth(depth, det['box'])
        det['angle'] = float(np.degrees(np.arctan2(cx - u, fx)))     # degrees, + = left
        det['depth'] = Z
        if Z is not None:
            s_r, s_l = 0.05 + 0.03 * Z, max(0.03, Z * 8 / fx)
        else:                                  # no depth there: rough guess from box width, low trust
            Z = fx * 0.45 / max(w, 1)
            s_r, s_l = 0.6 * Z, max(0.05, Z * 10 / fx)
        Y = (v - cy) * Z / fy
        fwd = Z * np.cos(self.pitch) + Y * np.sin(self.pitch) + self.cam_x
        det['z'] = np.array([fwd, -(u - cx) * Z / fx])
        b = np.arctan2(det['z'][1], det['z'][0]); c, s = np.cos(b), np.sin(b)
        Rot = np.array([[c, -s], [s, c]])
        det['R'] = Rot @ np.diag([s_r ** 2, s_l ** 2]) @ Rot.T

    # ---------------------------------------------------- terminal output
    def log_status(self, now: float, dt: float, dets: list, acc: Optional[dict], faces: list) -> None:
        """Print one status line every log_period seconds: what was sent to fsm_node and why."""
        self.loop_fps = 0.8 * self.loop_fps + 0.2 / max(dt, 1e-3)
        if self.log_period <= 0 or now - self.last_log < self.log_period:
            return
        self.last_log = now
        n_people = sum(1 for d in dets if not d.get('colour') and not d['weak'])
        seen = ', '.join(f"{f['name']} {f['conf']:.2f}" for f in faces) or 'none'
        if acc is not None:
            how = 'face' if self.state == 'FACE' else 'clothes colour' if acc.get('colour') else 'body'
            depth = 'none' if acc['depth'] is None else f"{acc['depth']:.2f} m"
            owner = (f"owner {self.current_owner} (by {how}): bearing {acc['angle']:+.1f} deg, "
                     f"range {acc['range']:.2f} m, camera depth {depth} -> /owner_info "
                     f"[{np.radians(acc['angle']):+.3f} rad, {acc['range']:.2f} m]")
        else:
            owner = f"owner ({self.owner_label()}) not found -> nothing sent to /owner_info"
        line = f"{self.state:9s} | {owner} | people {n_people}, faces: {seen} | {self.loop_fps:.1f} fps"
        if self.state != 'FACE' and self.why:
            line += f" | {self.why}"
        self.get_logger().info(line)

    # ---------------------------------------------------- tracking helpers
    def set_state(self, s: str, now: float) -> None:
        if s != self.state:
            if s == 'LOST':
                self.lost_at, self.kf = now, None
            self.state, self.since = s, now
            self.get_logger().info(f"owner: {s}")

    def look(self, sig) -> float:
        return min(sig_dist(r, sig) for r in [self.anchor_sig, self.run_sig] + self.gallery)

    def save_view(self, sig, now: float) -> None:
        if sig is None or now - self.gallery_t < GALLERY_EVERY:
            return
        refs = self.gallery + ([self.run_sig] if self.run_sig is not None else [])
        if refs and min(sig_dist(r, sig) for r in refs) < GALLERY_NEW:
            return
        self.gallery = (self.gallery + [sig.copy()])[-GALLERY_MAX:]
        self.gallery_t = now

    def colour_follow(self, frame: np.ndarray):
        """YOLO missed the owner: slide the last owner box onto the nearby owner-coloured area."""
        if self.last_box is None or self.run_sig is None:
            return None, 0.0
        H, W = frame.shape[:2]
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        hist = (self.run_sig / max(float(self.run_sig.max()), 1e-9) * 255).astype(np.float32)
        bp = cv2.calcBackProject([hsv], [0, 1], hist, [0, 180, 0, 256], 1)
        bp = cv2.bitwise_and(bp, bp, mask=cv2.inRange(hsv, (0, 40, 40), (180, 255, 255)))
        x, y, w, h = [int(v) for v in self.last_box[:4]]
        x, y = max(0, min(x, W - 2)), max(0, min(y, H - 2))
        w, h = max(2, min(w, W - x)), max(2, min(h, H - y))
        _, (x, y, w, h) = cv2.meanShift(bp, (x, y, w, h), (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 1))
        box = [float(x), float(y), float(w), float(h), 0.0]
        x0, y0, x1, y1 = shirt_area(box, frame.shape)
        if x1 - x0 < 4 or y1 - y0 < 4:
            return None, 0.0
        score = float(bp[y0:y1, x0:x1].mean()) / 255
        return (box if score >= COLOUR_MIN else None), score

    # ---------------------------------------------------- main loop
    def process(self) -> None:
        if self.color is None or self.K is None:
            return
        stamp = self.color.header.stamp
        now = time.time()
        if stamp == self.last_stamp or now - self.last_proc < self.min_period:
            return
        dt = min(now - self.last_proc, 0.5) if self.last_proc else self.min_period
        self.last_proc, self.last_stamp = now, stamp

        try:
            frame = self.bridge.imgmsg_to_cv2(self.color, desired_encoding='bgr8')
        except Exception as e:
            self.get_logger().error(f"Failed to convert colour frame: {e}")
            return
        depth = None
        if self.depth is not None:
            t_c = stamp.sec + stamp.nanosec * 1e-9
            t_d = self.depth.header.stamp.sec + self.depth.header.stamp.nanosec * 1e-9
            if abs(t_c - t_d) <= 0.1:
                d = self.bridge.imgmsg_to_cv2(self.depth, desired_encoding='passthrough')
                d = d.astype(np.float32) / 1000.0 if d.dtype == np.uint16 else np.nan_to_num(d.astype(np.float32))
                depth = d if d.shape[:2] == frame.shape[:2] else None   # needs align_depth.enable:=true
        H, W = frame.shape[:2]

        # 1. faces: face_node's newest result, if it is from (about) this frame
        faces, new_face_result = [], False
        if self.face_msg is not None:
            t_face, face_list = self.face_msg
            t_c = stamp.sec + stamp.nanosec * 1e-9
            if abs(t_c - t_face) <= self.face_max_age:
                faces = face_list
                new_face_result = t_face != self.last_face_t
                self.last_face_t = t_face

        # 2. bodies, with each face attached to the body box that contains it
        dets = [dict(box=b, face=None, sig=torso_signature(frame, b), weak=b[4] < PERSON_CONF)
                for b in self.person(frame, WEAK_CONF)]
        for f in faces:
            fx0, fy0, fw, fh = f['box']
            fcx, fcy = fx0 + fw / 2, fy0 + fh / 2
            m = 0.25 * fw      # face_node's result can be a frame or two older than this one: some slack
            host = [d for d in dets if d['box'][0] - m <= fcx <= d['box'][0] + d['box'][2] + m
                    and d['box'][1] - 0.2 * fh - m <= fcy <= d['box'][1] + 0.5 * d['box'][3]]
            if host:
                host = min(host, key=lambda d: abs(d['box'][0] + d['box'][2] / 2 - fcx))
                if host['face'] is None or (f['name'] in self.owner_names and
                                            (host['face']['name'] not in self.owner_names or f['conf'] > host['face']['conf'])):
                    host['face'] = f
            elif f['name'] in self.owner_names:     # owner's face but YOLO saw no body: body box below the face
                bx = [float(fx0 - fw), float(fy0), float(3 * fw), float(min(H - fy0, 6 * fh)), 0.0]
                dets.append(dict(box=bx, face=f, sig=torso_signature(frame, bx), weak=False))
        for d in dets:
            self.measure(d, depth)
            d['owner_face'] = d['face'] is not None and d['face']['name'] in self.owner_names

        # Nearest person of any identity (owner, someone known, stranger), for fsm_node.
        # Weak boxes count too: a person close to the car is often cut off by the frame
        # edge and only weakly detected. Distance is from the camera, along the floor.
        # inf = nobody seen; published every processed frame so a silent topic means
        # body_node has stopped, not "nobody near".
        ranges = [float(np.hypot(d['z'][0] - self.cam_x, d['z'][1])) for d in dets]
        self.nearest_pub.publish(Float32(data=min(ranges) if ranges else float('inf')))

        # 3. predict where the owner is now (car motion removed)
        dx, dy, dyaw = self.ego_delta()
        if self.kf is not None:
            self.kf.ego(dx, dy, dyaw)
            self.kf.predict(dt)
        if self.last_pos is not None:
            c, s = np.cos(-dyaw), np.sin(-dyaw)
            self.last_pos = np.array([[c, -s], [s, c]]) @ (self.last_pos - np.array([dx, dy]))

        # 4. which body is the owner
        acc = None
        tracking = self.kf is not None and self.state in ('FACE', 'BODY', 'COASTING')
        owner_faces = [d for d in dets if d['owner_face']]
        if new_face_result:        # count each face_node result once (it runs on every 3rd frame)
            seen = {d['face']['name'] for d in owner_faces}
            self.streaks = {n: self.streaks.get(n, 0) + 1 for n in seen}   # names not seen drop to 0
        owner_face = None
        if tracking:
            # stick with the current owner until they are LOST
            owner_face = next((d for d in owner_faces if d['face']['name'] == self.current_owner), None)
        else:
            # nobody followed: lock on once owner_node's owner is recognised LOCK_FRAMES times in a row
            ready = [d for d in owner_faces if self.streaks.get(d['face']['name'], 0) >= LOCK_FRAMES]
            if ready:
                owner_face = max(ready, key=lambda d: d['face']['conf'])
                name = owner_face['face']['name']
                if name != self.current_owner:
                    self.get_logger().info(f"owner is now '{name}' (face confidence {owner_face['face']['conf']:.2f})")
                    self.current_owner = name
                    self.kf = None                                        # start the track on the new owner
                    self.anchor_sig, self.run_sig, self.gallery = None, None, []   # forget the old owner's clothes
        for d in dets:             # a named face that isn't the current owner: never take that body as the owner
            d['stranger'] = d['face'] is not None and d['face']['name'] not in (self.current_owner, 'unknown')

        if owner_face is not None:
            # owner's face recognised: that body is the owner
            if self.kf is None or self.kf.gate(owner_face['z'], owner_face['R']) > 25:
                self.kf = Kalman(owner_face['z'], owner_face['R'])
            else:
                self.kf.update(owner_face['z'], owner_face['R'])
            if owner_face['sig'] is not None:
                if self.anchor_sig is None:       # first lock: remember today's clothes
                    self.anchor_sig, self.run_sig = owner_face['sig'].copy(), owner_face['sig'].copy()
                else:
                    self.run_sig = ((1 - SIG_RATE) * self.run_sig + SIG_RATE * owner_face['sig']).astype(np.float32)
                self.save_view(owner_face['sig'], now)
            self.why = ''
            acc = owner_face
            self.set_state('FACE', now)

        elif self.last_pos is not None and self.anchor_sig is not None and \
                (tracking or now - self.lost_at < REACQUIRE_TIME):
            # face not recognisable: the clothes match closest to where the owner should be
            fresh = tracking and now - self.last < COAST_TIME
            need = APP_HOLD if fresh else REACQUIRE_LOOK
            ref = self.kf.x[:2] if self.kf is not None else self.last_pos
            reach = MAX_JUMP + MAX_OWNER_SPEED * min(now - self.last, 3.0)
            cands = []
            for d in dets:
                if d['stranger'] or (d['weak'] and not fresh):
                    continue
                lk = self.look(d['sig'])
                dist = float(np.hypot(*(d['z'] - ref)))
                ok = lk < (REACQUIRE_LOOK if d['weak'] else need) and dist < (0.5 * reach if d['weak'] else reach)
                cands.append((dist, lk, ok, d))
            good = [c for c in cands if c[2]]
            if good:
                dist, lk, _, best_d = min(good, key=lambda c: c[0])
                if self.kf is None:
                    self.kf = Kalman(best_d['z'], best_d['R'])
                else:
                    self.kf.update(best_d['z'], best_d['R'])
                if fresh and len(good) == 1 and not best_d['weak'] and best_d['sig'] is not None:
                    self.run_sig = ((1 - SIG_RATE_BODY) * self.run_sig + SIG_RATE_BODY * best_d['sig']).astype(np.float32)
                    if lk < 0.3:
                        self.save_view(best_d['sig'], now)
                self.why = f"body: {dist:.2f} m from predicted, clothes {lk:.2f} (need <{need})"
                acc = best_d
                self.set_state('BODY', now)
            else:
                self.why = ('body: no person detected' if not cands else
                            'body: best clothes match %.2f (need <%.2f), nearest %.2f m (limit %.2f)' % (
                                min(c[1] for c in cands), need, min(c[0] for c in cands), reach))
                if fresh and now - self.last_det_t < COLOUR_FOLLOW_TIME:
                    cbox, cscore = self.colour_follow(frame)
                    if cbox is not None:
                        cd = dict(box=cbox, face=None, sig=None, weak=True, colour=True,
                                  owner_face=False, stranger=False)
                        self.measure(cd, depth)
                        if float(np.hypot(*(cd['z'] - ref))) < 0.5 * reach:
                            self.kf.update(cd['z'], cd['R'])
                            dets.append(cd)
                            self.why += f' -> following clothes colour ({cscore:.2f})'
                            acc = cd
                            self.set_state('BODY', now)
        else:
            self.why = (f"waiting to recognise {self.owner_names[0]}'s face" if self.owner_names
                        else "waiting for owner_node to name the owner")

        if acc is not None:
            self.last, self.last_box, self.last_pos = now, acc['box'], self.kf.x[:2].copy()
            if not acc.get('colour'):
                self.last_det_t = now
        elif tracking:
            self.set_state('LOST' if now - self.last > COAST_TIME else 'COASTING', now)
        elif self.state == 'LOST' and now - self.since > LOST_HOLD:
            self.set_state('SEARCHING', now)

        # 5. publish: bearing + range of the owner's body centre for fsm_node (only when the owner was found)
        self.state_pub.publish(String(data=self.state))
        if acc is not None:
            bearing = float(np.radians(acc['angle']))
            if acc['depth'] is not None:
                # straight-line distance to the body centre from the camera's depth reading
                rng = acc['depth'] / np.cos(bearing)
                self.last_range, self.last_range_t = rng, now
            elif self.last_range is not None and now - self.last_range_t <= self.range_hold:
                rng = self.last_range              # camera had no reading this frame: reuse the last one
            else:                                  # none recently (e.g. closer than 0.3 m): tracker estimate
                rng = float(np.hypot(self.kf.x[0] - self.cam_x, self.kf.x[1]))
            acc['range'] = float(rng)
            self.info_pub.publish(Float32MultiArray(data=[bearing, float(rng)]))
            self.angle_pub.publish(Float32(data=acc['angle']))
            self.depth_pub.publish(Float32(data=float('nan') if acc['depth'] is None else acc['depth']))
            self.box_pub.publish(String(data=json.dumps({'box': [float(v) for v in acc['box'][:4]]})))
        self.log_status(now, dt, dets, acc, faces)
        self.fps = 0.8 * self.fps + 0.2 / max(dt, 1e-3)
        if self.image_pub.get_subscription_count() > 0 or self.show_window:
            pic = self.draw(frame, dets, acc, faces)
            if self.image_pub.get_subscription_count() > 0:
                out = self.bridge.cv2_to_imgmsg(pic, encoding='bgr8')
                out.header = self.color.header
                self.image_pub.publish(out)
            if self.show_window:
                cv2.imshow('RoboPet body tracking', pic)
                cv2.waitKey(1)

    # ---------------------------------------------------- picture
    @staticmethod
    def text(frame, text, org, scale=0.55):
        """White text with a black outline (outline drawn as 1-px offset copies, so it lines up)."""
        x, y = org
        for ox, oy in ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)):
            cv2.putText(frame, text, (x + ox, y + oy), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 1, cv2.LINE_AA)
        cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1, cv2.LINE_AA)

    @staticmethod
    def tag(frame, text, x, y, colour, text_colour=(0, 0, 0), scale=0.5):
        """Text on a filled label, with its top-left corner at (x, y), kept inside the frame."""
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
        H, W = frame.shape[:2]
        x, y = max(0, min(int(x), W - tw - 8)), max(0, min(int(y), H - th - 8))
        cv2.rectangle(frame, (x, y), (x + tw + 8, y + th + 8), colour, -1)
        cv2.putText(frame, text, (x + 4, y + th + 4), cv2.FONT_HERSHEY_SIMPLEX, scale, text_colour, 1, cv2.LINE_AA)

    def draw(self, frame: np.ndarray, dets: list, acc: Optional[dict], faces: list) -> np.ndarray:
        """Everything the node sees, drawn on the camera picture (same colours as the laptop demo):
            thick green  = the current owner (label says how: by face or by body/clothes)
            yellow       = every body YOLOv8n found, with its confidence
            orange, thin = weak body (confidence 0.25-0.45), only used near the owner
            cyan         = YOLO missed the owner, following the clothes colour
            face boxes   = green: owner, blue: another known person, red: unknown (name + SVM confidence)
            green tick at the bottom = the owner's angle"""
        H, W = frame.shape[:2]
        YELLOW, ORANGE, CYAN, GREEN = (0, 255, 255), (0, 170, 255), (255, 255, 0), (0, 200, 0)
        MAGENTA = (255, 0, 255)

        # the hand (if seen in the last 0.5 s) belongs to the body box containing its centre
        hand, hand_body = None, None
        if self.hand_msg is not None and time.time() - self.hand_msg[0] < 0.5 and self.hand_msg[1].get('box'):
            hand = self.hand_msg[1]
            hx, hy = hand['box'][0] + hand['box'][2] / 2, hand['box'][1] + hand['box'][3] / 2
            inside = [d for d in dets if d['box'][0] <= hx <= d['box'][0] + d['box'][2]
                      and d['box'][1] <= hy <= d['box'][1] + d['box'][3]]
            if inside:
                hand_body = min(inside, key=lambda d: abs(d['box'][0] + d['box'][2] / 2 - hx))
        sign = lambda: hand['label'] + (' (held)' if hand.get('held') else '')
        who = lambda d: (self.current_owner if d is acc else
                         d['face']['name'] if d.get('face') else '?')

        for d in sorted(dets, key=lambda d: d is acc):     # owner drawn last, so its labels are on top
            x, y, w, h = [int(v) for v in d['box'][:4]]
            is_owner = d is acc
            col = CYAN if d.get('colour') else ORANGE if d['weak'] else YELLOW
            if is_owner:
                cv2.rectangle(frame, (x, y), (x + w, y + h), GREEN, 8)
            cv2.rectangle(frame, (x, y), (x + w, y + h), col, 1 if d['weak'] and not d.get('colour') else 2)
            cv2.drawMarker(frame, (x + w // 2, y + h // 2), GREEN if is_owner else col, cv2.MARKER_CROSS, 16, 2)
            # body label: detector confidence + where it is
            what = ('colour only' if d.get('colour') else
                    f"person {d['box'][4]:.2f}" if d['box'][4] > 0 else 'body from face')
            if d['weak'] and not d.get('colour'):
                what = 'weak ' + what
            where = f"{d['angle']:+.0f} deg " + ('no depth' if d['depth'] is None else f"{d['depth']:.2f} m")
            self.tag(frame, f"{what} | {where}", x, min(y + h, H) - 24, col)
            # name (and hand sign) above every body
            top = who(d) + (f" | {sign()}" if d is hand_body else '')
            self.tag(frame, top, x, y + 4, GREEN if is_owner else col,
                     (255, 255, 255) if is_owner else (0, 0, 0), 0.6)
            if is_owner:
                how = 'face' if self.state == 'FACE' else 'clothes colour' if d.get('colour') else 'body'
                self.tag(frame, f"OWNER: {self.current_owner} (by {how})", x, min(y + h, H) - 52, GREEN, (255, 255, 255), 0.55)

        # every face, named (also faces that aren't inside a body box)
        for f in faces:
            a, b, c, e = [int(v) for v in f['box']]
            fc = (0, 200, 0) if f['name'] in self.owner_names else (0, 0, 255) if f['name'] == 'unknown' else (255, 120, 0)
            cv2.rectangle(frame, (a, b), (a + c, b + e), fc, 2)
            self.tag(frame, f"{f['name']} {f['conf']:.2f}", a, b - 22, fc, (255, 255, 255))

        # where hand_sign_node is looking for hands (thin magenta square), when it crops
        if self.hand_msg is not None and time.time() - self.hand_msg[0] < 0.5 and self.hand_msg[1].get('crop'):
            x0, y0, x1, y1 = [int(v) for v in self.hand_msg[1]['crop']]
            cv2.rectangle(frame, (x0, y0), (x1, y1), MAGENTA, 1)

        # the hand and its sign
        if hand is not None:
            a, b, c, e = [int(v) for v in hand['box']]
            cv2.rectangle(frame, (a, b), (a + c, b + e), MAGENTA, 3 if hand.get('held') else 2)
            self.tag(frame, f"{hand['label']} {hand['confidence']:.0%}" + (' HELD' if hand.get('held') else ''),
                     a, b + e + 4, MAGENTA, (255, 255, 255))

        # owner direction at the bottom edge
        if acc is not None:
            fx, _, cx, _ = self.K
            u = int(cx - fx * np.tan(np.radians(acc['angle'])))
            cv2.line(frame, (u, H - 40), (u, H), GREEN, 5)

        # status panel (see-through)
        n_people = sum(1 for d in dets if not d.get('colour') and not d['weak'])
        lines = [f"{self.state}   {self.fps:.0f} fps   people: {n_people}   faces: {len(faces)}"]
        if acc is not None:
            lines.append(f"owner {self.current_owner}: bearing {acc['angle']:+.1f} deg   range "
                         f"{acc.get('range', float('nan')):.2f} m   depth " +
                         ('none' if acc['depth'] is None else f"{acc['depth']:.2f} m"))
        else:
            lines.append(f"owner ({self.owner_label()}): not found")
        if hand is not None:
            lines.append(f"hand: {who(hand_body) if hand_body else '?'} -> {sign()} {hand['confidence']:.0%}")
        else:
            lines.append('hand: none')
        if faces:
            lines.append('faces: ' + ', '.join(f"{f['name']} {f['conf']:.2f}" for f in faces))
        if self.state != 'FACE' and self.why:
            lines.append(self.why)
        ph = 22 * len(lines) + 10
        frame[:ph] = (frame[:ph] * 0.45).astype(np.uint8)
        for i, t in enumerate(lines):
            self.text(frame, t, (8, 22 + 22 * i))

        # fsm_node's state, top right (grey when fsm_node has gone quiet)
        fsm_colours = {'STOP': (0, 0, 220), 'FOLLOW': GREEN, 'SEARCH': (0, 140, 255), 'WIGGLE': MAGENTA}
        if self.fsm_msg is not None and time.time() - self.fsm_msg[0] < 1.0:
            fsm, fsm_col = self.fsm_msg[1], fsm_colours.get(self.fsm_msg[1], (128, 128, 128))
        else:
            fsm, fsm_col = 'no fsm_node', (128, 128, 128)
        (tw, _), _ = cv2.getTextSize(f"CAR: {fsm}", cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)
        cv2.rectangle(frame, (W - tw - 24, 0), (W, 44), fsm_col, -1)
        cv2.putText(frame, f"CAR: {fsm}", (W - tw - 12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                    (255, 255, 255), 2, cv2.LINE_AA)
        return frame


def main(args: Optional[List[str]] = None) -> None:
    rclpy.init(args=args)
    node = BodyNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()


if __name__ == '__main__':
    main()