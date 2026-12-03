"""
body_node (RoboPet / F1Tenth) - finds every person, decides which one is the owner, publishes the owner's
bearing + range (/owner_info) and the nearest person of any identity (/people/nearest).
ANNOTATED, COMPACT COPY: same code as body_node.py, methods grouped by job, comments on the same line.

SECTION MAP                                              Frame flow (process(), up to max_rate per s)
  1  Person detection ......... PersonDetector             0 images -> 1 faces -> 2 bodies + faces attached
  2  Clothes fingerprint ...... shirt_area, torso_signature, sig_dist   -> /people/nearest -> 3 Kalman predict
  3  Kalman filter ............ Kalman                     -> 4 choose owner (FACE / BODY / colour) -> 5 publish
  A  Node setup ............... __init__, reset_track
  B  Inputs (callbacks) ....... on_color, on_depth, on_faces, on_owner_name, on_hand, on_fsm_state, on_info, owner_label
  C  Car motion (for Kalman) .. on_odom, ego_delta
  D  Measuring a body ......... centre_depth, measure      (also builds the Kalman measurement z and its noise R)
  E  Owner identification ..... set_state, look, save_view, colour_follow
  F  Main loop ................ process
  G  Terminal log ............. log_status
  H  Drawing .................. text, tag, draw
Units: metres, radians (unless "deg"), seconds. Image: x right, y down. Car frame: x forward, y LEFT.
"""

import json                                  # face_node / hand node / /owner/box messages are JSON
import os                                    # build the default model path
import time                                  # wall clock for rate limits and timeouts
from typing import List, Optional, Tuple     # type hints only

import cv2                                   # images, YOLO (cv2.dnn), histograms, drawing
import numpy as np
import rclpy
from ament_index_python.packages import get_package_share_directory
from cv_bridge import CvBridge               # ROS Image <-> numpy
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import Float32, Float32MultiArray, String

# ---- owner tracking settings
PERSON_CONF = 0.45        # YOLO score for a normal person box
WEAK_CONF = 0.25          # 0.25-0.45 = "weak" box, only used to keep an owner just seen
LOCK_FRAMES = 3           # owner's face named in 3 face results in a row -> start tracking
APP_HOLD = 0.6            # clothes match needed while tracking (0 = same, 1 = nothing alike)
REACQUIRE_LOOK = 0.35     # stricter clothes match when re-finding the owner / for weak boxes
MAX_JUMP = 1.0            # a candidate may be 1 m from the predicted position ...
MAX_OWNER_SPEED = 2.0     # ... + 2 m per second the owner has been unseen
COAST_TIME = 0.7          # no match for 0.7 s -> LOST
LOST_HOLD = 0.5           # 0.5 s in LOST -> SEARCHING
REACQUIRE_TIME = 10.0     # for 10 s after LOST, owner can be re-found by clothes alone
SIG_RATE = 0.1            # clothes memory adapts 10%/frame while the face confirms identity
SIG_RATE_BODY = 0.03      # 3%/frame when following by body only
GALLERY_MAX, GALLERY_EVERY, GALLERY_NEW = 12, 0.5, 0.15   # <=12 clothes views, >=0.5 s apart, >=0.15 different
COLOUR_FOLLOW_TIME = 1.0  # follow clothes colour <=1 s if YOLO misses the owner
COLOUR_MIN = 0.3          # minimum colour score to accept that box
MIN_DEPTH, MAX_DEPTH = 0.3, 6.0   # usable D435i depth range


# ================================================================ SECTION 1 - PERSON DETECTION (YOLO)
# HOW IT WORKS: PersonDetector wraps YOLOv8n. __init__ loads the model (and builds the grid the
# raw-head model needs); __call__ prepares a frame, runs the network and, for the Jetson-compatible
# raw-head model, hands the output to decode_raw to be turned into boxes.
# BIGGER PICTURE: this is where every body comes from. process() calls it once per frame, and every
# later step (faces, measuring, owner choice, /people/nearest) works on the boxes it returns.
class PersonDetector:
    """Finds every person in a camera frame with YOLOv8n and hands back their boxes.
    Outputs (when called): list of [x, y, w, h, score] per person, in frame pixels."""

    STRIDES = (8, 16, 32)                    # 3 grids: 8, 16, 32 px cells
    REG_MAX = 16                             # each box side = probability over 16 distances

    def __init__(self, path: str, size: int = 320) -> None:   # [DECODER] sets up the anchor grid used by decode_raw
        """Loads the YOLO model and pre-computes the grid of 2100 cells that the raw-head model's
        outputs refer to (cell centres, cell sizes, the 16 distance values).
        Outputs: nothing returned; sets self.net, self.anchors, self.strides, self.bins."""
        self.net, self.size = cv2.dnn.readNetFromONNX(path), size              # model, 320x320 input
        pts, strides = [], []
        for s in self.STRIDES:
            n = size // s                                                      # cells per side: 40, 20, 10
            sy, sx = np.meshgrid(np.arange(n) + 0.5, np.arange(n) + 0.5, indexing='ij')  # cell centres
            pts.append(np.stack([sx.ravel(), sy.ravel()], 1))                  # (x, y) row by row = output order
            strides.append(np.full(n * n, s, np.float32))                      # cell size for each anchor
        self.anchors, self.strides = np.concatenate(pts).astype(np.float32), np.concatenate(strides)  # 2100 total
        self.bins = np.arange(self.REG_MAX, dtype=np.float32)                  # distances 0..15

    def decode_raw(self, raw: np.ndarray) -> np.ndarray:   # [DECODER] replaces the yolov8n model's own decoding layer
        """Translates the raw-head model's untranslated output into boxes: combines each edge's 16
        distance guesses into one distance, turns distances into box corners and pixel sizes, and
        turns the raw person value into a 0-1 score. This is the model's removed last layer.
        Outputs: array of rows [cx, cy, w, h, person score], one per grid cell, in 320-px input pixels."""
        dist = raw[:4 * self.REG_MAX].reshape(4, self.REG_MAX, -1)               # 4 sides x 16 bins x N
        dist = np.exp(dist - dist.max(1, keepdims=True))                         # softmax (stable) ...
        dist = (dist / dist.sum(1, keepdims=True) * self.bins[None, :, None]).sum(1)   # ... -> expected distance
        x1y1 = self.anchors.T - dist[:2]                                         # top-left (cells)
        x2y2 = self.anchors.T + dist[2:]                                         # bottom-right (cells)
        cxcy, wh = (x1y1 + x2y2) / 2 * self.strides, (x2y2 - x1y1) * self.strides   # centre, size in px
        score = 1 / (1 + np.exp(-raw[4 * self.REG_MAX]))                         # sigmoid of class 0 = person
        return np.vstack([cxcy, wh, score]).T

    def __call__(self, img: np.ndarray, min_conf: float) -> List[List[float]]:   # [DECODER] sends raw-head output to decode_raw
        """Runs the detector on one frame: shrinks it onto a 320x320 canvas, runs YOLO, decodes
        (raw-head model) or reads (standard model) the boxes, keeps person scores above min_conf,
        scales boxes back to the frame and removes duplicates.
        Outputs: list of [x, y, w, h, score] per person (top-left corner + size, frame pixels)."""
        h, w = img.shape[:2]
        s = self.size / max(h, w)                                              # fit long side into 320
        pad = np.full((self.size, self.size, 3), 114, np.uint8)                # grey canvas
        pad[:int(h * s), :int(w * s)] = cv2.resize(img, (int(w * s), int(h * s)))  # shrunk frame, top-left
        self.net.setInput(cv2.dnn.blobFromImage(pad, 1 / 255, swapRB=True))    # /255, BGR->RGB, 1x3x320x320
        out = self.net.forward()[0]                                            # run, drop batch dim
        if out.shape[0] == 4 * self.REG_MAX + 80:                              # 144 rows = raw-head model
            rows = self.decode_raw(out)
        else:                                                                  # standard model: already decoded
            rows = out.T[:, :5]
        keep = rows[:, 4] > min_conf                                           # person score threshold
        b, sc = rows[keep, :4] / s, rows[keep, 4]                              # back to frame pixels
        boxes = [[float(x - bw / 2), float(y - bh / 2), float(bw), float(bh)] for x, y, bw, bh in b]  # centre -> top-left
        idx = cv2.dnn.NMSBoxes(boxes, sc.tolist(), min_conf, 0.45)             # drop boxes overlapping >45%
        return [boxes[i] + [float(sc[i])] for i in np.array(idx).flatten()]


# ================================================================ SECTION 2 - CLOTHES FINGERPRINT (owner ID without a face)
# HOW IT WORKS: shirt_area picks the torso part of a box, torso_signature turns its colours into a
# fingerprint, and sig_dist compares two fingerprints (0 = same, 1 = different).
# this is how the owner is recognised when their face isn't visible. Every body gets
# a fingerprint in process(); look() compares it with the owner's remembered clothes, and save_view()
# / colour_follow() build and use that memory.
def shirt_area(box, img_shape) -> Tuple[int, int, int, int]:
    """Picks the torso part of a person box (below the head, middle 60% wide, about one
    shoulder-width tall): the part of the body whose colour best identifies their clothes.
    Outputs: (x0, y0, x1, y1) rectangle in pixels."""
    x, y, w, h = [int(v) for v in box[:4]]
    head = 0 if y <= 3 else int(0.55 * w)                              # skip head unless box starts at top edge
    x0, x1 = max(0, x + int(0.2 * w)), min(img_shape[1], x + int(0.8 * w))   # middle 60% (no arms)
    y0 = max(0, y + head)                                              # torso top
    y1 = min(img_shape[0], y + h, y0 + max(int(1.0 * w), 4))           # torso bottom: 1 box-width down
    return x0, y0, x1, y1


def torso_signature(img: np.ndarray, box) -> Optional[np.ndarray]:
    """Makes a body's clothes fingerprint: a colour histogram (hue x saturation) of the torso,
    ignoring grey, dark and very pale pixels.
    Outputs: normalised 16x8 histogram, or None if the torso is too small."""
    x0, y0, x1, y1 = shirt_area(box, img.shape)
    if x1 - x0 < 4 or y1 - y0 < 4:                                     # too small to judge colour
        return None
    hsv = cv2.cvtColor(img[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (0, 40, 40), (180, 255, 255))              # keep colourful, not-dark pixels
    hist = cv2.calcHist([hsv], [0, 1], mask, [16, 8], [0, 180, 0, 256])    # 16 hue x 8 saturation bins
    return cv2.normalize(hist, hist, 1, 0, cv2.NORM_L1)                # sum to 1 (size-independent)


def sig_dist(a, b) -> float:
    """Compares two clothes fingerprints.
    Outputs: 0 (same colours) to 1 (nothing alike); 1 if either is missing."""
    return 1.0 if a is None or b is None else float(cv2.compareHist(a, b, cv2.HISTCMP_BHATTACHARYYA))


# ================================================================ SECTION 3 - KALMAN FILTER (owner position + velocity)
# HOW IT WORKS: each frame the filter is shifted for the car's motion (ego), does a prediction of where the owner is
# (predict), and then corrected with the chosen owner body's measured position (update) after an owner is selected using predict info. gate checks
# whether a measurement is a believable distance from the prediction.
# BIGGER PICTURE: it answers "where should the owner be right now?". process() uses that prediction as
# the search centre for matching bodies without a face, to reject wild jumps, to smooth the owner's
# position, and as a last-resort range for /owner_info. It never decides who anyone is.
class Kalman:
    """Keeps a running estimate of the owner's position and velocity in the car frame, and how
    sure it is. Predicts where they'll be next and blends in new measurements.
    State: x = [px, py, vx, vy] (m, m/s), uncertainty P (4x4)."""

    def __init__(self, z, R) -> None:
        """Starts a new estimate at the first measured position, standing still.
        Outputs: nothing returned; sets x, P, H."""
        self.x = np.array([z[0], z[1], 0.0, 0.0])                      # [px, py, vx, vy]
        self.P = np.diag([R[0, 0], R[1, 1], 1.0, 1.0])                 # velocity +/-1 m/s
        self.H = np.hstack([np.eye(2), np.zeros((2, 2))])              # we measure position only
  
    def ego(self, dx, dy, dyaw) -> None:
        """Shifts the estimate for the car's own movement (dx, dy) and turn (dyaw), so the car
        driving or turning isn't mistaken for the owner moving.
        Outputs: nothing returned; updates x and P."""
        c, s = np.cos(-dyaw), np.sin(-dyaw)
        Rm = np.array([[c, -s], [s, c]])                               # rotate by -turn
        self.x[:2] = Rm @ (self.x[:2] - np.array([dx, dy]))            # p <- R (p - car move)
        self.x[2:] = Rm @ self.x[2:]                                   # v <- R v
        T = np.zeros((4, 4)); T[:2, :2] = Rm; T[2:, 2:] = Rm
        self.P = T @ self.P @ T.T                                      # rotate uncertainty too

    def predict(self, dt, accel=2.0) -> None:
        """Moves the estimate forward dt seconds at constant velocity; uncertainty grows to allow
        for the owner speeding up, slowing or turning (about 2 m/s^2).
        Outputs: nothing returned; updates x and P (x[:2] = where the owner should be now)."""
        F = np.eye(4); F[0, 2] = F[1, 3] = dt                          # p <- p + v dt
        a, b, c = dt ** 4 / 4, dt ** 3 / 2, dt ** 2                    # white-noise-acceleration terms
        Q = accel ** 2 * np.array([[a, 0, b, 0], [0, a, 0, b], [b, 0, c, 0], [0, b, 0, c]])
        self.x, self.P = F @ self.x, F @ self.P @ F.T + Q              # x <- Fx, P <- FPF' + Q

    def gate(self, z, R) -> float:
        """Says how surprising a measured position is compared with the prediction, in units of the
        expected spread (Mahalanobis distance squared). Used to spot wild jumps.
        Outputs: a number; above 25 means about 5 standard deviations off."""
        S = self.H @ self.P @ self.H.T + R                             # expected spread of the difference
        nu = z - self.H @ self.x                                       # innovation (measured - predicted)
        return float(nu @ np.linalg.solve(S, nu))                      # nu' S^-1 nu

    def update(self, z, R) -> None:
        """After predict makes a prediction on where the owner is, update waits for the actual decided upon owner (predicts 
        information is used to select owner), the selected owners actual location is now updated so the predict and update cycle
        repeats"""
        S = self.H @ self.P @ self.H.T + R
        nu = z - self.H @ self.x
        K = self.P @ self.H.T @ np.linalg.inv(S)                       # Kalman gain: trust in measurement
        self.x, self.P = self.x + K @ nu, (np.eye(4) - K @ self.H) @ self.P


# ================================================================ THE NODE
class BodyNode(Node):
    """ROS node: finds every body, decides which one is the owner, and publishes the owner's
    bearing + range (/owner_info) and the nearest person of any identity (/people/nearest)."""

    # ------------------------------------------------------------ A. NODE SETUP
    # HOW IT WORKS: __init__ builds the node (parameters, YOLO, topics, timer) and calls reset_track to
    # start with no owner. reset_track is called again whenever owner_node names a different owner.
    # BIGGER PICTURE: everything else in the node depends on what's created here; the 10 ms timer is
    # what keeps process() running.
    def __init__(self) -> None:
        """Reads the parameters, loads YOLO, creates every publisher and subscriber, sets up the
        state, and starts a 10 ms timer that calls process().
        Outputs: nothing returned; the node is ready and waiting for images."""
        super().__init__('body_node')

        dp = self.declare_parameter
        dp('yolo_path', os.path.join(get_package_share_directory('robopet_perception'), 'models', 'yolov8n.onnx'))
        dp('face_topic', '/face/detections')
        dp('face_max_age', 0.3)       # s: face_node results further than this from the colour frame are ignored
        dp('max_rate', 10.0)          # frames processed per second at most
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
        g = lambda n: self.get_parameter(n).value                              # read a parameter
        self.owner_names = []             # [owner's name] once owner_node sends it
        self.face_max_age = g('face_max_age')
        self.min_period = 1.0 / max(g('max_rate'), 1e-3)                       # 0.1 s at 10 Hz
        self.cam_x, self.pitch, self.depth_mode = g('cam_x'), np.radians(g('cam_pitch_deg')), g('depth_mode')
        self.show_window = g('show_window')
        self.range_hold = g('range_hold')
        self.log_period, self.last_log, self.loop_fps = g('log_period'), 0.0, 0.0
        self.last_range, self.last_range_t = None, -1e9                        # last camera range + when
        self.fps = 0.0

        # ---- body detector (faces come from face_node)
        self.bridge = CvBridge()
        self.person = PersonDetector(g('yolo_path'))                           # load YOLO once

        # ---- publishers / subscribers
        self.info_pub = self.create_publisher(Float32MultiArray, g('owner_info_topic'), 10)   # [bearing, range] -> FSM
        self.angle_pub = self.create_publisher(Float32, '/owner/angle', 10)    # debug: bearing deg
        self.depth_pub = self.create_publisher(Float32, '/owner/depth', 10)    # debug: raw depth
        self.state_pub = self.create_publisher(String, '/owner/state', 10)     # SEARCHING/FACE/BODY/...
        # owner's body box, so hand_sign_node can look for hands only around the owner
        self.box_pub = self.create_publisher(String, '/owner/box', 10)
        # distance to the nearest person of ANY identity, for fsm_node's person check
        self.nearest_pub = self.create_publisher(Float32, '/people/nearest', 10)
        self.image_pub = self.create_publisher(Image, '/body/annotated', 1)    # overlay picture
        self.create_subscription(String, g('face_topic'), self.on_faces, 10)
        self.create_subscription(Image, g('color_topic'), self.on_color, qos_profile_sensor_data)
        self.create_subscription(Image, g('depth_topic'), self.on_depth, qos_profile_sensor_data)
        self.create_subscription(CameraInfo, g('info_topic'), self.on_info, qos_profile_sensor_data)
        self.create_subscription(Odometry, g('odom_topic'), self.on_odom, 10)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)   # get last name even if late
        self.create_subscription(String, '/owner/name', self.on_owner_name, latched)
        self.create_subscription(String, '/gesture/hand', self.on_hand, 10)    # drawing only
        self.create_subscription(String, '/fsm_state', self.on_fsm_state, 10)  # drawing only

        # ---- state
        self.color = self.depth = self.K = None                                # newest images + intrinsics
        self.face_msg = None              # newest face_node result: (image time s, [faces])
        self.hand_msg = None              # newest hand_sign_node result: (arrival time s, dict)
        self.fsm_msg = None               # newest fsm_node state: (arrival time s, name)
        self.last_face_t = None           # image time of the face_node result already counted for lock-on
        self.odom_now = self.odom_used = None                                  # odom pose now / at last frame
        self.last_proc, self.last_stamp = 0.0, None                            # last processed time + image stamp
        self.reset_track()
        self.create_timer(0.01, self.process)                                  # process() decides if a frame is due

        self.seen_names = set()
        self.get_logger().info(
            f"Body node started. Waiting for the owner on /owner/name, "
            f"faces from {g('face_topic')}.")

    def reset_track(self) -> None:
        """Forgets the current owner completely: Kalman filter, clothes memory, last box and position,
        face streaks. Tracking state goes back to SEARCHING.
        Outputs: nothing returned; resets tracking attributes."""
        self.kf, self.state, self.since = None, 'SEARCHING', time.time()
        self.streak, self.last, self.lost_at = 0, -1e9, -1e9                   # last matched / lost: long ago
        self.current_owner = None         # which registered owner is being followed
        self.streaks = {}                 # registered owner -> face_node results in a row naming them
        self.anchor_sig, self.run_sig, self.gallery, self.gallery_t = None, None, [], 0.0   # clothes memory
        self.last_box, self.last_det_t, self.last_pos = None, -1e9, None
        self.why = ''                                                          # reason text for log/overlay

    # ------------------------------------------------------------ B. INPUTS (callbacks keep only the newest message)
    # HOW IT WORKS: each callback runs when a message arrives and just stores the newest one (images,
    # faces, camera intrinsics, hand result, FSM state); on_owner_name also switches who to follow.
    # BIGGER PICTURE: no heavy work happens here. process() reads these stored values on its next run,
    # so a slow frame never builds up a backlog of old messages.
    def on_color(self, msg: Image) -> None:
        """Stores the newest colour image (converted later, in process()).
        Outputs: sets self.color."""
        self.color = msg

    def on_depth(self, msg: Image) -> None:
        """Stores the newest aligned depth image.
        Outputs: sets self.depth."""
        self.depth = msg

    def on_faces(self, msg: String) -> None:
        """Reads face_node's latest result: each face's name, confidences and box, plus the time of
        the image they came from. Logs each new name the first time it appears.
        Outputs: sets self.face_msg = (image time, [faces])."""
        try:
            data = json.loads(msg.data)
            t = data['stamp']['sec'] + data['stamp']['nanosec'] * 1e-9          # image time of these faces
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
        """Receives the owner's name from owner_node. Follows only that person from now on; a
        different person than the one being tracked resets the track.
        Outputs: sets self.owner_names (and may call reset_track)."""
        name = msg.data.strip()
        if not name or self.owner_names == [name]:                             # empty or unchanged
            return
        self.owner_names = [name]
        if name != self.current_owner:
            self.reset_track()
        self.get_logger().info(f"owner_node: following '{name}'")

    def on_hand(self, msg: String) -> None:
        """Stores the hand node's latest result with its arrival time (only used for drawing).
        Outputs: sets self.hand_msg."""
        try:
            self.hand_msg = (time.time(), json.loads(msg.data))
        except ValueError:
            pass

    def on_fsm_state(self, msg: String) -> None:
        """Stores the FSM's state with its arrival time (only used for drawing).
        Outputs: sets self.fsm_msg."""
        self.fsm_msg = (time.time(), msg.data)

    def on_info(self, msg: CameraInfo) -> None:
        """Stores the camera's intrinsics: focal lengths and image centre, needed to turn pixels into
        angles and positions.
        Outputs: sets self.K = (fx, fy, cx, cy)."""
        self.K = (msg.k[0], msg.k[4], msg.k[2], msg.k[5])      # fx, fy, cx, cy

    def owner_label(self) -> str:
        """The owner's name for logs and the overlay.
        Outputs: the name, or 'none from owner_node yet'."""
        return self.owner_names[0] if self.owner_names else 'none from owner_node yet'

    # ------------------------------------------------------------ C. CAR MOTION (feeds Kalman.ego)
    # HOW IT WORKS: on_odom stores the car's latest position and heading; ego_delta compares it with the
    # previous processed frame to get how far the car moved and turned in between.
    # BIGGER PICTURE: process() passes that movement to Kalman.ego (and to last_pos), so the prediction
    # stays correct while the car drives or turns.
    def on_odom(self, msg: Odometry) -> None:
        """Stores the car's latest position and heading from odometry.
        Outputs: sets self.odom_now = (x, y, yaw)."""
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        yaw = np.arctan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))   # quaternion -> yaw
        self.odom_now = (p.x, p.y, yaw)

    def ego_delta(self) -> Tuple[float, float, float]:
        """Works out how far the car moved forward and sideways, and how much it turned, since the
        last processed frame, measured in the car's previous position.
        Outputs: (dx, dy, dyaw); zeros if there's no odometry yet."""
        if self.odom_now is None:                                              # no odometry: assume still
            return 0.0, 0.0, 0.0
        if self.odom_used is None:                                             # first frame: reference only
            self.odom_used = self.odom_now
            return 0.0, 0.0, 0.0
        (x0, y0, a0), (x1, y1, a1) = self.odom_used, self.odom_now            # pose then / now (odom frame)
        c, s = np.cos(-a0), np.sin(-a0)                                        # odom frame -> previous car frame
        self.odom_used = self.odom_now
        return (float(c * (x1 - x0) - s * (y1 - y0)), float(s * (x1 - x0) + c * (y1 - y0)),
                float(np.arctan2(np.sin(a1 - a0), np.cos(a1 - a0))))           # dx, dy, dyaw (wrapped)

    # ------------------------------------------------------------ D. MEASURING A BODY (also the Kalman measurement z, R)
    # HOW IT WORKS: centre_depth gets how far away a body is from the depth camera; measure uses that,
    # plus the box's position in the image, to work out where the body is relative to the car.
    # BIGGER PICTURE: this turns YOLO's pixel boxes into real-world numbers. The angle and depth become
    # the bearing and range in /owner_info, the position z is what the Kalman filter and the owner
    # matching use, and it is also where /people/nearest's distances come from.
    def centre_depth(self, depth: Optional[np.ndarray], box) -> Optional[float]:
        """Gets one trustworthy depth reading at a body's centre from the depth camera: the median of
        a 5x5 patch (or the 25th percentile of the middle 20% in 'patch' mode), ignoring empty and
        out-of-range readings. Always one real reading, never an average.
        Outputs: distance in metres, or None if the camera has no usable reading there."""
        if depth is None:
            return None
        H, W = depth.shape
        x, y, w, h = box[:4]
        cu, cv = int(round(x + w / 2)), int(round(y + h / 2))                  # centre pixel
        if self.depth_mode == 'patch':
            hw, hh, q, need = max(2, int(0.1 * w)), max(2, int(0.1 * h)), 0.25, 10   # middle 20%, 25th pct, >=10
        else:
            hw, hh, q, need = 2, 2, 0.5, 3                                     # 5x5, median, >=3 readings
        d = depth[max(0, cv - hh):min(H, cv + hh + 1), max(0, cu - hw):min(W, cu + hw + 1)].ravel()
        d = d[(d > MIN_DEPTH) & (d < MAX_DEPTH)]          # 0 = no reading
        if d.size < need:
            return None
        d = np.sort(d)
        return float(d[int(q * (d.size - 1))])             # a real reading, never blended

    def measure(self, det: dict, depth: Optional[np.ndarray]) -> None:
        """Turns a body's box into where that person actually is: direction from the box centre,
        distance from centre_depth (or a rough guess from box width), then position on the floor
        relative to the car, and how uncertain that position is.
        Outputs: nothing returned; adds to the body: angle (deg, + left), depth (m or None),
        z = [forward, left] (m), R (2x2 uncertainty)."""
        fx, fy, cx, cy = self.K
        x, y, w, h = det['box'][:4]
        u, v = x + w / 2, y + h / 2                                            # body centre (px)
        Z = self.centre_depth(depth, det['box'])
        det['angle'] = float(np.degrees(np.arctan2(cx - u, fx)))     # degrees, + = left
        det['depth'] = Z
        if Z is not None:
            s_r, s_l = 0.05 + 0.03 * Z, max(0.03, Z * 8 / fx)                  # range / sideways error (m)
        else:                                  # no depth there: rough guess from box width, low trust
            Z = fx * 0.45 / max(w, 1)                                          # person ~0.45 m wide
            s_r, s_l = 0.6 * Z, max(0.05, Z * 10 / fx)
        Y = (v - cy) * Z / fy                                                  # height off camera axis
        fwd = Z * np.cos(self.pitch) + Y * np.sin(self.pitch) + self.cam_x     # undo tilt, add camera offset
        det['z'] = np.array([fwd, -(u - cx) * Z / fx])                         # [forward, left] in car frame
        b = np.arctan2(det['z'][1], det['z'][0]); c, s = np.cos(b), np.sin(b)
        Rot = np.array([[c, -s], [s, c]])
        det['R'] = Rot @ np.diag([s_r ** 2, s_l ** 2]) @ Rot.T                 # error ellipse along line of sight

    # ------------------------------------------------------------ E. OWNER IDENTIFICATION HELPERS
    # HOW IT WORKS: these four support the owner choice in process(); they don't pick the owner
    # themselves. set_state records the tracking status, look scores a body's clothes against the
    # owner's memory, save_view builds that memory, and colour_follow is the short fallback when YOLO
    # misses the owner.
    # BIGGER PICTURE: together with the face (identity) and the Kalman prediction (position), they let
    # body_node keep following the owner when their face isn't visible.
    def set_state(self, s: str, now: float) -> None:
        """Records the tracking status (SEARCHING, FACE, BODY, COASTING or LOST) and logs changes.
        Entering LOST drops the Kalman filter and starts the 10 s re-find window.
        Outputs: sets self.state, self.since (and self.lost_at, self.kf on LOST)."""
        if s != self.state:
            if s == 'LOST':
                self.lost_at, self.kf = now, None
            self.state, self.since = s, now
            self.get_logger().info(f"owner: {s}")

    def look(self, sig) -> float:
        """Scores how well a body's clothes match the owner, using the best of everything remembered
        about their clothes (first-lock clothes, running average, saved views).
        Outputs: 0 (same) to 1 (nothing alike)."""
        return min(sig_dist(r, sig) for r in [self.anchor_sig, self.run_sig] + self.gallery)

    def save_view(self, sig, now: float) -> None:
        """Builds that memory: saves a new-looking view of the owner's clothes (front, side, back)
        while it's sure who they are. At most every 0.5 s, only if different, newest 12 kept.
        Outputs: nothing returned; may add to self.gallery."""
        if sig is None or now - self.gallery_t < GALLERY_EVERY:
            return
        refs = self.gallery + ([self.run_sig] if self.run_sig is not None else [])
        if refs and min(sig_dist(r, sig) for r in refs) < GALLERY_NEW:          # too similar: nothing new
            return
        self.gallery = (self.gallery + [sig.copy()])[-GALLERY_MAX:]            # keep newest 12
        self.gallery_t = now

    def colour_follow(self, frame: np.ndarray):
        """The short fallback when YOLO misses the owner: slides the last owner box onto the nearby
        area that best matches their clothes colour (basically best matches clothes signature) (used for up to a second).
        Outputs: (box or None, colour score 0-1)."""
        if self.last_box is None or self.run_sig is None:
            return None, 0.0
        H, W = frame.shape[:2]
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        hist = (self.run_sig / max(float(self.run_sig.max()), 1e-9) * 255).astype(np.float32)   # 0..255
        bp = cv2.calcBackProject([hsv], [0, 1], hist, [0, 180, 0, 256], 1)     # per-pixel "owner colour" score
        bp = cv2.bitwise_and(bp, bp, mask=cv2.inRange(hsv, (0, 40, 40), (180, 255, 255)))   # ignore grey/dark
        x, y, w, h = [int(v) for v in self.last_box[:4]]
        x, y = max(0, min(x, W - 2)), max(0, min(y, H - 2))                    # clip box into the image
        w, h = max(2, min(w, W - x)), max(2, min(h, H - y))
        _, (x, y, w, h) = cv2.meanShift(bp, (x, y, w, h), (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 1))
        box = [float(x), float(y), float(w), float(h), 0.0]                    # score 0 = not from YOLO
        x0, y0, x1, y1 = shirt_area(box, frame.shape)
        if x1 - x0 < 4 or y1 - y0 < 4:
            return None, 0.0
        score = float(bp[y0:y1, x0:x1].mean()) / 255                           # torso colour match 0..1
        return (box if score >= COLOUR_MIN else None), score

    # ------------------------------------------------------------ F. MAIN LOOP
    # HOW IT WORKS: process() is the one function that ties everything together, once per new frame:
    # 0 images -> 1 faces -> 2 bodies (PersonDetector), faces attached, measure, /people/nearest ->
    # 3 Kalman predict (ego_delta) -> 4 choose the owner (face, else body + clothes + position, else
    # colour fallback) -> 5 publish /owner_info etc., log, draw.
    # BIGGER PICTURE: this is body_node's job in one place; everything else is called from here.
    def process(self) -> None:
        """The main loop, once per new frame: detects every body, attaches faces, measures everyone,
        publishes the nearest person, predicts the owner's position, chooses which body is the owner
        (face -> body + clothes -> colour fallback), then publishes, logs and draws.
        Outputs: nothing returned; publishes /people/nearest and /owner/state every frame, and
        /owner_info, /owner/angle, /owner/depth, /owner/box when the owner was found."""
        if self.color is None or self.K is None:                               # need image + intrinsics
            return
        stamp = self.color.header.stamp
        now = time.time()
        if stamp == self.last_stamp or now - self.last_proc < self.min_period:   # same image / too soon
            return
        dt = min(now - self.last_proc, 0.5) if self.last_proc else self.min_period   # time step for predict
        self.last_proc, self.last_stamp = now, stamp

        try:                                                                   # --- 0. images
            frame = self.bridge.imgmsg_to_cv2(self.color, desired_encoding='bgr8')
        except Exception as e:
            self.get_logger().error(f"Failed to convert colour frame: {e}")
            return
        depth = None
        if self.depth is not None:
            t_c = stamp.sec + stamp.nanosec * 1e-9
            t_d = self.depth.header.stamp.sec + self.depth.header.stamp.nanosec * 1e-9
            if abs(t_c - t_d) <= 0.1:                                          # depth within 0.1 s of colour
                d = self.bridge.imgmsg_to_cv2(self.depth, desired_encoding='passthrough')
                d = d.astype(np.float32) / 1000.0 if d.dtype == np.uint16 else np.nan_to_num(d.astype(np.float32))  # mm -> m
                depth = d if d.shape[:2] == frame.shape[:2] else None   # needs align_depth.enable:=true
        H, W = frame.shape[:2]

        # 1. faces: face_node's newest result, if it is from (about) this frame
        faces, new_face_result = [], False
        if self.face_msg is not None:
            t_face, face_list = self.face_msg
            t_c = stamp.sec + stamp.nanosec * 1e-9
            if abs(t_c - t_face) <= self.face_max_age:                         # faces close enough in time
                faces = face_list
                new_face_result = t_face != self.last_face_t                   # not counted for lock-on yet
                self.last_face_t = t_face

        # 2. bodies, with each face attached to the body box that contains it
        dets = [dict(box=b, face=None, sig=torso_signature(frame, b), weak=b[4] < PERSON_CONF)
                for b in self.person(frame, WEAK_CONF)]                        # YOLO: every person + clothes
        for f in faces:
            fx0, fy0, fw, fh = f['box']
            fcx, fcy = fx0 + fw / 2, fy0 + fh / 2                              # face centre
            m = 0.25 * fw      # face_node's result can be a frame or two older than this one: some slack
            host = [d for d in dets if d['box'][0] - m <= fcx <= d['box'][0] + d['box'][2] + m
                    and d['box'][1] - 0.2 * fh - m <= fcy <= d['box'][1] + 0.5 * d['box'][3]]   # face in head region
            if host:
                host = min(host, key=lambda d: abs(d['box'][0] + d['box'][2] / 2 - fcx))   # horizontally closest
                if host['face'] is None or (f['name'] in self.owner_names and
                                            (host['face']['name'] not in self.owner_names or f['conf'] > host['face']['conf'])):
                    host['face'] = f                                           # attach (owner's face may replace)
            elif f['name'] in self.owner_names:     # owner's face but YOLO saw no body: body box below the face
                bx = [float(fx0 - fw), float(fy0), float(3 * fw), float(min(H - fy0, 6 * fh)), 0.0]
                dets.append(dict(box=bx, face=f, sig=torso_signature(frame, bx), weak=False))
        for d in dets:
            self.measure(d, depth)                                             # angle, depth, z, R
            d['owner_face'] = d['face'] is not None and d['face']['name'] in self.owner_names

        # Nearest person of any identity (owner, someone known, stranger), for fsm_node; inf = nobody.
        ranges = [float(np.hypot(d['z'][0] - self.cam_x, d['z'][1])) for d in dets]   # floor distance from camera
        self.nearest_pub.publish(Float32(data=min(ranges) if ranges else float('inf')))

        # 3. predict where the owner is now (car motion removed)
        dx, dy, dyaw = self.ego_delta()
        if self.kf is not None:
            self.kf.ego(dx, dy, dyaw)                                          # remove car motion
            self.kf.predict(dt)                                                # constant-velocity step
        if self.last_pos is not None:                                          # same correction for last position
            c, s = np.cos(-dyaw), np.sin(-dyaw)
            self.last_pos = np.array([[c, -s], [s, c]]) @ (self.last_pos - np.array([dx, dy]))

        # 4. which body is the owner
        acc = None                                                                     # [4] result: the owner body this frame (None = not found yet)
        tracking = self.kf is not None and self.state in ('FACE', 'BODY', 'COASTING')  # [CHECK 1] already following someone? (have a guess + FACE/BODY/COASTING)
        owner_faces = [d for d in dets if d['owner_face']]                             # bodies carrying the owner's face this frame
        if new_face_result:                                                            # [CHECK 2] new face result: count owner-face sightings in a row
            seen = {d['face']['name'] for d in owner_faces}
            self.streaks = {n: self.streaks.get(n, 0) + 1 for n in seen}               # seen -> +1, not seen -> back to 0
        owner_face = None
        if tracking:                                                                   # [CHECK 3] is the owner's face on someone right now?
            # stick with the current owner until they are LOST
            owner_face = next((d for d in owner_faces if d['face']['name'] == self.current_owner), None)  #   following: the current owner's face, if visible
        else:                                                                          #   not following yet: need 3 sightings in a row to lock on
            # nobody followed: lock on once owner_node's owner is recognised LOCK_FRAMES times in a row
            ready = [d for d in owner_faces if self.streaks.get(d['face']['name'], 0) >= LOCK_FRAMES]  #   owner faces seen 3+ results in a row
            if ready:
                owner_face = max(ready, key=lambda d: d['face']['conf'])               #   LOCK ON to the most confident one
                name = owner_face['face']['name']
                if name != self.current_owner:                                         #   a different person than before:
                    self.get_logger().info(f"owner is now '{name}' (face confidence {owner_face['face']['conf']:.2f})")
                    self.current_owner = name
                    self.kf = None                                                     #     forget the old position guess
                    self.anchor_sig, self.run_sig, self.gallery = None, None, []       #     forget the old clothes
        for d in dets:                                                                 # [CHECK 4] someone else's known face = never the owner
            d['stranger'] = d['face'] is not None and d['face']['name'] not in (self.current_owner, 'unknown')

        if owner_face is not None:                                                     # [A] FACE: owner's face visible -> that body IS the owner
            if self.kf is None or self.kf.gate(owner_face['z'], owner_face['R']) > 25:  #   no guess yet, or face far from the guess:
                self.kf = Kalman(owner_face['z'], owner_face['R'])                     #     start the guess over at the face
            else:                                                                      #   otherwise:
                self.kf.update(owner_face['z'], owner_face['R'])                       #     blend the face's position into the guess
            if owner_face['sig'] is not None:                                          #   clothes memory:
                if self.anchor_sig is None:                                            #     first time: snapshot today's clothes
                    self.anchor_sig, self.run_sig = owner_face['sig'].copy(), owner_face['sig'].copy()
                else:                                                                  #     after that:
                    self.run_sig = ((1 - SIG_RATE) * self.run_sig + SIG_RATE * owner_face['sig']).astype(np.float32)  #       adjust 10% toward the current look
                self.save_view(owner_face['sig'], now)                                 #       save a new-looking view (side/back)
            self.why = ''
            acc = owner_face
            self.set_state('FACE', now)                                                #   status: FACE

        elif self.last_pos is not None and self.anchor_sig is not None and \
                (tracking or now - self.lost_at < REACQUIRE_TIME):                     # [B] BODY: no face, but knew the owner before, and following or lost < 10 s ago
            fresh = tracking and now - self.last < COAST_TIME                          #   B1 rules: fresh = owner seen < 0.7 s ago
            need = APP_HOLD if fresh else REACQUIRE_LOOK                               #   clothes must match: 0.6 if fresh, 0.35 if not
            ref = self.kf.x[:2] if self.kf is not None else self.last_pos              #   where to look: the position guess (or last spot)
            reach = MAX_JUMP + MAX_OWNER_SPEED * min(now - self.last, 3.0)             #   how far to accept: 1 m + 2 m/s unseen (max 7 m)
            cands = []
            for d in dets:                                                             #   B2 check each person in view:
                if d['stranger'] or (d['weak'] and not fresh):                         #     stranger, or weak detection when not fresh:
                    continue                                                           #       skip
                lk = self.look(d['sig'])                                               #     clothes match score
                dist = float(np.hypot(*(d['z'] - ref)))                                #     distance from where the owner should be
                ok = lk < (REACQUIRE_LOOK if d['weak'] else need) and dist < (0.5 * reach if d['weak'] else reach)  #     passes if clothes AND distance OK (weak: stricter)
                cands.append((dist, lk, ok, d))
            good = [c for c in cands if c[2]]                                          #   everyone who passed
            if good:                                                                   #   B3 someone passed:
                dist, lk, _, best_d = min(good, key=lambda c: c[0])                    #     CLOSEST passing person = the owner
                if self.kf is None:                                                    #     no guess (after LOST):
                    self.kf = Kalman(best_d['z'], best_d['R'])                         #       start one
                else:                                                                  #     otherwise:
                    self.kf.update(best_d['z'], best_d['R'])                           #       blend their position into the guess
                if fresh and len(good) == 1 and not best_d['weak'] and best_d['sig'] is not None:  #     obvious choice? (one passer, clear detection)
                    self.run_sig = ((1 - SIG_RATE_BODY) * self.run_sig + SIG_RATE_BODY * best_d['sig']).astype(np.float32)  #       clothes memory learns 3%
                    if lk < 0.3:
                        self.save_view(best_d['sig'], now)                             #       very good match: save as a view
                self.why = f"body: {dist:.2f} m from predicted, clothes {lk:.2f} (need <{need})"
                acc = best_d
                self.set_state('BODY', now)                                            #     status: BODY
            else:                                                                      #   B4 nobody passed:
                self.why = ('body: no person detected' if not cands else               #     note why (for log/overlay)
                            'body: best clothes match %.2f (need <%.2f), nearest %.2f m (limit %.2f)' % (
                                min(c[1] for c in cands), need, min(c[0] for c in cands), reach))
                if fresh and now - self.last_det_t < COLOUR_FOLLOW_TIME:               # [B5] COLOUR FALLBACK: seen < 0.7 s and YOLO < 1 s ago
                    cbox, cscore = self.colour_follow(frame)                           #   slide last box onto the owner's clothes colour
                    if cbox is not None:                                               #   colour match good enough?
                        cd = dict(box=cbox, face=None, sig=None, weak=True, colour=True,
                                  owner_face=False, stranger=False)
                        self.measure(cd, depth)                                        #   where is that box?
                        if float(np.hypot(*(cd['z'] - ref))) < 0.5 * reach:            #   close to where the owner should be?
                            self.kf.update(cd['z'], cd['R'])                           #     blend it into the guess
                            dets.append(cd)
                            self.why += f' -> following clothes colour ({cscore:.2f})'
                            acc = cd
                            self.set_state('BODY', now)                                #     status: BODY (by clothes colour)
        else:                                                                          # [C] NOTHING TO GO ON: never locked on, or lost > 10 s
            self.why = (f"waiting to recognise {self.owner_names[0]}'s face" if self.owner_names  #   wait for the owner's face
                        else "waiting for owner_node to name the owner")

        if acc is not None:                                                            # [WRAP-UP] owner found: remember when, which box, where
            self.last, self.last_box, self.last_pos = now, acc['box'], self.kf.x[:2].copy()
            if not acc.get('colour'):
                self.last_det_t = now                                                  #   (a real YOLO detection, not colour)
        elif tracking:                                                                 # not found but was following:
            self.set_state('LOST' if now - self.last > COAST_TIME else 'COASTING', now)  #   < 0.7 s unseen: COASTING, else LOST (drops guess)
        elif self.state == 'LOST' and now - self.since > LOST_HOLD:                    # LOST for 0.5 s:
            self.set_state('SEARCHING', now)                                           #   SEARCHING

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
            self.info_pub.publish(Float32MultiArray(data=[bearing, float(rng)]))        # -> fsm_node
            self.angle_pub.publish(Float32(data=acc['angle']))
            self.depth_pub.publish(Float32(data=float('nan') if acc['depth'] is None else acc['depth']))
            self.box_pub.publish(String(data=json.dumps({'box': [float(v) for v in acc['box'][:4]]})))   # -> hand crop
        self.log_status(now, dt, dets, acc, faces)
        self.fps = 0.8 * self.fps + 0.2 / max(dt, 1e-3)
        if self.image_pub.get_subscription_count() > 0 or self.show_window:   # draw only if someone watches
            pic = self.draw(frame, dets, acc, faces)
            if self.image_pub.get_subscription_count() > 0:
                out = self.bridge.cv2_to_imgmsg(pic, encoding='bgr8')
                out.header = self.color.header
                self.image_pub.publish(out)
            if self.show_window:
                cv2.imshow('RoboPet body tracking', pic)
                cv2.waitKey(1)

    # ------------------------------------------------------------ G. TERMINAL LOG
    # HOW IT WORKS: log_status is called at the end of every process() run but only prints once per
    # log_period.
    # BIGGER PICTURE: the quickest way to see, without the overlay, whether the owner is being found,
    # how, and why not.
    def log_status(self, now: float, dt: float, dets: list, acc: Optional[dict], faces: list) -> None:
        """Prints one status line every log_period seconds: tracking state, what was sent to
        /owner_info and how the owner was found, people and faces seen, frame rate, and why the
        owner wasn't found if they weren't.
        Outputs: a terminal log line."""
        self.loop_fps = 0.8 * self.loop_fps + 0.2 / max(dt, 1e-3)              # smoothed rate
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

    # ------------------------------------------------------------ H. DRAWING (/body/annotated)
    # HOW IT WORKS: draw builds the whole overlay, using tag (labels) and text (panel lines) to write on
    # the image. process() only calls it when someone is watching /body/annotated or show_window is on.
    # BIGGER PICTURE: purely for debugging; it never affects tracking or what's published to the FSM.
    @staticmethod
    def text(frame, text, org, scale=0.55):
        """Writes white text with a thin black outline, readable on any background.
        Outputs: draws on the frame."""
        x, y = org
        for ox, oy in ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)):
            cv2.putText(frame, text, (x + ox, y + oy), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 1, cv2.LINE_AA)
        cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1, cv2.LINE_AA)

    @staticmethod
    def tag(frame, text, x, y, colour, text_colour=(0, 0, 0), scale=0.5):
        """Writes text on a filled coloured label, moved to stay inside the frame.
        Outputs: draws on the frame."""
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
        H, W = frame.shape[:2]
        x, y = max(0, min(int(x), W - tw - 8)), max(0, min(int(y), H - th - 8))
        cv2.rectangle(frame, (x, y), (x + tw + 8, y + th + 8), colour, -1)
        cv2.putText(frame, text, (x + 4, y + th + 4), cv2.FONT_HERSHEY_SIMPLEX, scale, text_colour, 1, cv2.LINE_AA)

    def draw(self, frame: np.ndarray, dets: list, acc: Optional[dict], faces: list) -> np.ndarray:
        """Draws everything the node sees on the camera image: bodies (yellow, orange weak, cyan
        colour-follow, thick green owner), faces (green owner, blue known, red unknown), the hand
        and its sign, the owner's direction, a status panel and the FSM state.
        Outputs: the annotated frame (published on /body/annotated)."""
        H, W = frame.shape[:2]
        YELLOW, ORANGE, CYAN, GREEN = (0, 255, 255), (0, 170, 255), (255, 255, 0), (0, 200, 0)   # BGR
        MAGENTA = (255, 0, 255)

        hand, hand_body = None, None                                           # hand seen < 0.5 s ago -> its body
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
                cv2.rectangle(frame, (x, y), (x + w, y + h), GREEN, 8)        # thick green behind owner
            cv2.rectangle(frame, (x, y), (x + w, y + h), col, 1 if d['weak'] and not d.get('colour') else 2)
            cv2.drawMarker(frame, (x + w // 2, y + h // 2), GREEN if is_owner else col, cv2.MARKER_CROSS, 16, 2)
            what = ('colour only' if d.get('colour') else
                    f"person {d['box'][4]:.2f}" if d['box'][4] > 0 else 'body from face')
            if d['weak'] and not d.get('colour'):
                what = 'weak ' + what
            where = f"{d['angle']:+.0f} deg " + ('no depth' if d['depth'] is None else f"{d['depth']:.2f} m")
            self.tag(frame, f"{what} | {where}", x, min(y + h, H) - 24, col)   # bottom label
            top = who(d) + (f" | {sign()}" if d is hand_body else '')
            self.tag(frame, top, x, y + 4, GREEN if is_owner else col,
                     (255, 255, 255) if is_owner else (0, 0, 0), 0.6)          # name (+ sign) on top
            if is_owner:
                how = 'face' if self.state == 'FACE' else 'clothes colour' if d.get('colour') else 'body'
                self.tag(frame, f"OWNER: {self.current_owner} (by {how})", x, min(y + h, H) - 52, GREEN, (255, 255, 255), 0.55)

        for f in faces:                                                        # every face, named
            a, b, c, e = [int(v) for v in f['box']]
            fc = (0, 200, 0) if f['name'] in self.owner_names else (0, 0, 255) if f['name'] == 'unknown' else (255, 120, 0)
            cv2.rectangle(frame, (a, b), (a + c, b + e), fc, 2)
            self.tag(frame, f"{f['name']} {f['conf']:.2f}", a, b - 22, fc, (255, 255, 255))

        if self.hand_msg is not None and time.time() - self.hand_msg[0] < 0.5 and self.hand_msg[1].get('crop'):
            x0, y0, x1, y1 = [int(v) for v in self.hand_msg[1]['crop']]
            cv2.rectangle(frame, (x0, y0), (x1, y1), MAGENTA, 1)               # hand node's crop square

        if hand is not None:                                                   # hand box + sign (thick if held)
            a, b, c, e = [int(v) for v in hand['box']]
            cv2.rectangle(frame, (a, b), (a + c, b + e), MAGENTA, 3 if hand.get('held') else 2)
            self.tag(frame, f"{hand['label']} {hand['confidence']:.0%}" + (' HELD' if hand.get('held') else ''),
                     a, b + e + 4, MAGENTA, (255, 255, 255))

        if acc is not None:                                                    # owner direction tick at bottom
            fx, _, cx, _ = self.K
            u = int(cx - fx * np.tan(np.radians(acc['angle'])))
            cv2.line(frame, (u, H - 40), (u, H), GREEN, 5)

        n_people = sum(1 for d in dets if not d.get('colour') and not d['weak'])   # status panel lines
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
        frame[:ph] = (frame[:ph] * 0.45).astype(np.uint8)                     # darken panel strip
        for i, t in enumerate(lines):
            self.text(frame, t, (8, 22 + 22 * i))

        fsm_colours = {'STOP': (0, 0, 220), 'FOLLOW': GREEN, 'SEARCH': (0, 140, 255), 'WIGGLE': MAGENTA}   # others grey
        if self.fsm_msg is not None and time.time() - self.fsm_msg[0] < 1.0:
            fsm, fsm_col = self.fsm_msg[1], fsm_colours.get(self.fsm_msg[1], (128, 128, 128))
        else:
            fsm, fsm_col = 'no fsm_node', (128, 128, 128)
        (tw, _), _ = cv2.getTextSize(f"CAR: {fsm}", cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)
        cv2.rectangle(frame, (W - tw - 24, 0), (W, 44), fsm_col, -1)            # CAR: state box, top right
        cv2.putText(frame, f"CAR: {fsm}", (W - tw - 12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                    (255, 255, 255), 2, cv2.LINE_AA)
        return frame


def main(args: Optional[List[str]] = None) -> None:
    """Starts ROS, runs the node until Ctrl-C, then shuts down cleanly.
    Outputs: none."""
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
