"""
Shared hand-landmark code for RoboPet hand signs.

The classifier only works if training data and live data go through the
EXACT same steps. If you change normalize(), bump FEATURE_VERSION: old models
will then refuse to load instead of silently failing.

Landmark order (MediaPipe): 0 wrist, 1-4 thumb, 5-8 index, 9-12 middle,
13-16 ring, 17-20 pinky (each finger: base -> tip).
"""
import cv2
import mediapipe as mp
import numpy as np

FEATURE_VERSION = "v1-xy-pixels-wrist-maxdist"
NUM_LANDMARKS = 21
NUM_FEATURES = NUM_LANDMARKS * 2  # 42


class HandTracker:
    """Wraps MediaPipe Hands.

    static_image_mode=False: for video (faster, tracks between frames).
    static_image_mode=True:  for unrelated photos, e.g. the HaGRID dataset.
    """

    def __init__(self, static_image_mode=False, min_detection_confidence=0.6):
        self._hands = mp.solutions.hands.Hands(
            static_image_mode=static_image_mode,
            max_num_hands=1,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=0.5,
        )

    def landmarks(self, frame_bgr):
        """Return a (21, 2) array of PIXEL coordinates, or None if no hand.

        Pixels (not MediaPipe's 0..1) so the hand's shape isn't stretched by
        the image's aspect ratio: HaGRID photos and the car camera have
        different shapes, and pixels make them comparable.
        """
        # OpenCV supplies BGR channels. MediaPipe expects the same pixels in RGB order.
        res = self._hands.process(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        if not res.multi_hand_landmarks:
            return None
        h, w = frame_bgr.shape[:2]
        lm = res.multi_hand_landmarks[0].landmark
        return np.array([[p.x * w, p.y * h] for p in lm], dtype=np.float32)

    def close(self):
        self._hands.close()


def normalize(pts):
    """(21, 2) pixel landmarks -> 42 features for the classifier.

    The wrist moves to (0, 0) and the farthest landmark ends up at distance 1,
    so the features ignore where the hand is and how big it looks.
    Returns None for a degenerate hand (all points on top of each other).
    """
    pts = np.asarray(pts, dtype=np.float32)
    # Point 0 is the wrist. Subtract its x and y from every joint.
    pts = pts - pts[0]
    # axis=1 gives one wrist-to-joint distance per row. Use the longest as the hand size.
    scale = float(np.max(np.linalg.norm(pts, axis=1)))
    if scale < 1e-6:
        return None
    return (pts / scale).flatten()
