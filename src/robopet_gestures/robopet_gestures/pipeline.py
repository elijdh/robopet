"""
Frame -> stable hand-sign command.

    pipeline = GesturePipeline()            # loads checkpoints/gesture_model.npz if present
    result = pipeline.process(frame_bgr)    # every camera frame
    result.command                          # e.g. "palm", or None = no command

Safety rules from the proposal (section 1, "Hand signs"):
  - only act on predictions with confidence >= conf_threshold
  - the same gesture must hold for hold_frames frames in a row
  - losing the hand, or "no_gesture", means NO command (car stops / holds)
"""
import os
from dataclasses import dataclass
from typing import Optional

import numpy as np

from robopet_gestures.hand_landmarks import HandTracker, normalize

DEFAULT_MODEL_PATH = os.path.join("checkpoints", "gesture_model.npz")
CONF_THRESHOLD = 0.8
HOLD_FRAMES = 5


class FingerCountPlaceholder:
    """Stand-in until the trained model exists: counts extended fingers.
    Same interface as classifier.GestureModel."""

    classes = ["fist", "palm", "no_gesture"]
    _FINGERS = [(8, 6), (12, 10), (16, 14), (20, 18)]  # (tip, middle joint)

    def predict(self, features):
        p = np.asarray(features).reshape(21, 2)  # wrist is already at (0, 0)
        extended = sum(np.linalg.norm(p[tip]) > 1.1 * np.linalg.norm(p[mid])
                       for tip, mid in self._FINGERS)
        if extended == 0:
            return "fist", 0.9
        if extended == 4:
            return "palm", 0.9
        return "no_gesture", 0.6


class CommandSmoother:
    """Turns noisy per-frame predictions into a stable command."""

    def __init__(self, threshold=CONF_THRESHOLD, hold_frames=HOLD_FRAMES):
        self.threshold, self.hold_frames = threshold, hold_frames
        self.candidate, self.count = None, 0

    def update(self, label, confidence):
        """label=None means no hand. Returns the command, or None for 'no command'."""
        # Break the streak when tracking is lost, the hand is neutral or confidence is too low.
        if label is None or confidence < self.threshold or label == "no_gesture":
            self.candidate, self.count = None, 0
            return None
        # Only consecutive predictions of the same pose count toward the five-frame default.
        if label == self.candidate:
            self.count += 1
        else:
            self.candidate, self.count = label, 1
        # A held gesture keeps returning its label until confidence or pose changes.
        return label if self.count >= self.hold_frames else None


def load_model(path=DEFAULT_MODEL_PATH):
    """Trained model if it exists, otherwise the finger-count placeholder."""
    if os.path.exists(path):
        from robopet_gestures.classifier import GestureModel
        return GestureModel(path), "trained model"
    return FingerCountPlaceholder(), "placeholder"


class HandCrop:
    """Square image region over a person's upper body, where their hands will be.

    MediaPipe shrinks its whole input to about 192 px before looking for a palm, so a
    hand 2-3 m away is only a few pixels in the full frame. Giving it this region
    instead keeps the hand big enough to find.

    Attributes:
        region: (x0, y0, x1, y1) in frame pixels, or None for the full frame.
    """

    def __init__(self, width_scale=2.2, height_scale=0.7, centre=0.3, move=0.15, resize=0.25):
        self.width_scale, self.height_scale, self.centre = width_scale, height_scale, centre
        self.move, self.resize = move, resize
        self.region = None

    def update(self, box, frame_shape):
        """Pick the region for this frame.

        The region only changes when the person has moved or changed size noticeably;
        a crop that shifts every frame breaks MediaPipe's tracking between frames.

        Args:
            box: [x, y, w, h] of the person in frame pixels, or None.
            frame_shape: the frame's shape.

        Returns:
            (x0, y0, x1, y1), or None to use the full frame.
        """
        if box is None:
            self.region = None
            return None
        H, W = frame_shape[:2]
        x, y, w, h = box[:4]
        side = min(max(w * self.width_scale, h * self.height_scale), W, H)
        cx, cy = x + w / 2, y + h * self.centre
        if self.region is not None:
            x0, y0, x1, y1 = self.region
            old_side = max(x1 - x0, y1 - y0)
            shift = np.hypot(cx - (x0 + x1) / 2, cy - (y0 + y1) / 2)
            if shift < self.move * old_side and abs(side / old_side - 1) < self.resize:
                return self.region
        x0 = int(np.clip(cx - side / 2, 0, W - side))
        y0 = int(np.clip(cy - side / 2, 0, H - side))
        self.region = (x0, y0, x0 + int(side), y0 + int(side))
        return self.region


@dataclass
class GestureResult:
    landmarks: Optional[np.ndarray]  # (21, 2) pixels, or None if no hand
    label: Optional[str]             # this frame's raw prediction
    confidence: float
    command: Optional[str]           # smoothed command; None = do nothing


class GesturePipeline:
    def __init__(self, model_path=DEFAULT_MODEL_PATH,
                 conf_threshold=CONF_THRESHOLD, hold_frames=HOLD_FRAMES):
        self.model, self.model_name = load_model(model_path)
        self.tracker = HandTracker()
        self.smoother = CommandSmoother(conf_threshold, hold_frames)

    def process(self, frame_bgr, region=None):
        """Run one frame, optionally only inside region (x0, y0, x1, y1).
        Landmarks are always returned in full-frame pixels."""
        if region is None:
            pts = self.tracker.landmarks(frame_bgr)
        else:
            x0, y0, x1, y1 = region
            pts = self.tracker.landmarks(frame_bgr[y0:y1, x0:x1])
            if pts is not None:
                pts = pts + np.array([x0, y0], dtype=np.float32)
        features = normalize(pts) if pts is not None else None
        if features is None:
            label, conf = None, 0.0
        else:
            label, conf = self.model.predict(features)
        # Expose the raw guess for debugging and the filtered command for the controller.
        return GestureResult(pts, label, conf, self.smoother.update(label, conf))

