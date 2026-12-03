"""
Add faces from ROS 2 bags (.db3) of /camera/camera/color/image_raw to embeddings.npz.
Reads the bag with sqlite3, so ROS is not needed on the laptop.

Usage: python extract_bag.py <person> <session> <bag folder> [<bag folder> ...]
"""
import glob
import os
import sqlite3
import struct
import sys

import cv2
import numpy as np

# repo root; models are the ones the car uses
FACE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MODELS = os.path.join(FACE_DIR, "src", "robopet_perception", "models")

DATA = os.path.join(FACE_DIR, "data/embeddings.npz")
MODEL = os.path.join(MODELS, "face_detection_yunet_2022mar.onnx")
SFACE = os.path.join(MODELS, "face_recognition_sface_2021dec.onnx")
TOPIC = "/camera/camera/color/image_raw"
EVERY = 2


def read_string(buf, i):
    i = (i + 3) & ~3
    n = struct.unpack_from("<I", buf, i)[0]
    return buf[i + 4:i + 4 + n - 1].decode(), i + 4 + n


def decode_image(buf):
    """Decode a CDR-serialised sensor_msgs/Image into a BGR numpy array."""
    i = 4 + 8                                   # encapsulation header, stamp
    _, i = read_string(buf, i)                  # frame_id
    i = (i + 3) & ~3
    height, width = struct.unpack_from("<II", buf, i)
    encoding, i = read_string(buf, i + 8)
    i += 1                                      # is_bigendian
    i = (i + 3) & ~3
    step, n = struct.unpack_from("<II", buf, i)
    img = np.frombuffer(buf, np.uint8, n, i + 8).reshape(height, step)[:, :width * 3]
    img = img.reshape(height, width, 3)
    return cv2.cvtColor(img, cv2.COLOR_RGB2BGR) if encoding == "rgb8" else img.copy()


def bag_frames(folder):
    db = sqlite3.connect(glob.glob(os.path.join(folder, "*.db3"))[0])
    (topic_id,) = db.execute("SELECT id FROM topics WHERE name = ?", (TOPIC,)).fetchone()
    for (data,) in db.execute(
            "SELECT data FROM messages WHERE topic_id = ? ORDER BY timestamp", (topic_id,)):
        yield decode_image(bytes(data))


def main():
    person, session, folders = sys.argv[1], sys.argv[2], sys.argv[3:]
    detector = cv2.FaceDetectorYN.create(MODEL, "", (0, 0), 0.9, 0.3)
    recognizer = cv2.FaceRecognizerSF.create(SFACE, "")

    new = []
    for folder in folders:
        kept = 0
        for frame_i, frame in enumerate(bag_frames(folder)):
            if frame_i % EVERY != 0:
                continue
            h, w = frame.shape[:2]
            detector.setInputSize((w, h))
            _, faces = detector.detect(frame)
            if faces is None:
                continue
            # Largest face is the person being recorded
            f = faces[(faces[:, 2] * faces[:, 3]).argmax()]
            new.append(recognizer.feature(recognizer.alignCrop(frame, f)).flatten())
            kept += 1
        print(f"{os.path.basename(folder)}: {kept} faces")

    d = dict(np.load(DATA))
    d["feats"] = np.concatenate([d["feats"], np.array(new, dtype=np.float32)])
    d["people"] = np.concatenate([d["people"], np.full(len(new), person)])
    d["sessions"] = np.concatenate([d["sessions"], np.full(len(new), session)])
    np.savez(DATA, **d)
    print(f"added {len(new)} faces as {person}/{session}, total {len(d['people'])}")


if __name__ == "__main__":
    main()
