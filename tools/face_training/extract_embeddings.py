import cv2
import glob
import os
import numpy as np

# repo root; models are the ones the car uses
FACE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MODELS = os.path.join(FACE_DIR, "src", "robopet_perception", "models")

VIDEO_DIR = os.path.join(FACE_DIR, "data/videos")
MODEL = os.path.join(MODELS, "face_detection_yunet_2022mar.onnx")
SFACE = os.path.join(MODELS, "face_recognition_sface_2021dec.onnx")
EVERY = 5
MAX_WIDTH = 1280
MAX_OFFSET = 0.25   # max distance of face centre from frame centre, as a fraction of width

detector = cv2.FaceDetectorYN.create(MODEL, "", (0, 0), 0.9, 0.3)
recognizer = cv2.FaceRecognizerSF.create(SFACE, "")

feats = []
people = []
sessions = []

paths = []
for ext in ("*.mp4", "*.mov", "*.MOV"):
    paths += glob.glob(os.path.join(VIDEO_DIR, ext))

for path in sorted(set(paths)):
    # Filenames are person_session_*.ext
    name = os.path.basename(path)
    person, session = name.split("_")[:2]

    cap = cv2.VideoCapture(path)
    frame_i = 0
    kept = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_i += 1
        if frame_i % EVERY != 0:
            continue

        if frame.shape[1] > MAX_WIDTH:
            scale = MAX_WIDTH / frame.shape[1]
            frame = cv2.resize(frame, None, fx=scale, fy=scale)

        h, w = frame.shape[:2]
        detector.setInputSize((w, h))
        _, faces = detector.detect(frame)
        if faces is not None:
            # Keep the most central face to skip bystanders
            centre_x = faces[:, 0] + faces[:, 2] / 2
            offset = np.abs(centre_x - w / 2) / w
            if offset.min() > MAX_OFFSET:
                continue
            f = faces[offset.argmin()]
            face = recognizer.alignCrop(frame, f)
            feats.append(recognizer.feature(face).flatten())
            people.append(person)
            sessions.append(session)
            kept += 1

    cap.release()
    print(f"{name}: {kept} faces")

print(f"total: {len(feats)} faces")

np.savez(os.path.join(FACE_DIR, "data/embeddings.npz"),
         feats=np.array(feats, dtype=np.float32),
         people=np.array(people),
         sessions=np.array(sessions))
print("saved", np.array(feats).shape)
