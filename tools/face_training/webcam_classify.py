import os
import cv2
import numpy as np
import joblib

FACE_DIR = os.path.expanduser("~/robopet_face")

MODEL = os.path.join(FACE_DIR, "models/face_detection_yunet_2023mar.onnx")
SFACE = os.path.join(FACE_DIR, "models/face_recognition_sface_2021dec.onnx")
CLF = os.path.join(FACE_DIR, "models/face_classifier.joblib")
MIN_CONF = 0.7

cam = cv2.VideoCapture(0)
ok, frame = cam.read()
h, w = frame.shape[:2]

detector = cv2.FaceDetectorYN.create(MODEL, "", (w, h), 0.9, 0.3)
recognizer = cv2.FaceRecognizerSF.create(SFACE, "")
clf = joblib.load(CLF)

while True:
    ok, frame = cam.read()
    if not ok:
        break

    _, faces = detector.detect(frame)
    if faces is not None:
        for f in faces:
            x, y, bw, bh = f[0:4].astype(int)

            face = recognizer.alignCrop(frame, f)
            feat = recognizer.feature(face).flatten()
            feat = feat / np.linalg.norm(feat)

            probs = clf.predict_proba([feat])[0]
            best = probs.argmax()
            name = clf.classes_[best] if probs[best] >= MIN_CONF else "unknown"

            colour = (0, 255, 0) if name != "unknown" else (0, 0, 255)
            cv2.rectangle(frame, (x, y), (x + bw, y + bh), colour, 2)
            cv2.putText(frame, f"{name} {probs[best]:.2f}", (x, y - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, colour, 2)

    cv2.imshow("classify", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cam.release()
cv2.destroyAllWindows()
