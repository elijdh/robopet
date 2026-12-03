import os
import cv2
import numpy as np

# repo root; models are the ones the car uses
FACE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MODELS = os.path.join(FACE_DIR, "src", "robopet_perception", "models")

MODEL = os.path.join(MODELS, "face_detection_yunet_2022mar.onnx")
SFACE = os.path.join(MODELS, "face_recognition_sface_2021dec.onnx")
CLF = os.path.join(MODELS, "face_classifier.npz")
MIN_SIM = 0.4

cam = cv2.VideoCapture(0)
ok, frame = cam.read()
h, w = frame.shape[:2]

detector = cv2.FaceDetectorYN.create(MODEL, "", (w, h), 0.9, 0.3)
recognizer = cv2.FaceRecognizerSF.create(SFACE, "")
clf = np.load(CLF)
W, b, names, centroids = clf["W"], clf["b"], clf["names"], clf["centroids"]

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

            z = W @ feat + b
            probs = np.exp(z - z.max())
            probs /= probs.sum()
            best = probs.argmax()
            name = names[best] if centroids[best] @ feat >= MIN_SIM else "unknown"

            colour = (0, 255, 0) if name != "unknown" else (0, 0, 255)
            cv2.rectangle(frame, (x, y), (x + bw, y + bh), colour, 2)
            cv2.putText(frame, f"{name} {probs[best]:.2f}", (x, y - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, colour, 2)

    cv2.imshow("classify", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cam.release()
cv2.destroyAllWindows()
