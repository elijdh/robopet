import os
import cv2

# repo root; models are the ones the car uses
FACE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MODELS = os.path.join(FACE_DIR, "src", "robopet_perception", "models")

MODEL = os.path.join(MODELS, "face_detection_yunet_2022mar.onnx")
SFACE = os.path.join(MODELS, "face_recognition_sface_2021dec.onnx")

cam = cv2.VideoCapture(0)
ok, frame = cam.read()
h, w = frame.shape[:2]

detector = cv2.FaceDetectorYN.create(MODEL, "", (w, h), 0.9, 0.3)
recognizer = cv2.FaceRecognizerSF.create(SFACE, "")

reference = None

while True:
    ok, frame = cam.read()
    if not ok:
        break

    # Each face row: box (x, y, w, h), 5 landmarks, score
    _, faces = detector.detect(frame)
    if faces is not None:
        for f in faces:
            x, y, bw, bh = f[0:4].astype(int)
            cv2.rectangle(frame, (x, y), (x + bw, y + bh), (0, 255, 0), 2)

            score = f[14]
            cv2.putText(frame, f"{score:.2f}", (x, y - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

            face = recognizer.alignCrop(frame, f)
            feat = recognizer.feature(face)

            if reference is not None:
                # Cosine similarity above ~0.36 means same person
                sim = recognizer.match(reference, feat, cv2.FaceRecognizerSF_FR_COSINE)
                cv2.putText(frame, f"sim {sim:.2f}", (x, y + bh + 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

            cv2.imshow("aligned", face)

    cv2.imshow("webcam", frame)

    # q = quit, r = save current face as reference
    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break
    if key == ord("r") and faces is not None:
        reference = feat
        print("reference saved")

cam.release()
cv2.destroyAllWindows()
