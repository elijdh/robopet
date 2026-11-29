# RoboPet

A pet-like F1Tenth car (ROS 2): it recognizes its owner, follows them, and responds to hand signs.

## Packages

| Package | Nodes | Purpose |
|---|---|---|
| `robopet_perception` | `face_node`, `body_node`, `owner_node` | Recognizes faces, tracks the owner's body, decides who the owner is |
| `robopet_gestures` | `hand_sign_node` | Recognizes hand signs (MediaPipe + our classifier) and sends drive requests |
| `robopet_movement` | `fsm_node`, `pure_pursuit`, `gap_follow_node`, `safety_node`, `gesture_test_node` | Behaviour state machine, following, obstacle avoidance and safety |
| `robopet_bringup` | (launch files only) | Starts everything, or parts of it |

## Run on the car

```
colcon build
source install/setup.bash
ros2 launch robopet_bringup robopet.launch.py camera:=true
```

Start the car hardware separately. Other launch files in `robopet_bringup`:

| Launch file | Starts |
|---|---|
| `robopet.launch.py` | Everything below |
| `perception.launch.py` | Face, body and owner nodes (`camera:=true` also starts the RealSense) |
| `gestures.launch.py` | Hand sign node |
| `movement.launch.py` | FSM, pure pursuit, gap follow, safety |
| `hand_drive.launch.py` | Gestures and movement, without perception |

Launch arguments (e.g. `owner_name:=elijah`, `wiggle_steer_deg:=20.0`) reach every included file.

The models in `src/robopet_perception/models/` are installed with the package and used by default. `face_dir:=<folder>` points `face_node` and `body_node` at a different folder holding `models/`.

## Face training

| File | Purpose |
|---|---|
| `src/robopet_perception/models/face_detection_yunet_2022mar.onnx` | Pretrained face detector (YuNet, OpenCV Model Zoo; 2022mar works with OpenCV 4.5.4) |
| `src/robopet_perception/models/face_recognition_sface_2021dec.onnx` | Pretrained face recognizer (SFace, OpenCV Model Zoo) |
| `src/robopet_perception/models/face_classifier.npz` | Our trained classifier (weights, names, average embeddings) |
| `src/robopet_perception/models/yolov8n.onnx` | Person detector for `body_node` (raw-head export for OpenCV 4.5.4) |
| `data/embeddings.npz` | Face embeddings extracted from our training videos |
| `tools/face_training/extract_embeddings.py` | Builds `embeddings.npz` from training videos in `data/videos/` |
| `tools/face_training/extract_bag.py` | Adds faces from ROS 2 bags to `embeddings.npz` |
| `tools/face_training/train_classifier.py` | Trains and evaluates the classifier, saves `face_classifier.npz` |
| `tools/face_training/webcam_classify.py` | Tests the classifier on a laptop webcam |
| `tools/face_training/webcam_detect.py` | Tests face detection and matching on a laptop webcam |

The scripts use this repo's `src/robopet_perception/models/` and `data/`. After retraining, rebuild so the car uses the new classifier.

## Face topics

| Topic | Type | Direction |
|---|---|---|
| `/camera/camera/color/image_raw` | sensor_msgs/Image | in |
| `/face/name` | std_msgs/String | out |
| `/face/annotated` | sensor_msgs/Image | out |
| `/face/detections` | std_msgs/String (JSON) | out |

`/face/detections` example:

```
{"stamp": {"sec": 1764000000, "nanosec": 123000000},
 "faces": [{"name": "elijah", "name_conf": 0.93, "face_conf": 0.97, "box": [412, 180, 96, 120]}]}
```

- `name_conf`: softmax probability that the face is `name` (0-1). It only compares
  against people we trained on, so a stranger can still score high. The name is
  `"unknown"` when the face's cosine similarity to that person's average embedding
  is below `min_conf`.
- `face_conf`: YuNet score that the box is a face at all (0-1). Low values usually
  mean a small, distant, side-on or blurry face.
- `box`: `[x, y, w, h]`, top-left corner plus width and height, in pixels of
  `/camera/camera/color/image_raw`.
