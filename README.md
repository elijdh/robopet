# RoboPet

Face recognition for RoboPet on the F1Tenth car (ROS 2).

## Files

| File | Purpose |
|---|---|
| `src/robopet_face/robopet_face/face_node.py` | ROS 2 node: recognizes faces in the camera feed and publishes the name |
| `src/robopet_face/` (other files) | ROS 2 package setup |
| `src/robopet_face/models/face_detection_yunet_2022mar.onnx` | Pretrained face detector (YuNet, OpenCV Model Zoo; 2022mar works with OpenCV 4.5.4) |
| `src/robopet_face/models/face_recognition_sface_2021dec.onnx` | Pretrained face recognizer (SFace, OpenCV Model Zoo) |
| `src/robopet_face/models/face_classifier.npz` | Our trained softmax classifier (weights, names, average embeddings) |
| `data/embeddings.npz` | Face embeddings extracted from our training videos |
| `tools/face_training/extract_embeddings.py` | Builds `embeddings.npz` from training videos |
| `tools/face_training/train_classifier.py` | Trains and evaluates the classifier, saves `face_classifier.npz` |
| `tools/face_training/webcam_classify.py` | Tests the classifier on a laptop webcam |
| `tools/face_training/webcam_detect.py` | Tests face detection and matching on a laptop webcam |

## Run on the car

```
colcon build
source install/setup.bash
ros2 run robopet_face face_node --ros-args -p face_dir:=$(pwd)
```

`face_dir` is the folder containing `models/` (default `~/robopet_face`; the launch files use `/home/jetson/f1tenth_ws/src/robopet_face`). The training scripts in `tools/face_training/` use this repo's `src/robopet_face/models/` and `data/`.

## Topics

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
