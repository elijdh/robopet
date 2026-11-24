# RoboPet

Face recognition for RoboPet on the F1Tenth car (ROS 2).

## Files

| File | Purpose |
|---|---|
| `src/robopet_face/robopet_face/face_node.py` | ROS 2 node: recognizes faces in the camera feed and publishes the name |
| `src/robopet_face/` (other files) | ROS 2 package setup |
| `models/face_detection_yunet_2023mar.onnx` | Pretrained face detector (YuNet, OpenCV Model Zoo) |
| `models/face_recognition_sface_2021dec.onnx` | Pretrained face recognizer (SFace, OpenCV Model Zoo) |
| `models/face_classifier.joblib` | Our trained classifier |
| `data/embeddings.npz` | Face embeddings extracted from our training videos |
| `tools/face_training/extract_embeddings.py` | Builds `embeddings.npz` from training videos |
| `tools/face_training/train_classifier.py` | Trains and evaluates the classifier, saves `face_classifier.joblib` |
| `tools/face_training/webcam_classify.py` | Tests the classifier on a laptop webcam |
| `tools/face_training/webcam_detect.py` | Tests face detection and matching on a laptop webcam |

## Run on the car

```
colcon build
source install/setup.bash
ros2 run robopet_face face_node --ros-args -p face_dir:=$(pwd)
```

`face_dir` is the folder containing `models/` and `data/` (default `~/robopet_face`).

## Topics

| Topic | Type | Direction |
|---|---|---|
| `/camera/camera/color/image_raw` | sensor_msgs/Image | in |
| `/face/name` | std_msgs/String | out |
| `/face/annotated` | sensor_msgs/Image | out |
