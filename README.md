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

## Body tracking (`body_node`)

`body_node` finds every person with YOLOv8n, decides which one is the owner (using `face_node`'s names and `owner_node`'s choice of owner), and tells `fsm_node` where they are. When the owner's face isn't visible it follows them by clothes colour and a Kalman filter.

### Body topics

| Topic | Type | Direction |
|---|---|---|
| `/face/detections` | std_msgs/String (JSON) | in (from `face_node`) |
| `/owner/name` | std_msgs/String (latched) | in (from `owner_node`) |
| `/owner_info` | std_msgs/Float32MultiArray | out |
| `/people/nearest` | std_msgs/Float32 | out |
| `/owner/box` | std_msgs/String (JSON) | out |
| `/owner/state` | std_msgs/String | out |
| `/owner/angle`, `/owner/depth` | std_msgs/Float32 | out (debug) |
| `/body/annotated` | sensor_msgs/Image | out (debug) |

- `/owner_info`: `[bearing (rad, + = left), range (m)]` of the owner's body centre, measured from the camera. Only sent on frames where the owner was found; silence means "owner not visible".
- `/people/nearest`: distance (m) from the camera to the nearest person of any identity, every frame; `inf` when nobody is seen. Used by `fsm_node`'s HOLD state.
- `/owner/box`: `{"box": [x, y, w, h]}` of the owner's body, so `hand_sign_node` can look for hands around them.
- `/owner/state`: `SEARCHING`, `FACE`, `BODY`, `COASTING` or `LOST`.

### Main functions

| Function | Takes | Does / outputs |
|---|---|---|
| `PersonDetector.__call__` | camera frame | Runs YOLOv8n at 320x320 and returns `[x, y, w, h, score]` per person |
| `PersonDetector.decode_raw` | raw 144 x 2100 model output | Turns it into boxes and person scores (the model's removed last layer, so it runs on OpenCV 4.5.4) |
| `shirt_area` | body box | The torso rectangle: below the head, middle 60% wide, one box-width tall |
| `torso_signature` | frame + body box | Clothes fingerprint: 16 hue x 8 saturation colour histogram of the torso, summing to 1 |
| `sig_dist` | two fingerprints | Bhattacharyya distance: 0 = same colours, 1 = nothing alike |
| `Kalman` | position measurements | Owner's position and velocity in the car frame (see below) |
| `on_odom` / `ego_delta` | odometry | How far the car moved and turned since the last frame (`dx`, `dy`, `dyaw`) |
| `centre_depth` | depth image + box | Median of a 5x5 depth patch at the box centre (0.3-6 m readings only), or None |
| `measure` | body box + depth | Bearing, depth, position `[x forward, y left]` and its uncertainty `R` |
| `look` | a body's fingerprint | Best clothes match against the owner's memory (`anchor_sig`, `run_sig`, gallery) |
| `save_view` | owner's fingerprint | Adds it to the gallery (max 12) if it looks new (>= 0.15 different, >= 0.5 s apart) |
| `colour_follow` | frame | Fallback when YOLO misses the owner: slides the last box onto their clothes colour (meanShift) |
| `process` | (timer, up to 10 Hz) | Main loop: detect, measure, predict, pick the owner, publish |

### Position from a body box (`measure`)

The depth camera gives the forward distance along its axis at the box-centre pixel `(u, v)`:

```
x     = depth (median of 5x5 patch), plus the 10 deg tilt fix and cam_x (0.30 m) to the rear axle
y     = -(u - cx) * depth / fx          (left/right, from how far the pixel is off-centre)
angle = atan2(cx - u, fx)               (sent to the FSM, + = left)
range = depth / cos(angle)              (straight-line distance, sent to the FSM)
```

The tracker works in rear-axle coordinates (base_link) because that is the frame odometry reports. What is sent to the FSM is relative to the camera.

### Kalman filter

State `x = [px, py, vx, vy]`: the owner's position (m) and velocity (m/s) in the car's current frame (forward, left), from the rear axle.

`P`, `Q`, `R` and `S` track how uncertain the prediction and each measurement are; together they decide how far each new measurement moves the estimate, so the output is a smoothed owner position and velocity that leans on the camera for left/right and on the prediction for distance.

Each frame:

```
1. ego:     p <- Rot(-dyaw) (p - [dx, dy]),  v <- Rot(-dyaw) v      (remove the car's own motion)
2. predict: p <- p + v*dt,  P <- F P F' + Q                         (velocity unchanged)
3. gate:    d2 = nu' S^-1 nu,  nu = measured - predicted             (> 25 = too far off, restart)
4. update:  K = P H' S^-1,  x <- x + K nu,  P <- (I - K H) P         (blend measurement in)
```

- The gain `K` is the trust dial: close to 1 when the prediction is unsure, close to 0 when the measurement is noisy. The camera is accurate sideways, so sideways surprises are trusted more than distance ones.
- Velocity is never computed from two positions. It starts at 0 with +/-1 m/s uncertainty and is corrected by `K` from each surprise, settling within a few frames.
- `ego` and `predict` run every frame; `update` runs when a body is confirmed as the owner.

### Choosing the owner each frame (`process`, step 4)

```
1. FACE:   owner's face on a body (3 results in a row to first lock) -> that body; state FACE
2. BODY:   else, clothes match + nearest to Kalman prediction (within 10 s of losing them) -> state BODY
3. COLOUR: else, follow clothes colour for up to 1 s
Not found: COASTING -> LOST after 0.7 s -> SEARCHING after 0.5 s
```

### Clothes memory

| Name | What it is | Updated |
|---|---|---|
| `anchor_sig` | Snapshot of the owner's clothes at first lock | Never after first lock |
| `run_sig` | Running average of how the clothes look lately | 10% toward each face-confirmed frame, 3% for clear body-only frames |
| `gallery` | Up to 12 different views (front, side, back) | When a confirmed view is >= 0.15 different from all saved ones |

A body passes the clothes check if it is close enough to any one of these.
