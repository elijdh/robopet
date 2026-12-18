# Perception

[Back to the main README](../README.md)

How the car recognizes faces, tracks bodies and chooses its owner.

## Face training

| File | Purpose |
|---|---|
| `src/robopet_perception/models/face_detection_yunet_2022mar.onnx` | Pretrained face detector (YuNet, OpenCV Model Zoo; 2022mar works with OpenCV 4.5.4) |
| `src/robopet_perception/models/face_recognition_sface_2021dec.onnx` | Pretrained face recognizer (SFace, OpenCV Model Zoo) |
| `src/robopet_perception/models/face_classifier.npz` | Trained classifier: weights, names, average embeddings (not included, see [Setup](../README.md#setup)) |
| `src/robopet_perception/models/yolov8n.onnx` | Person detector for `body_node` (not included, see [Setup](../README.md#setup)) |
| `data/embeddings.npz` | Face embeddings extracted from training videos (not included, see [Setup](../README.md#setup)) |
| `tools/face_training/extract_embeddings.py` | Builds `embeddings.npz` from the videos in `data/videos/` |
| `tools/face_training/extract_bag.py` | Adds faces from ROS 2 bags to `embeddings.npz` |
| `tools/face_training/train_classifier.py` | Trains and evaluates the classifier, saves `face_classifier.npz` |
| `tools/face_training/webcam_classify.py` | Tests the classifier on a laptop webcam |
| `tools/face_training/webcam_detect.py` | Tests face detection and matching on a laptop webcam |

Our training videos and face embeddings are private and not included.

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

### How `face_node` names a face

Runs on every 3rd colour frame (`every_n`) to save CPU.

```
1. YuNet finds each face (score >= 0.9) and 5 landmarks (eyes, nose, mouth corners)
2. SFace aligns the face and turns it into 128 numbers (an embedding), scaled to length 1
3. Our softmax classifier: probs = softmax(W . embedding + b) -> best person + name_conf
4. Stranger check: cosine similarity to that person's average embedding < min_conf (0.4) -> "unknown"
```

The softmax always picks one of the trained people, so step 4 is what lets a stranger be called `unknown`.

### How a face is recognized (the maths)

```
1. Detect:   YuNet gives each face's box, 5 landmarks and a score; keep score >= 0.9, drop boxes overlapping > 30%
2. Align:    the 5 landmarks rotate and scale the face to a standard 112x112 crop
3. Embed:    SFace turns the crop into f (128 numbers);  e = f / |f|   (length 1, so only the direction matters)
4. Classify: z = W e + b                                    one score per trained person
             p_k = e^(z_k - max z) / sum_j e^(z_j - max z)   -> best person k, name_conf = p_k
5. Check:    sim = c_k . e                                   cosine similarity to person k's average embedding
             sim < min_conf (0.4) -> "unknown"              (1 = same direction, 0 = unrelated)
```

- `W`, `b` (softmax / logistic regression) are trained by gradient descent on the embeddings from our training videos; `c_k` is the average of person k's training embeddings, scaled to length 1. Both are stored in `face_classifier.npz`.

### Face node functions

| Function | Does |
|---|---|
| `image_callback` | Every 3rd frame: finds every face, names it, draws it and publishes `/face/name`, `/face/detections` and `/face/annotated` |
| `classify` | Aligns one face, makes its embedding, runs the softmax and the `unknown` check; returns name + confidence |

## Body tracking (`body_node`)

`body_node` finds every person with YOLOv8n, decides which one is the owner (using `face_node`'s names and `owner_node`'s choice of owner), and tells `fsm_node` where they are. When the owner's face isn't visible it follows them by clothes colour and a Kalman filter. It also finds the closest distance to a body and tells 'fsm_node' what the distance is.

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
| `torso_signature` | frame + body box | Clothes fingerprint: 16 hue x 8 saturation colour histogram of the torso, summing to 1 |
| `Kalman` | position measurements | Owner's position and velocity in the car frame (see below) |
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

![Kalman filter steps for one frame: ego-motion, predict, gate, update](images/kalman-filter.png)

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

## Owner selection (`owner_node`)

`owner_node` decides **who** the owner is; `body_node` then finds and follows that person.

| Topic | Type | Direction |
|---|---|---|
| `/face/detections` | std_msgs/String (JSON) | in (from `face_node`) |
| `/owner/switch_request` | std_msgs/String | in (from `fsm_node`) |
| `/gesture/point` | std_msgs/String (JSON) | in (from `hand_sign_node`) |
| `/owner/name` | std_msgs/String (latched) | out |

- **First owner:** the first registered name (`owner_name`, default `elijah,jerry,nole`) that `face_node` names in 3 results in a row.
- **Switching** (`point` hand sign -> `fsm_node` -> `/owner/switch_request`): candidates are the other known faces seen in the last second (`recent_window`).
  - Pointing: the nearest candidate on the side (left/right in the image) the finger points to. The finger must point mostly sideways (`min_point_side`).
  - No pointing direction: switches only if exactly one candidate is in view.
- `/owner/name` is latched, so nodes that start later still get the current owner.

| Function | Does |
|---|---|
| `faces_callback` | Remembers recently seen known faces and locks onto the first owner |
| `switch_callback` | Picks the new owner on a switch request, or logs why it can't |
| `pointed_at` | Nearest candidate on the side the finger points to |
