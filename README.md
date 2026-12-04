# RoboPet

A pet-like F1Tenth car (ROS 2): it recognizes its owner, follows them, and responds to hand signs.

## Packages

| Package | Nodes | Purpose |
|---|---|---|
| `robopet_perception` | `face_node`, `body_node`, `owner_node` | Recognizes faces, tracks the body positions, decides who the owner is |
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
| `tools/face_training/extract_embeddings.py` | Builds `embeddings.npz` from the training videos (Google Drive, see below) |
| `tools/face_training/extract_bag.py` | Adds faces from ROS 2 bags to `embeddings.npz` |
| `tools/face_training/train_classifier.py` | Trains and evaluates the classifier, saves `face_classifier.npz` |
| `tools/face_training/webcam_classify.py` | Tests the classifier on a laptop webcam |
| `tools/face_training/webcam_detect.py` | Tests face detection and matching on a laptop webcam |

The training videos are in a public [Google Drive folder](REMOVED), not the repo. To rebuild `embeddings.npz`, download them into `data/videos/`.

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

## Hand signs (`hand_sign_node`)

`hand_sign_node` turns camera frames into one-off movement requests. Training scripts and results are in `hand-sign/`.

| Topic | Type | Direction |
|---|---|---|
| `/camera/camera/color/image_raw` | sensor_msgs/Image | in |
| `/owner/box` | std_msgs/String (JSON) | in (from `body_node`) |
| `/hand_gesture` | std_msgs/String | out (to `fsm_node`) |
| `/gesture/point` | std_msgs/String (JSON) | out (to `owner_node`) |
| `/gesture/hand` | std_msgs/String (JSON) | out (to `body_node`'s overlay) |
| `/gesture/status` | std_msgs/String (JSON) | out (debug) |

| Sign | Request |
|---|---|
| `palm` | `stop` |
| `point` | `switch_owner` |
| `point_down` | `come` |
| `thumb_side` | `wiggle` |

```
hand_sign_node -> pipeline.py: HandCrop (square over the owner's upper body from /owner/box, so far hands stay findable)
                               hand_landmarks.py: MediaPipe -> 21 hand points -> 42 numbers (wrist at 0, size 1)
                               classifier.py: small neural network (42 -> 128 -> 64 -> 5) -> sign + confidence
                               CommandSmoother: confidence >= 0.8 for 5 frames in a row -> stable sign
               -> command_gate.py: send each request once (resets after 1 s with no sign)
```

- If camera frames stop for 1 s, it sends one `stop`. It also sends `stop` on shutdown.
- `classifier.py` runs the network with NumPy only, so scikit-learn isn't needed on the car.

### How a hand sign is recognized (the maths)

```
1. Landmarks:   MediaPipe gives 21 points (wrist + 4 per finger) as 0-1 fractions; x width, x height -> pixels
2. Normalize:   p_i = p_i - p_wrist              (wrist at 0, so position in the image doesn't matter)
                s   = max_i |p_i|;  p_i = p_i / s (furthest point at distance 1, so size doesn't matter)
                flatten -> 42 numbers  (rotation is kept: pointing down vs sideways must stay different)
3. Standardize: f_j = (f_j - mean_j) / spread_j  (same units as the training data)
4. Network:     h1 = ReLU(W0 f  + b0)   42 -> 128     ReLU(a) = max(0, a)
                h2 = ReLU(W1 h1 + b1)  128 -> 64
                z  =      W2 h2 + b2    64 -> 5       one score per sign
5. Softmax:     p_k = e^(z_k - max z) / sum_j e^(z_j - max z)  -> probabilities summing to 1
                sign = the largest p_k, confidence = that p_k
6. Smoother:    counts only if confidence >= 0.8 and sign != no_gesture; same sign 5 frames in a row -> stable
7. Gate:        stable sign -> its request (palm -> stop, ...), sent once; resets after 1 s with no sign
```

- `W0..W2`, `b0..b2` and the means/spreads were learned by training on labelled webcam recordings and are stored in `gesture_model.npz`.
- For `point`, the direction sent to `owner_node` is fingertip (point 8) minus index knuckle (point 5), in image pixels.

### Model settings (`MLPClassifier` in `hand-sign/scripts/train.py`)

| Setting | Value | Meaning |
|---|---|---|
| `hidden_layer_sizes` | `(128, 64)` | Two hidden layers of 128 and 64 neurons (42 -> 128 -> 64 -> 5, about 14,000 learned numbers) |
| `max_iter` | `300` | At most 300 passes through the training data |
| `random_state` | `0` | Same starting weights every time, so retraining gives the same model |
| `activation` (default) | `relu` | Hidden neurons output `max(0, value)`; the output uses softmax |
| `solver` (default) | `adam` | How the weights are adjusted after each batch of examples |

### Hand sign functions

| File | Function / class | Does |
|---|---|---|
| `hand_sign_node.py` | `on_image` | Each frame: picks the crop, runs the pipeline, publishes `/gesture/hand` and `/gesture/point`, sends new requests |
| | `watchdog` | Sends one `stop` if camera frames stop for 1 s |
| `pipeline.py` | `GesturePipeline.process` | One frame: crop -> landmarks -> classifier -> smoother; returns landmarks, raw sign, confidence, stable sign |
| | `HandCrop.update` | Square over the owner's upper body; only moves when they move noticeably |
| | `CommandSmoother.update` | Returns the sign once it is seen confidently 5 frames in a row |
| `hand_landmarks.py` | `HandTracker.landmarks` | MediaPipe: 21 hand points in pixels, or None |
| | `normalize` | 21 points -> 42 numbers (wrist at 0, size 1) |
| `classifier.py` | `GestureModel.predict` | Runs the small neural network; returns sign + confidence |
| `command_gate.py` | `CommandGate.update` | Turns a held sign into its request, sent once |

## Behaviour state machine (`fsm_node`)

`fsm_node` decides what the car is doing. It only sends a drive request itself in STOP, WIGGLE and HOLD; in the other states it publishes its state and `safety_node` obeys the right follower.

| Topic | Type | Direction |
|---|---|---|
| `/hand_gesture` | std_msgs/String | in |
| `/owner_info` | std_msgs/Float32MultiArray | in (from `body_node`) |
| `/people/nearest` | std_msgs/Float32 | in (from `body_node`) |
| `/fsm_state` | std_msgs/String | out (every 0.05 s) |
| `/fsm_drive` | ackermann_msgs/AckermannDriveStamped | out (to `safety_node`) |
| `/follow_target` | std_msgs/Float32MultiArray | out (owner bearing + range, in FOLLOW) |
| `/owner/switch_request` | std_msgs/String | out (to `owner_node`) |

| State | Car does | Who drives (sends request to safety) |
|---|---|---|
| `STOP` | Stands still (start-up state) | `fsm_node` |
| `FOLLOW` | Drives toward the owner | `gap_follow_node` (or `pure_pursuit` if `follow_source:=pursuit`) |
| `SEARCH` | Wanders through open gaps looking for the owner | `gap_follow_node` |
| `HOLD` | Owner lost but someone within 2 m: stands still | `fsm_node` |
| `WIGGLE` | Swings the steering left and right 3 times, standing still | `fsm_node` |

```
Gestures:  stop -> STOP (always, even mid-wiggle)
           come -> FOLLOW if the owner is visible, else STOP
           wiggle -> WIGGLE (from STOP, FOLLOW or HOLD)
           switch_owner -> STOP + /owner/switch_request
Owner:     owner seen = /owner_info within the last 0.5 s (owner_timeout)
           FOLLOW -> owner lost -> HOLD (person within 2 m) or SEARCH
           SEARCH -> owner seen -> FOLLOW;  person within 2 m -> HOLD;  10 s -> STOP
           HOLD   -> owner seen -> FOLLOW;  nobody within 2 m for 1 s -> SEARCH
           WIGGLE -> done -> STOP
```

### FSM functions

| Function | Does |
|---|---|
| `gesture_callback` | Applies the gesture rules above (stop, come, wiggle, switch_owner) |
| `timer_callback` | Every 0.05 s: runs the current state (timeouts, HOLD/SEARCH checks, wiggle steering) and republishes the state |
| `transition` | Switches state and restarts the state timer |

## Gap follow (`gap_follow_node`)

Drives with the LiDAR in two modes, chosen by `/fsm_state`. Commands go to `/drive_request` so `safety_node` checks them first.

| Topic | Type | Direction |
|---|---|---|
| `/scan` | sensor_msgs/LaserScan | in |
| `/follow_target` | std_msgs/Float32MultiArray | in (from `fsm_node`) |
| `/fsm_state` | std_msgs/String | in |
| `/drive_request` | ackermann_msgs/AckermannDriveStamped | out |

- **SEARCH** (any state but FOLLOW): follow-the-gap. Only the front 180 degrees are used. Obstacle edges are widened by the car's half-width, a safety bubble is cleared around the closest point, and the car steers into the deepest open gap at 0.7 m/s.
- **FOLLOW:** the LiDAR beams that hit the owner (from the camera's bearing and range) are marked as the goal, not an obstacle.
  - It steers toward the free direction closest to the owner, using pure pursuit (`curvature = 2 sin(angle) / lookahead`).
  - Speed is `0.8 x (range - 1.75 m)`, clipped to 0.5-0.7 m/s, and 0 once within 0.2 m of the target distance.
  - It stops if the owner is behind the car, no direction is free, something is within 1.2 m ahead, or `/follow_target` is older than 0.5 s.
- `steering_trim_deg` is added to every steering command, for a car whose wheels don't point straight at 0.

### Gap follow functions

| Function | Does |
|---|---|
| `scan_callback` | Each scan: SEARCH drives toward the deepest gap; FOLLOW calls `follow_step` |
| `follow_step` | One FOLLOW command: marks the owner's beams, avoids obstacles, steers toward the owner, sets speed |
| `find_owner_beams` | LiDAR beams that hit the owner (near their bearing and range) |
| `choose_follow_angle` | The free direction closest to the owner |

## Pure pursuit (`pure_pursuit`)

Alternative follower (`follow_source:=pursuit` on `safety_node`). No obstacle avoidance of its own; `safety_node` brakes for it.

| Topic | Type | Direction |
|---|---|---|
| `/follow_target` | std_msgs/Float32MultiArray | in (from `fsm_node`) |
| `/pursuit_drive` | ackermann_msgs/AckermannDriveStamped | out (to `safety_node`) |

```
Steering: lookahead point = the owner, at most 1.0 m along the line to them
          curvature = 2 sin(bearing) / lookahead,  steering = atan(wheelbase x curvature)   (max 15 deg)
Speed:    PID on (range - 1.0 m), 0.5-1.4 m/s, 0 within 0.2 m of the target; max 0.9 m/s in sharp turns
Stops:    owner behind the car, or /follow_target older than 0.5 s
```

### Pure pursuit functions

| Function | Does |
|---|---|
| `control_step` | Timer, 30 Hz: stops if the owner is stale or behind, otherwise publishes steering + speed |
| `compute_steering` | Pure pursuit steering angle toward the owner |
| `compute_speed` | PID speed from the distance error |

## Safety (`safety_node`)

The only node that publishes to `/drive`. It picks whose drive requests to obey from the FSM state, and brakes on time-to-collision.

| Topic | Type | Direction |
|---|---|---|
| `/fsm_state` | std_msgs/String | in |
| `/fsm_drive`, `/drive_request`, `/pursuit_drive` | ackermann_msgs/AckermannDriveStamped | in |
| `/scan`, `/camera_scan` | sensor_msgs/LaserScan | in |
| `/odom` | nav_msgs/Odometry | in |
| `/drive` | ackermann_msgs/AckermannDriveStamped | out (to the car) |

- **Source:** SEARCH obeys gap follow; FOLLOW obeys gap follow or pure pursuit (`follow_source`); every other state obeys `fsm_node`. Requests from the other sources are dropped. A state change sends a stop first.
- **Time-to-collision brake:** for beams in a +/-45 degree cone and inside the strip the car will drive through (following the current steering arc), `TTC = range / closing speed`. Below 0.7 s -> brake. It releases once TTC > 1.0 s and 0.5 m is clear ahead (held for at least 0.5 s). LiDAR and camera scans are checked separately; either can brake.
- **Also brakes when:** no request from the active source or no `/fsm_state` for 0.5 s, or both scans have stopped (blind). A sensor quiet for 0.25 s is ignored.
- **Limits:** speed capped at 0.7 m/s in SEARCH; speed-ups limited to 1.5 m/s^2. Stop and reverse commands always pass.

### Safety functions

| Function | Does |
|---|---|
| `drive_request_callback` | Forwards a request to `/drive` if it's from the active source, capping speed and blocking forward motion while braking |
| `scan_callback` | Updates one sensor's brake flag (on below 0.7 s TTC, off once clear) |
| `check_scan` | Time-to-collision for each beam in the car's path; returns the worst one |
| `health_check` | Every 0.05 s: marks quiet sensors as stale and keeps braking if needed |
