# Hand signs

[Back to the main README](../README.md)

How hand signs become commands.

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
