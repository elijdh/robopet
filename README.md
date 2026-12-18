# RoboPet

A pet-like F1TENTH car that recognizes its owner, follows them around obstacles and responds to hand signs. It's built on ROS 2 and combines face recognition, body tracking, hand-sign recognition and LiDAR navigation, all running on the car.

![RoboPet following its owner around an indoor track](docs/images/demo-follow.gif)

What the car sees as it identifies its owner, reads hand signs and changes state:

![Car camera view with the owner, other people, hand signs and the car's state labelled](docs/images/demo-camera.gif)

## What it does

- **Knows its owner.** It names the faces it was trained on, labels people it isn't sure about `unknown`, and follows one owner at a time.
- **Keeps following when the face is hidden.** It tracks the owner by clothing colour and a Kalman filter that accounts for the car's own motion.
- **Takes commands by hand sign.** There's no remote or voice control.
- **Avoids obstacles.** It steers through free space toward the owner, and a separate safety node brakes when a collision is close.

| Palm | Point | Point down | Thumb sideways |
|---|---|---|---|
| ![Palm sign](docs/images/sign-palm.jpg) | ![Point sign](docs/images/sign-point.jpg) | ![Point down sign](docs/images/sign-point-down.jpg) | ![Thumb sideways sign](docs/images/sign-thumb-side.jpg) |
| Stop | Switch owner | Come | Wiggle |

## How it works

![How the perception, gesture and movement nodes connect](docs/images/system-diagram.png)

1. **Perception** finds faces and bodies in the camera image and works out where the owner is.
2. **Gestures** turns the owner's hand signs into requests.
3. **The state machine** chooses what to do: stop, follow, search, hold or wiggle.
4. **Gap follow** uses the LiDAR to steer toward the owner around obstacles.
5. **Safety** checks every drive command before it reaches the car.

More detail, including the maths and ROS topics:

- [Perception](docs/perception.md): faces, body tracking and owner selection
- [Hand signs](docs/gestures.md): landmarks, classifier and commands
- [Movement and safety](docs/movement.md): state machine, following and braking

## Results

| Test | Result |
|---|---|
| Face recognition, 757 faces from a car-camera session not used in training | 647 named correctly, 109 marked `unknown`, 1 wrong name |
| Face recognition, 7 faces of a person not in the training data | All 7 marked `unknown` |
| Hand signs, 1,639 frames from a separate webcam session | 84% classified correctly |

The face test covered two of the three trained people. The hand-sign model's weak spot is a neutral hand: 221 of 527 neutral frames were read as a sign. To reduce false commands, the car only acts after five matching frames in a row, each with at least 80% confidence.

## Challenges

| Problem | What we did |
|---|---|
| The car's older OpenCV couldn't run some of our models | Used an older YuNet release, and wrote our own NumPy face classifier and YOLO output decoder |
| Pure pursuit drove straight at the owner and ignored obstacles | Combined it with gap follow, so the car picks a free direction first |
| Hand signs weren't recognized beyond about 2 m | Cropped the image around the owner's upper body before looking for hands |

## Team

Built by a team of five for CPEN 391.

| Member | Main work |
|---|---|
| Elijah Chang | Face recognition and training, owner selection, integration on the car |
| Jonathan Wu | Body tracking (`body_node`), HOLD behaviour, documentation |
| Jerry You | Hand-sign data, model training and evaluation, ROS integration |
| David Soberano | Hand landmark pipeline and data collection tools, wiggle behaviour |
| Nolé Farmer | Movement: state machine, pure pursuit, gap follow and safety |

### My contributions (Elijah)

- `face_node` and `tools/face_training/`: face detection, embeddings, and our own softmax classifier, which runs on the car with NumPy only
- `owner_node`: picks the owner and switches owner when someone points
- Cropping hand detection to the owner's upper body, so hands are found from further away
- Launch files, package integration and tuning on the car

## Packages

| Package | Nodes | Purpose |
|---|---|---|
| `robopet_perception` | `face_node`, `body_node`, `owner_node` | Recognizes faces, tracks the body positions, decides who the owner is |
| `robopet_gestures` | `hand_sign_node` | Recognizes hand signs (MediaPipe + our classifier) and sends drive requests |
| `robopet_movement` | `fsm_node`, `pure_pursuit`, `gap_follow_node`, `safety_node`, `gesture_test_node` | Behaviour state machine, following, obstacle avoidance and safety |
| `robopet_bringup` | (launch files only) | Starts everything, or parts of it |

## Setup

This is a public copy of a private course repo. Our face data and the YOLO model were removed, so add these before running:

1. **Face classifier:** put videos of at least two people in `data/videos/`, named `person_session_anything.mp4` (e.g. `alex_s1_front.mp4`), then run:
   ```
   python tools/face_training/extract_embeddings.py
   python tools/face_training/train_classifier.py
   ```
   Launch with `owner_name:=<name>` using one of the names you trained.
2. **Person detector:** export [YOLOv8n](https://docs.ultralytics.com/models/yolov8/) to ONNX at 320x320 and save it as `src/robopet_perception/models/yolov8n.onnx`. `body_node` reads the standard export. The car's OpenCV 4.5.4 needed a version exported without the final decoding layer, which `body_node` also reads.

Then rebuild with `colcon build`.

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
