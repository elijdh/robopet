# Movement and safety

[Back to the main README](../README.md)

How the car decides what to do, drives and brakes.

## Behaviour state machine (`fsm_node`)

![State machine: STOP, FOLLOW, SEARCH, HOLD and WIGGLE](images/state-machine.png)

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
