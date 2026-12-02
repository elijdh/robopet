# name and student number: Elijah Chang 71382071

# Fused LiDAR + camera AEB. Same TTC check as milestone3's safety_node, run on both /scan and
# /camera_scan. The car brakes if EITHER sensor says brake. A sensor that stops
# publishing is ignored; if both stop, the car brakes.

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.signals import SignalHandlerOptions
import time

import numpy as np
from sensor_msgs.msg import LaserScan
from nav_msgs.msg import Odometry
from ackermann_msgs.msg import AckermannDriveStamped
from std_msgs.msg import String

# Automatic Emergency Braking params (same as safety_node)
TTC_THRESHOLD = 0.7         # s, brake when TTC drops below this
TTC_RELEASE_THRESHOLD = 1.0  # s, TTC needed (along with CLEAR_DISTANCE) to release
CLEAR_DISTANCE = 0.5         # m, free space needed ahead to release the brake
# s, the brake stays on at least this long after it last triggered. Once the car
# stops, TTC is infinite at once, so without this the brake would release
# immediately and the car could lurch forward and brake again (a jolt).
BRAKE_HOLD_TIME = 0.5
CONE_ANGLE_DEG = 45          # only beams within +/- this many degrees of forward

# Half the car's width plus a little extra (m). Only obstacles inside this
# strip in front of the car keep the brake on, not ones off to the side.
CAR_HALF_WIDTH = 0.25

# Extra width each side of the car strip used for the TTC check (m)
TTC_STRIP_MARGIN = 0.05

# Path prediction. The car's strip is bent along the arc the current steering
# command will drive, instead of always pointing straight ahead, so a wall the
# car is turning away from doesn't trigger or hold the brake.
WHEELBASE = 0.33             # m, front to rear axle (measure the car)
LIDAR_TO_REAR_AXLE = 0.27    # m, LiDAR is this far ahead of the rear axle (measure the car)
# Fraction of the commanded steering trusted for the prediction (0..1).
# Below 1 because the servo lags and the tyres slip, so the real path is wider
# (closer to straight) than the command suggests. 0 = old straight-only check.
STEER_TRUST = 0.8

# Max rate forwarded speed may increase (m/s per s), so the car eases off
# after a brake instead of lunging straight to full speed (from milestone2)
MAX_ACCEL = 2.0

# Sensor health
STALE_TIMEOUT = 0.25         # s, no scan for this long -> sensor treated as dead
HEALTH_CHECK_PERIOD = 0.05   # s, how often we check (also re-sends the stop while braking)

# Speed cap while the car is searching with gap follow (m/s). Gap follow's own
# speeds go up to 2.3 m/s, too fast for looking around for the owner.
SEARCH_SPEED = 0.5

# Which source each FSM state obeys. States not listed obey the FSM itself.
# FOLLOW's source comes from the follow_source parameter: 'gap' (gap follow's
# follow mode, default) or 'pursuit' (pure pursuit).
SOURCE_FOR_STATE = {'SEARCH': 'gap'}

class SensorState:
    """What the node tracks for one sensor (LiDAR or camera).

    Attributes:
        name: Label used in log messages ("LIDAR" or "CAMERA").
        braking: True while this sensor wants the brake on.
        path_distance: Closest obstacle straight ahead in the car's strip (m).
        last_scan_time: Node clock time of the last scan, or None if none yet.
        stale: True when no scan has arrived within STALE_TIMEOUT.
        brake_time: time.monotonic() when the brake last triggered.
    """

    def __init__(self, name):
        self.name = name
        self.braking = False
        self.brake_time = 0.0
        self.path_distance = np.inf
        self.last_scan_time = None
        self.stale = True  # stale until the first scan arrives


class SafetyNode(Node):
    def __init__(self):
        super().__init__('safety_node')
        self.last_active_request = None
        self.last_fsm_state = None
        self.velocity = 0.0          # Forward speed from odometry (m/s)
        self.steer = 0.0             # Last requested steering, trim removed (rad, + = left)
        self.steer_cmd = 0.0         # Last requested steering as sent, trim included (rad)

        # Steering trim (deg, + = left), same value gap_follow_node adds to every
        # command. Removed before path prediction, since a command equal to the
        # trim means the car is really driving straight. 0 = no change.
        self.declare_parameter('steering_trim_deg', 0.0)
        self.steering_trim = np.deg2rad(float(self.get_parameter('steering_trim_deg').value))
        self.declare_parameter('follow_source', 'gap')
        self.source_for_state = dict(SOURCE_FOR_STATE, FOLLOW=self.get_parameter('follow_source').value)
        self.out_speed = 0.0        # Last speed actually sent to the car
        self.last_request_time = None  # Time of last forwarded drive request
        self.fsm_state = 'STOP'      # Latest state from the FSM; decides which source is obeyed

        self.lidar = SensorState('LIDAR')
        self.camera = SensorState('CAMERA')

        self.publisher_ = self.create_publisher(AckermannDriveStamped, 'drive', 10)

        # One subscription per sensor; both run the same check on their own state
        self.lidar_subscription = self.create_subscription(
                LaserScan,
                'scan',
                lambda msg: self.scan_callback(msg, self.lidar),
                qos_profile_sensor_data)
        self.camera_subscription = self.create_subscription(
                LaserScan,
                'camera_scan',
                lambda msg: self.scan_callback(msg, self.camera),
                qos_profile_sensor_data)
        self.odom_subscription = self.create_subscription(
                Odometry,
                'odom',
                self.odom_callback,
                qos_profile_sensor_data)
        # Drive requests come from two sources, but only one is obeyed at a time,
        # chosen by the FSM state (see active_source)
        self.fsm_state_subscription = self.create_subscription(
                String, 
                'fsm_state', 
                self.fsm_state_callback, 
                10)
        self.fsm_drive_subscription = self.create_subscription(
                AckermannDriveStamped, 
                'fsm_drive',
                lambda msg: self.drive_request_callback(msg, 'fsm'), 
                10)
        self.pursuit_drive_subscription = self.create_subscription(
                AckermannDriveStamped, 
                'pursuit_drive',
                lambda msg: self.drive_request_callback(msg, 'pursuit'), 
                10)
        self.gap_drive_subscription = self.create_subscription(
            AckermannDriveStamped, 
            'drive_request',
            lambda msg: self.drive_request_callback(msg, 'gap'), 
            10)

        # Notices sensors that have gone quiet, and keeps re-sending the stop
        # while braking even if every scan and the gap follower stop publishing
        self.health_timer = self.create_timer(HEALTH_CHECK_PERIOD, self.health_check)

    def check_scan(self, msg):
        """Run the TTC check on one scan (same maths as safety_node).

        For each beam in a forward cone (+/- CONE_ANGLE_DEG), the range rate is
        estimated from the car's forward velocity and TTC = r / max(-r_dot, 0).

        Args:
            msg (sensor_msgs.msg.LaserScan): A LiDAR or camera scan.

        Returns:
            tuple: (min_ttc, worst_range, worst_angle_deg, path_distance)
                min_ttc: Smallest TTC over the cone (s), inf if nothing is closing.
                worst_range, worst_angle_deg: Range (m) and angle (deg, + = left)
                    of the beam with the smallest TTC, for logging.
                path_distance: Closest obstacle straight ahead inside the car's
                    strip (m), inf if the strip is empty.
        """
        ranges = np.array(msg.ranges)
        angles = msg.angle_min + np.arange(len(ranges)) * msg.angle_increment

        # Skip inf/NaN, out-of-range readings and beams outside the cone
        valid_beams = (np.isfinite(ranges)
                       & (ranges >= msg.range_min)
                       & (ranges <= msg.range_max)
                       & (np.abs(angles) <= np.deg2rad(CONE_ANGLE_DEG)))
        safe_ranges = np.where(valid_beams, ranges, 0.0)

        # Each beam's sideways offset from the predicted path, and how far
        # along the path it is
        offset, along = self.path_offsets(safe_ranges, angles)

        # Beams inside the strip the car will drive through
        in_path = valid_beams & (offset <= CAR_HALF_WIDTH)
        if np.any(in_path):
            path_distance = np.min(along[in_path])
        else:
            path_distance = np.inf

        # Negative range rate = getting closer; only those beams get a finite TTC
        range_rate = -self.velocity * np.cos(angles)
        # Only beams in a strip a little wider than the car can trigger the
        # brake, so walls the car is driving or turning past don't
        ttc_beams = valid_beams & (offset <= CAR_HALF_WIDTH + TTC_STRIP_MARGIN)
        closing_beams = ttc_beams & (range_rate < 0)
        ttc = np.full(len(ranges), np.inf)
        ttc[closing_beams] = ranges[closing_beams] / -range_rate[closing_beams]

        worst = np.argmin(ttc)
        return ttc[worst], ranges[worst], np.rad2deg(angles[worst]), path_distance

    def path_offsets(self, ranges, angles):
        """Measure each beam against the arc the current steering will drive.

        The car turns about a point beside its rear axle, so the LiDAR moves
        along a circle around that point. Driving straight, this is exactly
        the old check: offset = |y| and along = x.

        Args:
            ranges (np.ndarray): Beam ranges (m), 0 for invalid beams.
            angles (np.ndarray): Beam angles (rad, + = left).

        Returns:
            tuple: (offset, along)
                offset: Sideways distance from each point to the LiDAR's path (m).
                along: Distance along the path to each point (m).
        """
        x = ranges * np.cos(angles)  # m ahead of the LiDAR
        y = ranges * np.sin(angles)  # m to the left of the LiDAR

        curvature = np.tan(STEER_TRUST * self.steer) / WHEELBASE  # 1/m, + = left
        if abs(curvature) < 1e-3:
            # Effectively straight
            return np.abs(y), x

        # Turning centre, in the LiDAR frame: beside the rear axle
        radius = 1.0 / curvature  # signed, + = left
        cx, cy = -LIDAR_TO_REAR_AXLE, radius
        # Radius of the circle the LiDAR itself travels on
        lidar_radius = np.hypot(LIDAR_TO_REAR_AXLE, radius)

        dist = np.hypot(x - cx, y - cy)
        offset = np.abs(dist - lidar_radius)

        # Angle the car must turn through to reach each point, in its
        # direction of travel (counter-clockwise for a left turn), in [0, 2pi)
        start = np.arctan2(0.0 - cy, 0.0 - cx)
        point = np.arctan2(y - cy, x - cx)
        swept = np.mod((point - start) * np.sign(curvature), 2 * np.pi)
        along = lidar_radius * swept

        return offset, along

    def scan_callback(self, msg, sensor):
        """Update one sensor's braking flag from its latest scan.

        Engages when TTC drops below TTC_THRESHOLD. Releases once TTC is above
        TTC_RELEASE_THRESHOLD, the car's strip is clear for CLEAR_DISTANCE, and
        BRAKE_HOLD_TIME has passed since the brake last triggered.

        Args:
            msg (sensor_msgs.msg.LaserScan): The incoming scan.
            sensor (SensorState): The sensor this scan came from.
        """
        # Heard from this sensor, so it's alive
        sensor.last_scan_time = self.get_clock().now()
        if sensor.stale:
            sensor.stale = False
            #self.get_logger().info(f"{sensor.name} scans arriving")

        min_ttc, worst_range, worst_angle, sensor.path_distance = self.check_scan(msg)

        if min_ttc < TTC_THRESHOLD:
            if not sensor.braking:
                self.get_logger().info(
                    f"{sensor.name} braking: TTC {min_ttc:.2f}s, obstacle "
                    f"{worst_range:.2f}m at {worst_angle:.0f} deg")
            sensor.braking = True
            sensor.brake_time = time.monotonic()
        elif (sensor.braking and min_ttc > TTC_RELEASE_THRESHOLD
                and sensor.path_distance > CLEAR_DISTANCE
                and time.monotonic() - sensor.brake_time >= BRAKE_HOLD_TIME):
            sensor.braking = False
            # self.get_logger().info(
            #     f"{sensor.name} clear, nothing in the car's path within {CLEAR_DISTANCE}m")

        if self.should_brake():
            self.push_brake_request()

    def health_check(self):
        """Mark sensors stale if they've gone quiet, and keep braking if needed."""
        now = self.get_clock().now()
        for sensor in (self.lidar, self.camera):
            if sensor.last_scan_time is None:
                continue  # still waiting for the first scan
            age = (now - sensor.last_scan_time).nanoseconds * 1e-9
            if age > STALE_TIMEOUT and not sensor.stale:
                sensor.stale = True
                # Drop its old decision so a dead sensor can't hold the brake on forever
                sensor.braking = False
                #self.get_logger().warn(
                #    f"{sensor.name} stale (no scan for {age:.2f}s), ignoring it")

        if self.should_brake():
            self.push_brake_request()

    def should_brake(self):
        """Decide whether the car must stop right now.

        Returns:
            bool: True if the race is finished, both sensors are stale, or any
                live sensor wants the brake on.
        """
        now = time.monotonic()
        if (self.last_active_request is None or now - self.last_active_request > 0.5
                or self.last_fsm_state is None or now - self.last_fsm_state > 0.5):
            return True
        if self.lidar.stale and self.camera.stale:
            return True  # blind: stopping is the only safe option
        return ((not self.lidar.stale and self.lidar.braking)
                or (not self.camera.stale and self.camera.braking))

    def brake_reason(self):
        """Why should_brake() is True, for the log."""
        now = time.monotonic()
        if self.last_active_request is None or now - self.last_active_request > 0.5:
            return 'no recent request from the active source'
        if self.last_fsm_state is None or now - self.last_fsm_state > 0.5:
            return 'no recent /fsm_state'
        if self.lidar.stale and self.camera.stale:
            return 'no /scan or /camera_scan (blind)'
        who = [s.name for s in (self.lidar, self.camera) if not s.stale and s.braking]
        return 'TTC brake from ' + ', '.join(who) if who else 'unknown'

    def odom_callback(self, odom):
        """Update the vehicle's current forward velocity from odometry.

        Args:
            odom (nav_msgs.msg.Odometry): Only twist.twist.linear.x is used.
        """
        # Forward speed in m/s; positive = moving forward (sign matches safety_node)
        self.velocity = -odom.twist.twist.linear.x

    def fsm_state_callback(self, msg):
        """Remember the FSM state, which decides whose drive requests we obey."""
        self.last_fsm_state = time.monotonic()
        if msg.data != self.fsm_state:
            self.last_active_request = None
            self.push_brake_request()
            #self.get_logger().info(f"FSM state {msg.data}: obeying {self.source_for_state.get(msg.data, 'fsm')}")
        self.fsm_state = msg.data

    def active_source(self):
        """Which source may drive in the current FSM state."""
        return self.source_for_state.get(self.fsm_state, 'fsm')

    def drive_request_callback(self, msg, source):
        """Forward a drive request to the car if it comes from the active source.

        Requests from the inactive sources are dropped. Speed is capped at
        SEARCH_SPEED in SEARCH. Braking blocks forward commands, but stop and
        reverse still pass. Otherwise the speed increase is limited to MAX_ACCEL.

        Args:
            msg (ackermann_msgs.msg.AckermannDriveStamped): Requested command.
            source (str): 'fsm', 'pursuit' or 'gap', which topic it arrived on.
        """
        if source != self.active_source():
            return

        self.last_active_request = time.monotonic()
        if self.fsm_state == 'SEARCH':
            msg.drive.speed = min(msg.drive.speed, SEARCH_SPEED)

        # Record the steering first, even if blocked below: it's the direction
        # the car will go once the brake releases
        # (trim removed for prediction; the raw command is kept for the brake message)
        self.steer_cmd = msg.drive.steering_angle
        self.steer = msg.drive.steering_angle - self.steering_trim

        if self.should_brake() and msg.drive.speed != 0:
            self.get_logger().warn(
                f"DRIVE BLOCKED: {source} asked {msg.drive.speed:.2f} m/s, brake because {self.brake_reason()}",
                throttle_duration_sec=1.0)
            self.push_brake_request()
        else:
            now = time.monotonic()
            dt = 0.0 if self.last_request_time is None else min(now - self.last_request_time, 0.1)
            self.last_request_time = now
            if msg.drive.speed > self.out_speed:
                msg.drive.speed = min(msg.drive.speed, self.out_speed + MAX_ACCEL * dt)
            self.out_speed = msg.drive.speed

            self.publisher_.publish(msg)
            self.get_logger().info(
                f'DRIVE: state={self.fsm_state} source={source} speed={msg.drive.speed:.2f} m/s '
                f'steering={np.rad2deg(msg.drive.steering_angle):.1f} deg -> drive',
                throttle_duration_sec=1.0)

    def system_interrupt_handler(self):
        """Handle Ctrl-C / SIGINT cleanly: send one last stop before shutting down."""
        #self.get_logger().info("Interrupt received, braking and shutting down...")
        self.push_brake_request()

    def push_brake_request(self):
        """Publish a zero-speed Ackermann command to stop the car."""
        brake_message = AckermannDriveStamped()
        brake_message.drive.speed = 0.0
        brake_message.drive.steering_angle = float(self.steer_cmd)
        self.publisher_.publish(brake_message)
        #self.get_logger().info(
        #    f'DRIVE: STOP (safety hold) | state={self.fsm_state} lidar_stale={self.lidar.stale} camera_stale={self.camera.stale}',
        #    throttle_duration_sec=2.0)
        # Next forward command ramps up from zero
        self.out_speed = 0.0


def main(args=None):
    # Turn off rclpy's own Ctrl-C handler. Otherwise it shuts ROS down before
    # the finally block runs and the last brake message can't be published.
    rclpy.init(args=args, signal_handler_options=SignalHandlerOptions.NO)
    node = SafetyNode()

    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        try:
            node.system_interrupt_handler()
            time.sleep(0.1)  # give the brake message time to go out
        except Exception as e:
            print(f"Failed to send brake on shutdown: {e}")
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()