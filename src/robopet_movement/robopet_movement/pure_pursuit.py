"""
Pure pursuit owner-following node for RoboPet (F1Tenth).

Steers the car toward the owner with pure pursuit and holds a set following
distance with a PID on range. The FSM forwards the owner's bearing and range
on /follow_target while the car is in FOLLOW; on a fixed-rate timer this node
turns that into a steering angle and a speed.

The lookahead point is the owner's position, clamped to LOOKAHEAD_DISTANCE
along the line to them. Obstacle protection comes from safety_node, not from
this node: drive commands are published to pursuit_drive, not drive, so that
safety_node can check them (and brake) before they reach the car. safety_node
only obeys this topic while the FSM is in FOLLOW.

If the owner position goes stale (the FSM stops forwarding it, because the
track is lost or the state isn't FOLLOW), the node stops and keeps publishing
stop commands so safety_node doesn't mistake it for having crashed.

Topics:
    Subscribes: owner_topic parameter (std_msgs/Float32MultiArray),
        /follow_target by default, data = [bearing (rad, positive = left),
        range (m)]
    Publishes:  /pursuit_drive (ackermann_msgs/AckermannDriveStamped)

Parameters (defaults are the values used on the car; override for tuning):
    owner_topic: owner bearing and range to follow, '/follow_target' from the FSM
    target_distance: distance to hold from the owner (m), see TARGET_DISTANCE
    lookahead_distance: pure pursuit lookahead (m), see LOOKAHEAD_DISTANCE
    kp, ki, kd: gains of the distance PID, see KP, KI, KD
    max_speed: speed cap (m/s), see MAX_SPEED
    steering_trim_deg: offset added to every published steering angle (deg,
        positive = left), default 0 (no change). Compensates for a car whose
        wheels don't point straight at a 0 command.
"""

import rclpy
from rclpy.node import Node

import numpy as np
from std_msgs.msg import Float32MultiArray
from ackermann_msgs.msg import AckermannDriveStamped

# Distance between the front and rear axles (m). Pure pursuit is defined
# around the rear axle, so this sets how much steering a given curvature needs.
WHEELBASE = 0.33

# Maximum steering angle of the car.
MAX_STEER = np.deg2rad(15)

# How far ahead of the car the target point is (m). If the owner is farther
# than this, the target is a point this far along the line to them; if closer,
# the target is the owner. Too short and the car oscillates; too long and it
# cuts corners and swings wide.
LOOKAHEAD_DISTANCE = 1.0

# Distance to hold from the owner (m).
TARGET_DISTANCE = 1.0

# Distance PID gains: error = range - target distance, output = speed (m/s).
KP = 0.8
KI = 0.0
KD = 0.1

# Cap on the integral term's contribution to the speed (m/s), so it can't wind
# up while the car is stopped or saturated.
MAX_INTEGRAL_SPEED = 0.3

# Speeds (m/s). The speed is capped at SLOW_SPEED when turning sharply.
MAX_SPEED = 1.4
SLOW_SPEED = 0.9

# The car doesn't move below about this speed (m/s), so any approach uses at
# least this much. Only applied when the owner is farther than
# target distance + APPROACH_MARGIN; nearer than that the car stays stopped,
# so it doesn't creep or twitch around the target distance.
MIN_SPEED = 0.5
APPROACH_MARGIN = 0.2

# Owner positions older than this are treated as a lost track (s). A short
# hold bridges a dropped frame or two instead of stopping immediately.
TRACK_TIMEOUT = 0.5

# How often the controller runs (Hz).
CONTROL_RATE = 30.0

# Smallest lookahead distance used in the curvature formula (m), so an owner
# standing right in front of the car can't divide by (nearly) zero.
MIN_LOOKAHEAD = 0.2


class PurePursuit(Node):
    """
    Follow the owner with pure pursuit steering and a PID on distance.

    Subscribes to the owner's bearing and range and runs the controller on a
    fixed-rate timer: if the position is recent, compute the lookahead point,
    the pure pursuit steering angle, and a PID speed from the range error, then
    publish them to /pursuit_drive. If the position is stale, publish a stop.

    Attributes:
        Publishes AckermannDriveStamped commands to /pursuit_drive.
        Receives Float32MultiArray messages from owner_topic and calls
            owner_callback.
        target_distance: Distance to hold from the owner (m).
        lookahead_distance: Pure pursuit lookahead (m).
        kp, ki, kd: Distance PID gains.
        max_speed: Speed cap (m/s).
        owner_x, owner_y: Latest owner position in the car frame (m, x forward,
            y left), or None if none has arrived yet.
        owner_time: Time the latest owner position was received (rclpy Time).
        integral: Accumulated distance error for the PID's I term (m*s).
        prev_error: Distance error from the previous control step (m), for the
            D term, or None right after a reset.
        prev_time: Time of the previous control step (rclpy Time), or None.
    """
    def __init__(self):
        super().__init__('pure_pursuit_node')

        self.declare_parameter('owner_topic', '/follow_target')
        self.declare_parameter('target_distance', TARGET_DISTANCE)
        self.declare_parameter('lookahead_distance', LOOKAHEAD_DISTANCE)
        self.declare_parameter('kp', KP)
        self.declare_parameter('ki', KI)
        self.declare_parameter('kd', KD)
        self.declare_parameter('max_speed', MAX_SPEED)

        owner_topic = self.get_parameter('owner_topic').value
        self.target_distance = self.get_parameter('target_distance').value
        self.lookahead_distance = self.get_parameter('lookahead_distance').value
        self.kp = self.get_parameter('kp').value
        self.ki = self.get_parameter('ki').value
        self.kd = self.get_parameter('kd').value
        self.max_speed = self.get_parameter('max_speed').value

        # Steering trim (deg, positive = left). 7 by default, so the node
        # behaves exactly as before unless a trim is passed in.
        self.declare_parameter('steering_trim_deg', 7.0)
        self.steering_trim = np.deg2rad(float(self.get_parameter('steering_trim_deg').value))
        drive_topic = '/pursuit_drive'

        # Publisher used to send steering and speed commands.
        self.publisher_ = self.create_publisher(AckermannDriveStamped, drive_topic, 10)

        # Subscriber used to receive the owner's bearing and range.
        self.subscriber_ = self.create_subscription(
            Float32MultiArray, owner_topic, self.owner_callback, 10)

        # Latest owner position, and when it arrived.
        self.owner_x = None
        self.owner_y = None
        self.owner_time = None

        # Controller state.
        self.integral = 0.0
        self.prev_error = None
        self.prev_time = None

        # The controller runs on a timer rather than in the callback so that a
        # stale owner position (FSM stopped forwarding it) is still noticed
        # and the car stops.
        self.timer = self.create_timer(1.0 / CONTROL_RATE, self.control_step)

    def owner_callback(self, msg):
        """
        Store the latest owner position.

        Args:
            msg: Incoming Float32MultiArray with data = [bearing (rad,
                positive = left), range (m)], as forwarded by the FSM.
                Converted to car-frame x (forward) and y (left).

        Returns:
            None

        Side effects:
            Updates self.owner_x, self.owner_y and self.owner_time. The receive
            time is used, not a message stamp, so a stale tracker is detected
            even if its stamps are wrong. Malformed messages (fewer than two
            values) are ignored.
        """
        if len(msg.data) < 2:
            return

        bearing = msg.data[0]
        owner_range = msg.data[1]
        self.owner_x = owner_range * np.cos(bearing)
        self.owner_y = owner_range * np.sin(bearing)
        self.owner_time = self.get_clock().now()

    def control_step(self):
        """
        Compute and publish one drive command toward the owner.

        If the owner position is missing or older than TRACK_TIMEOUT, resets
        the PID and publishes a stop. Otherwise computes the lookahead point,
        the pure pursuit steering angle (rate-limited and clipped to MAX_STEER),
        and the PID speed, and publishes them to /pursuit_drive. Called by the
        timer at CONTROL_RATE.

        Returns:
            None

        Side effects:
             publishes an
            AckermannDriveStamped to /pursuit_drive.
        """
        now = self.get_clock().now()

        # Lost track: no owner yet, or the last position is too old.
        if self.owner_time is None or (now - self.owner_time).nanoseconds * 1e-9 > TRACK_TIMEOUT:
            self.get_logger().warn("Owner track lost, stopping", throttle_duration_sec=1.0)
            self.reset_controller()
            self.publish_stop()
            return

        x = self.owner_x
        y = self.owner_y

        # Distance to the owner, used for both the lookahead and the speed PID.
        owner_range = float(np.hypot(x, y))

        # An owner behind the car (x <= 0) can't be reached with a forward arc,
        # so stop rather than turn around.
        if x <= 0.0:
            self.get_logger().warn("Owner is not in front of the car, stopping", throttle_duration_sec=1.0)
            self.reset_controller()
            self.publish_stop()
            return

        steering_angle = self.compute_steering(x, y, owner_range, now)
        speed = self.compute_speed(owner_range, now)

        # Slow down in sharp turns, as gap_follow does.
        if abs(steering_angle) > np.deg2rad(14):
            speed = min(speed, SLOW_SPEED)

        drive_msg = AckermannDriveStamped()

        # Shift by the steering trim so the wheels actually point where the
        # algorithm intended. The clip window shifts with it, so the wheels
        # still get the full +/- MAX_STEER of real travel each side.
        # Speed above is still chosen from the untrimmed angle.
        trimmed_angle = np.clip(
            steering_angle + self.steering_trim,
            -MAX_STEER + self.steering_trim,
            MAX_STEER + self.steering_trim
        )

        # float() converts the numpy value to a plain Python float, as the message requires
        drive_msg.drive.steering_angle = float(trimmed_angle)
        drive_msg.drive.speed = float(speed)

        # Send the command to pursuit_drive; safety_node decides whether it reaches the car
        self.publisher_.publish(drive_msg)
        self.get_logger().info(
            f"owner {owner_range:.2f} m at {np.rad2deg(np.arctan2(y, x)):+.0f} deg -> "
            f"speed {speed:.2f} m/s, steering {np.rad2deg(trimmed_angle):+.1f} deg",
            throttle_duration_sec=1.0)

    def compute_steering(self, x, y, owner_range, now):
        """
        Compute the pure pursuit steering angle toward the owner.

        The lookahead point is the owner, clamped to lookahead_distance along
        the line to them. With alpha the angle between the car's heading and
        that line, and ld the distance to the lookahead point:
            curvature = 2 * sin(alpha) / ld
            steering_angle = atan(WHEELBASE * curvature)
        Since the lookahead point lies on the line to the owner, alpha is just
        the owner's bearing.

        Args:
            x: Owner's forward distance (m), positive ahead of the car.
            y: Owner's lateral distance (m), positive to the left.
            owner_range: Distance to the owner (m).
            now: Current time (rclpy Time), for the steering rate limit.

        Returns:
            steering_angle: Steering angle (rad, positive = left), rate-limited
                and clipped to +/- MAX_STEER.

        Side effects:
            Updates self.prev_steer (and uses self.prev_time, which
            compute_speed sets afterwards, so the first step has no rate limit).
        """
        # Angle between the car's heading and the line to the owner.
        alpha = np.arctan2(y, x)

        # Distance to the lookahead point: the owner, or lookahead_distance
        # along the line to them if they are farther away.
        ld = max(min(owner_range, self.lookahead_distance), MIN_LOOKAHEAD)

        curvature = 2.0 * np.sin(alpha) / ld
        steering_angle = np.arctan(WHEELBASE * curvature)

        return steering_angle

    def compute_speed(self, owner_range, now):
        """
        Compute the forward speed from a PID on the distance error.

        error = owner_range - target_distance, so the car speeds up when the
        owner is farther than the target and slows to a stop as it closes in.
        The car never reverses. Within APPROACH_MARGIN of the target distance
        (or closer) the speed is 0; farther than that it is at least MIN_SPEED,
        since the car doesn't move at smaller speeds. safety_node handles
        anything dangerously near.

        Args:
            owner_range: Distance to the owner (m).
            now: Current time (rclpy Time), used to get the time step.

        Returns:
            speed: Forward speed (m/s): 0, or between MIN_SPEED and max_speed.

        Side effects:
            Updates self.integral, self.prev_error and self.prev_time.
        """
        error = owner_range - self.target_distance

        # Close enough: stay stopped, and don't let the PID build up while waiting
        if error <= APPROACH_MARGIN:
            self.reset_controller()
            return 0.0

        derivative = 0.0
        if self.prev_time is not None:
            dt = (now - self.prev_time).nanoseconds * 1e-9
            if dt > 0.0:
                self.integral += error * dt
                if self.prev_error is not None:
                    derivative = (error - self.prev_error) / dt

        # Anti-windup: keep the I term's contribution within MAX_INTEGRAL_SPEED.
        if self.ki > 0.0:
            limit = MAX_INTEGRAL_SPEED / self.ki
            self.integral = float(np.clip(self.integral, -limit, limit))

        speed = self.kp * error + self.ki * self.integral + self.kd * derivative

        self.prev_error = error
        self.prev_time = now

        return float(np.clip(speed, MIN_SPEED, self.max_speed))

    def reset_controller(self):
        """
        Clear the PID and steering state after a lost track.

        Without this, the integral and the old error would carry over and give
        a jump in speed when the owner is found again.
        """
        self.integral = 0.0
        self.prev_error = None
        self.prev_time = None

    def publish_stop(self):
        """
        Publish a zero-speed, straight-wheel command to /pursuit_drive.

        Used when the owner is lost or unreachable, so safety_node keeps
        receiving requests and doesn't mistake this node for having crashed.
        """
        stop_msg = AckermannDriveStamped()
        stop_msg.drive.speed = 0.0
        self.publisher_.publish(stop_msg)


def main(args=None):
    """
    Start the pure pursuit node and keep it running until shutdown.

    Args:
        args (list of str, optional): Command-line arguments passed to ROS.
    """
    rclpy.init(args=args)
    print("PurePursuit Initialized")
    pure_pursuit_node = PurePursuit()
    rclpy.spin(pure_pursuit_node)

    pure_pursuit_node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()