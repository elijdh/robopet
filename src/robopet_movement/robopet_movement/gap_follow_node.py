"""
Follow-the-gap node for Milestone 5 (F1Tenth), LiDAR.

Reactive obstacle avoidance using the LiDAR scan on /scan. On
every scan the node cleans up the readings, widens every obstacle edge by half
the car's width (disparity extender), blocks out a safety bubble around the
nearest obstacle, finds the deepest open gap in front of the car, and steers
toward the centre of the deepest part of that gap.

The node has two modes, chosen by the FSM state:
    SEARCH (and any state but FOLLOW): plain follow-the-gap, steering into
        the deepest gap.
    FOLLOW: follow the owner around obstacles. The owner's beams are marked
        as the goal instead of an obstacle, the car steers toward the free
        direction closest to the owner (straight at them when the line to
        them is clear), and the speed comes from a PID on the owner's range
        so the car holds target_distance, capped by the clear distance ahead.
        If the owner position goes stale the car stops; the FSM decides when
        to switch to SEARCH.

Drive commands are published to drive_request, not drive, so that
safety_node can check them before they reach the car.

Topics:
    Subscribes: scan_topic parameter (sensor_msgs/LaserScan), /scan by default
                owner_topic parameter (std_msgs/Float32MultiArray),
                    /follow_target by default, data = [bearing (rad, positive
                    = left), range (m)], forwarded by the FSM in FOLLOW
                state_topic parameter (std_msgs/String), /fsm_state by default
    Publishes:  /drive_request (ackermann_msgs/AckermannDriveStamped)

Parameters (defaults are the values used on the car; override for tuning):
    scan_topic: scan to follow, '/scan' from the LiDAR
    owner_topic: owner bearing and range, '/follow_target' from the FSM
    state_topic: FSM state, '/fsm_state' from the FSM
    bubble_radius: safety bubble radius (m), see BUBBLE_RADIUS
    target_distance: distance to hold from the owner (m), see TARGET_DISTANCE
    kp, ki, kd: gains of the distance PID, see KP, KI, KD
    max_follow_speed: speed cap while following (m/s), see MAX_FOLLOW_SPEED
    bearing_offset_deg: added to the owner's bearing (deg, positive = left),
        default 0. Corrects a camera that isn't lined up with the LiDAR's
        forward direction.
    steering_trim_deg: offset added to every published steering angle (deg,
        positive = left), default 0 (no change). Compensates for a car whose
        wheels don't point straight at a 0 command.
"""

import rclpy
from rclpy.node import Node

import numpy as np
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Float32MultiArray, String
from rclpy.qos import qos_profile_sensor_data
from ackermann_msgs.msg import AckermannDriveStamped

# Maximum scan distance that we care about (m). inf readings (nothing hit)
# become MAX_RANGE here.
# Any reading larger than this is clipped to MAX_RANGE. Capping makes all
# "far enough" beams read the same value, so the car aims at the middle of a
# wide open area instead of chasing whichever single beam reads furthest.
# Too low and a long corridor looks the same as a short pocket; too high and
# the car wiggles toward individual far beams.
MAX_RANGE = 2.25

# Readings closer than this are treated as noise (or the car's own body) (m).
MIN_RANGE = 0.05

# Physical safety radius around the closest obstacle (m), default for the
# bubble_radius parameter. The bubble blocks arcsin(radius / d) each side of
# the closest beam, so closer obstacles block a wider arc. A smaller radius
# lets the car keep steering closer to walls, with less clearance.
BUBBLE_RADIUS = 0.30

# Largest half-width the bubble may block (rad). Without a cap, a wall closer
# than bubble_radius blanks 90 degrees each side, wiping out that whole half of
# the scan and pushing the car toward the opposite wall.
MAX_BUBBLE_ANGLE = np.deg2rad(50)

# Disparity extender.
# A jump larger than DISPARITY_THRESHOLD between two neighbouring beams is
# treated as an obstacle edge (m).
DISPARITY_THRESHOLD = 0.1
# How far each obstacle edge is widened into the open space beside it:
# half the car's width plus a small margin (m).
CAR_HALF_WIDTH = 0.32

# Maximum steering angle of the car.
MAX_STEER = np.deg2rad(15)

# Speed is chosen from the clear distance along the steering direction,
# interpolated linearly between these points (and held flat outside them).
# Distances must stay below MAX_RANGE, since readings are capped there.
SPEED_DISTANCES = [0.5, 1.25, 2.0]  # m clear along the path
SPEED_LIMITS = [0.6, 1.4, 2.3]     # m/s at those distances

# Half-width of the window of beams around the steering direction used to
# measure clear distance (rad). Several beams instead of one reduces noise.
SPEED_WINDOW = np.deg2rad(5)

# Smoothing of the published speed (exponential moving average, 0..1).
# Higher = reacts faster. Slowing down reacts faster than speeding up.
SPEED_ALPHA_DOWN = 0.5
SPEED_ALPHA_UP = 0.2

MIN_GAP = 0.3

# --- FOLLOW mode ---

# Distance between the front and rear axles (m), for the pure pursuit
# steering formula used while following.
WHEELBASE = 0.33

# Pure pursuit lookahead (m): the car steers toward a point this far along
# the chosen direction, or the owner if they are nearer.
LOOKAHEAD_DISTANCE = 1.0

# Smallest lookahead used in the curvature formula (m), so an owner right in
# front of the car can't divide by (nearly) zero.
MIN_LOOKAHEAD = 0.2

# Half the width of a person as the LiDAR sees them (m). Beams within this of
# the owner's bearing, at about the owner's range, are the owner, not an
# obstacle.
OWNER_HALF_WIDTH = 0.3

# How much nearer than the owner's range a reading inside the owner's beams
# can be and still count as the owner (m). Anything nearer is an obstacle
# between the car and the owner, and is kept.
OWNER_RANGE_TOLERANCE = 0.4

# A direction is free to drive in only if it is clear for at least this far,
# or up to the owner if they are nearer (m).
FOLLOW_CLEARANCE = 1.5

# The steering direction is kept at least this far inside the edges of the
# chosen gap (rad), or at the gap's centre if the gap is narrower than that.
GAP_EDGE_MARGIN = np.deg2rad(3)

# Distance to hold from the owner (m).
TARGET_DISTANCE = 1.75

# Distance PID gains: error = range - target distance, output = speed (m/s).
KP = 0.8
KI = 0.0
KD = 0.2

# Cap on the integral term's contribution to the speed (m/s), so it can't
# wind up while the car is stopped or saturated.
MAX_INTEGRAL_SPEED = 0.3

# Speeds while following (m/s). Capped at SLOW_SPEED in sharp turns.
MAX_FOLLOW_SPEED = 1.4
SLOW_SPEED = 0.9

# The car doesn't move below about this speed (m/s). Only used when the owner
# is farther than target distance + APPROACH_MARGIN; nearer than that the car
# stays stopped, so it doesn't creep or twitch around the target distance.
MIN_SPEED = 0.5
APPROACH_MARGIN = 0.2

# Owner positions older than this are treated as a lost track (s).
TRACK_TIMEOUT = 0.5

# If the LiDAR sees anything nearer than this along the heading (m), the car
# doesn't drive, whatever the camera range says. Below TARGET_DISTANCE, so it
# only acts when the camera range is wrong (e.g. depth read off the background
# behind the owner) and the owner is really too close.
FOLLOW_STOP_DISTANCE = 1.2

# Once stopped, the owner must be beyond target distance + APPROACH_MARGIN for
# this long before the car moves again (s), so one bad range reading can't
# start it.
START_DELAY = 0.3


class GapFollow(Node):
    """
    Steer the car toward the deepest open gap in front of it.

    Subscribes to the LiDAR scan and, for each scan, runs the follow-the-gap
    pipeline: preprocess the ranges, ignore beams outside the front 180
    degrees, widen every obstacle edge by half the car's width (disparity
    extender), apply a safety bubble around the closest obstacle, choose the
    deepest gap (widest on ties), pick the centre of its deepest stretch, and
    publish that direction as the steering angle, at a smoothed speed set by
    the clear distance along that direction. In FOLLOW the gap and the
    direction are chosen toward the owner instead (see follow_step).

    Attributes:
        Publishes AckermannDriveStamped commands to /drive_request.
        Receives LaserScan messages from scan_topic and calls scan_callback.
        Receives Float32MultiArray messages from owner_topic and calls
            owner_callback.
        Receives String messages from state_topic and calls state_callback.
        bubble_radius: Safety bubble radius (m), from the bubble_radius parameter.
        angle_increment: Angle between neighbouring scan beams (rad),
            updated on every scan; used to size the safety bubble and the
            disparity extensions.
        angle_min: Angle of the first scan beam (rad), updated on
            every scan.
        fsm_state: Latest FSM state name; 'FOLLOW' selects follow mode.
        owner_bearing, owner_range: Latest owner position (rad, m), or None
            if none has arrived yet.
        owner_time: Time the latest owner position was received (rclpy Time).
        integral, prev_error, prev_time: Distance PID state.
    """
    def __init__(self):
        super().__init__('gap_follow_node')

        self.declare_parameter('scan_topic', '/scan')
        self.declare_parameter('owner_topic', '/follow_target')
        self.declare_parameter('state_topic', '/fsm_state')
        self.declare_parameter('bubble_radius', BUBBLE_RADIUS)
        self.declare_parameter('target_distance', TARGET_DISTANCE)
        self.declare_parameter('kp', KP)
        self.declare_parameter('ki', KI)
        self.declare_parameter('kd', KD)
        self.declare_parameter('max_follow_speed', MAX_FOLLOW_SPEED)
        self.declare_parameter('bearing_offset_deg', 0.0)

        scan_topic = self.get_parameter('scan_topic').value
        owner_topic = self.get_parameter('owner_topic').value
        state_topic = self.get_parameter('state_topic').value
        self.bubble_radius = self.get_parameter('bubble_radius').value
        self.target_distance = self.get_parameter('target_distance').value
        self.kp = self.get_parameter('kp').value
        self.ki = self.get_parameter('ki').value
        self.kd = self.get_parameter('kd').value
        self.max_follow_speed = self.get_parameter('max_follow_speed').value
        self.bearing_offset = np.deg2rad(float(self.get_parameter('bearing_offset_deg').value))

        # Steering trim (deg, positive = left). 0 by default, so the node
        # behaves exactly as before unless a trim is passed in.
        self.declare_parameter('steering_trim_deg', 0.0)
        self.steering_trim = np.deg2rad(float(self.get_parameter('steering_trim_deg').value))
        drive_topic = '/drive_request'

        # Publisher used to send steering and speed commands.
        self.publisher_ = self.create_publisher(AckermannDriveStamped, drive_topic, 10)

        # Subscriber used to receive LaserScan messages.
        self.subscriber_ = self.create_subscription(LaserScan, scan_topic, self.scan_callback, qos_profile_sensor_data)

        # Subscribers used to receive the owner's position and the FSM state.
        self.owner_subscriber_ = self.create_subscription(
            Float32MultiArray, owner_topic, self.owner_callback, 10)
        self.state_subscriber_ = self.create_subscription(
            String, state_topic, self.state_callback, 10)

        self.angle_increment = 0.0
        self.angle_min = 0.0

        # Last published speed (m/s), used to smooth speed changes between scans
        self.prev_speed = 0.0

        self.fsm_state = None
        self.owner_bearing = None
        self.owner_range = None
        self.owner_time = None

        self.integral = 0.0
        self.prev_error = None
        self.prev_time = None

        # When the owner was first seen far enough to start moving, or None.
        self.far_since = None

        # Last steering command sent, trim included (rad). Stops keep it, so
        # the wheels don't snap when the car brakes.
        self.prev_steer_cmd = self.steering_trim

    def state_callback(self, msg):
        """
        Remember the FSM state, which selects the mode.

        Side effects:
            Updates self.fsm_state. Resets the distance PID when the state
            changes, so an old error can't jump the speed on re-entering FOLLOW.
        """
        if msg.data != self.fsm_state:
            self.reset_controller()
        self.fsm_state = msg.data

    def owner_callback(self, msg):
        """
        Store the latest owner position.

        Args:
            msg: Incoming Float32MultiArray with data = [bearing (rad,
                positive = left), range (m)], as forwarded by the FSM.

        Side effects:
            Updates self.owner_bearing (with bearing_offset added),
            self.owner_range and self.owner_time. The receive time is used, not
            a message stamp. Malformed messages (fewer than two values) are
            ignored.
        """
        if len(msg.data) < 2:
            return

        self.owner_bearing = float(msg.data[0]) + self.bearing_offset
        self.owner_range = float(msg.data[1])
        self.owner_time = self.get_clock().now()

    def scan_callback(self, msg):
        """
        Process one LiDAR scan and publish a drive command toward the best gap.

        Runs the full follow-the-gap pipeline for this scan: preprocess the
        ranges, zero out beams outside +/- 90 degrees, extend disparities,
        apply the safety bubble around the closest obstacle, choose the best
        gap, pick the best point in it, and convert that beam's direction into
        a steering angle (clipped to MAX_STEER). In FOLLOW, hands the scan to
        follow_step after the front mask instead. Called by ROS every time a
        scan arrives.

        Args:
            msg: Incoming LaserScan message. Uses ranges, angle_min and
                angle_increment.

        Returns:
            None

        Side effects:
            Updates self.angle_increment and self.angle_min, and publishes an
            AckermannDriveStamped to /drive_request. If no valid beam or no
            free gap is found, logs a warning and publishes a stop, so
            safety_node sees a deliberate stop rather than a silent node.
        """

        # Clean the scan data and store it in a numpy array for easier processing.
        # Each value is a distance (m); the index of the value is which beam it is.
        ranges = self.preprocess_scan(msg.ranges)

        # Keep an untouched copy for measuring clear distance when choosing speed
        # (the steps below zero out and shrink beams in ranges).
        clean_ranges = ranges.copy()

        # Save the beam geometry: angle_increment is needed to size the safety
        # bubble and the disparity extensions
        self.angle_increment = msg.angle_increment
        self.angle_min = msg.angle_min

        # angles[i] is the direction of beam i (rad, 0 = straight ahead, positive = left)
        angles = self.angle_min + np.arange(len(ranges)) * msg.angle_increment

        # Create a Boolean mask that is True only for beams between
        # -90 degrees and +90 degrees.
        front_mask = (
            (angles >= -(np.deg2rad(90))) &
            (angles <= np.deg2rad(90))
        )

        # Set all beams outside the front 180-degree field of view to zero so
        # they are treated as unusable by the gap algorithm. The LiDAR sees
        # beside and behind the car, which we never want to steer toward.
        # (~ flips the mask, selecting the beams beside and behind the car.)
        ranges[~front_mask] = 0.0

        # While following, steer toward the owner instead of the deepest gap.
        if self.fsm_state == 'FOLLOW':
            self.follow_step(ranges, clean_ranges, angles)
            return

        # Widen every obstacle edge by half the car's width, so the gap search
        # can't pick a direction that only a thin beam (not the car) fits through.
        ranges = self.extend_disparities(ranges)

        # Find the closest valid obstacle.
        closest_index, closest_distance = self.find_closest_point(ranges)

        if closest_index is None:
            #self.get_logger().warn("No valid scan points found, stopping")
            self.publish_stop()
            return

        # Apply safety bubble around the closest point
        ranges = self.apply_safety_bubble(ranges, closest_index, closest_distance)

        ranges[ranges < MIN_GAP] = 0.0

        # Find the best gap (deepest, then widest)
        max_gap_start, max_gap_end = self.find_max_gap(ranges)

        if max_gap_start is None:
            #self.get_logger().warn("No free gap found, stopping", throttle_duration_sec=1.0)
            self.publish_stop()
            return

        # Find the best point within the chosen gap
        best_index = self.find_best_point(ranges, max_gap_start, max_gap_end)

        # Convert the selected scan array index back into a physical angle.
        # The direction of the best beam is used directly as the steering angle.
        steering_angle = angles[best_index]

        # Clip the steering angle to the car's maximum steering limits.
        steering_angle = np.clip(
            steering_angle,
            -MAX_STEER,
            MAX_STEER
        )

        # DEBUG: what the node decided, to diagnose steering toward obstacles.
        # Angles in degrees, positive = left.
        #self.get_logger().info(
        #    f"steer {np.rad2deg(steering_angle):.1f}, "
        #    f"gap {np.rad2deg(angles[max_gap_start]):.1f} to {np.rad2deg(angles[max_gap_end]):.1f} "
        #    f"(depth {np.max(ranges[max_gap_start:max_gap_end + 1]):.2f}m), "
        #    f"closest {closest_distance:.2f}m at {np.rad2deg(angles[closest_index]):.1f}",
        #    throttle_duration_sec=0.25)

        drive_msg = AckermannDriveStamped()

        # Shift by the steering trim so the wheels actually point where the
        # algorithm intended. The clip window shifts with it, so the wheels
        # still get the full +/- MAX_STEER of real travel each side.
        # Speed below is still chosen from the untrimmed angle.
        trimmed_angle = np.clip(
            steering_angle + self.steering_trim,
            -MAX_STEER + self.steering_trim,
            MAX_STEER + self.steering_trim
        )

        # float() converts the numpy value to a plain Python float, as the message requires
        drive_msg.drive.steering_angle = float(trimmed_angle)
        self.prev_steer_cmd = float(trimmed_angle)

        target_speed = self.path_speed(clean_ranges, angles, steering_angle)

        # Smooth toward the target so speed changes gradually between scans.
        # Braking uses a larger alpha so the car still slows down quickly.
        alpha = SPEED_ALPHA_DOWN if target_speed < self.prev_speed else SPEED_ALPHA_UP
        speed = alpha * target_speed + (1 - alpha) * self.prev_speed
        self.prev_speed = speed

        drive_msg.drive.speed = float(speed)

        # Send the command to drive_request; safety_node decides whether it reaches the car
        self.publisher_.publish(drive_msg)

    def publish_stop(self):
        """
        Publish a zero-speed command to /drive_request.

        Used when no direction is safe, so safety_node keeps receiving
        requests and doesn't mistake this node for having crashed. The wheels
        keep their last angle instead of snapping back as the car stops.
        """
        stop_msg = AckermannDriveStamped()
        stop_msg.drive.speed = 0.0
        stop_msg.drive.steering_angle = float(self.prev_steer_cmd)
        # Restart smoothing from rest, so the car eases off after a stop
        self.prev_speed = 0.0
        self.publisher_.publish(stop_msg)

    def path_speed(self, clean_ranges, angles, steering_angle):
        """
        Speed allowed by the clear distance along the steering direction.

        The clear distance is the closest valid reading within +/- SPEED_WINDOW
        of the steering direction, mapped to a speed through SPEED_DISTANCES
        and SPEED_LIMITS.

        Args:
            clean_ranges: Preprocessed ranges (m), before any masking, where 0
                means an invalid reading.
            angles: Direction of each beam (rad, positive = left).
            steering_angle: Steering direction (rad), without trim.

        Returns:
            target_speed: Speed (m/s) for that clear distance.
        """
        path_distance = self.clear_distance(clean_ranges, angles, steering_angle)
        return float(np.interp(path_distance, SPEED_DISTANCES, SPEED_LIMITS))

    def clear_distance(self, clean_ranges, angles, direction):
        """
        Closest valid reading within +/- SPEED_WINDOW of a direction (m), or 0
        if there is none.
        """
        window = np.abs(angles - direction) <= SPEED_WINDOW
        window_ranges = clean_ranges[window]
        window_ranges = window_ranges[window_ranges > 0]  # 0 = invalid reading
        return float(np.min(window_ranges)) if window_ranges.size else 0.0

    def follow_step(self, ranges, clean_ranges, angles):
        """
        Publish one drive command that follows the owner around obstacles.

        Marks the owner's beams as the goal, extends disparities, applies the
        safety bubble around the closest obstacle that isn't the owner, then
        picks the free direction closest to the owner (choose_follow_angle).
        Steering uses the pure pursuit formula toward that direction; speed is
        the distance PID, capped by the clear distance along the path and
        slowed in sharp turns. The car only starts from a stop after the
        owner has been far enough for START_DELAY, never drives while the
        LiDAR sees something within FOLLOW_STOP_DISTANCE along the heading,
        and holds its steering while stopped.

        Args:
            ranges: Preprocessed ranges (m) with beams outside the front 180
                degrees set to 0. Modified in place.
            clean_ranges: Preprocessed ranges (m) before any masking, for the
                clear-distance speed cap.
            angles: Direction of each beam (rad, positive = left).

        Returns:
            None

        Side effects:
            Publishes an AckermannDriveStamped to /drive_request, a stop if
            the owner position is stale, behind the car, or no direction
            toward them is free. Updates the PID state and self.prev_speed.
        """
        now = self.get_clock().now()

        # Lost track: no owner yet, or the last position is too old.
        if self.owner_time is None or (now - self.owner_time).nanoseconds * 1e-9 > TRACK_TIMEOUT:
            self.get_logger().warn("Owner track lost, stopping", throttle_duration_sec=1.0)
            self.reset_controller()
            self.publish_stop()
            return

        bearing = self.owner_bearing
        owner_range = self.owner_range

        # An owner beside or behind the car can't be reached with a forward arc.
        if abs(bearing) >= np.pi / 2:
            self.get_logger().warn("Owner is not in front of the car, stopping", throttle_duration_sec=1.0)
            self.reset_controller()
            self.publish_stop()
            return

        owner_beams = self.find_owner_beams(ranges, angles, bearing, owner_range)

        # Closest obstacle that isn't the owner, found before the owner is
        # marked and before disparities are extended (extensions only copy
        # existing distances, so the closest distance doesn't change).
        obstacles = ranges.copy()
        obstacles[owner_beams] = 0.0
        closest_index, closest_distance = self.find_closest_point(obstacles)

        # The owner is where the path ends, not something to steer around.
        goal_range = min(owner_range, MAX_RANGE)
        ranges[owner_beams] = goal_range

        ranges = self.extend_disparities(ranges)

        if closest_index is not None:
            ranges = self.apply_safety_bubble(ranges, closest_index, closest_distance)

        # A direction is free if it is clear up to the owner or FOLLOW_CLEARANCE.
        clearance = min(goal_range, FOLLOW_CLEARANCE)
        target_angle = self.choose_follow_angle(ranges, angles, bearing, clearance)

        if target_angle is None:
            self.get_logger().warn("No free direction toward the owner, stopping", throttle_duration_sec=1.0)
            self.reset_controller()
            self.publish_stop()
            return

        # Pure pursuit toward a point lookahead along the chosen direction:
        # curvature = 2 * sin(alpha) / ld, steering = atan(WHEELBASE * curvature).
        ld = max(min(owner_range, LOOKAHEAD_DISTANCE), MIN_LOOKAHEAD)
        curvature = 2.0 * np.sin(target_angle) / ld
        steering_angle = np.clip(np.arctan(WHEELBASE * curvature), -MAX_STEER, MAX_STEER)

        speed = self.follow_speed(owner_range, now)

        # Something (normally the owner) close along the heading: don't drive,
        # even if the camera range says the owner is far. From a stop, the
        # owner's direction must be clear too: with a bad camera range the
        # owner's own beams look like an obstacle and the heading points
        # around them. Not checked while moving, since during a detour the
        # obstacle is often in line with the owner.
        close_ahead = self.clear_distance(clean_ranges, angles, target_angle) < FOLLOW_STOP_DISTANCE
        if self.prev_speed == 0.0:
            close_ahead |= self.clear_distance(clean_ranges, angles, bearing) < FOLLOW_STOP_DISTANCE
        if speed > 0.0 and close_ahead:
            self.get_logger().warn("LiDAR sees something close ahead, not driving", throttle_duration_sec=1.0)
            self.reset_controller()
            speed = 0.0

        # Starting from a stop needs the owner far enough, with nothing close
        # ahead, for START_DELAY.
        if speed == 0.0:
            self.far_since = None
        elif self.prev_speed == 0.0:
            if self.far_since is None:
                self.far_since = now
            if (now - self.far_since).nanoseconds * 1e-9 < START_DELAY:
                speed = 0.0

        if speed > 0.0:
            speed = min(speed, self.path_speed(clean_ranges, angles, steering_angle))
            if abs(steering_angle) > np.deg2rad(14):
                speed = min(speed, SLOW_SPEED)
        self.prev_speed = speed

        drive_msg = AckermannDriveStamped()
        if speed > 0.0:
            trimmed_angle = np.clip(
                steering_angle + self.steering_trim,
                -MAX_STEER + self.steering_trim,
                MAX_STEER + self.steering_trim
            )
            self.prev_steer_cmd = float(trimmed_angle)
        else:
            # Stopped: hold the wheels where they are, so they don't twitch
            # with the owner's bearing while the car waits.
            trimmed_angle = self.prev_steer_cmd
        drive_msg.drive.steering_angle = float(trimmed_angle)
        drive_msg.drive.speed = float(speed)
        self.publisher_.publish(drive_msg)
        self.get_logger().info(
            f"owner {owner_range:.2f} m at {np.rad2deg(bearing):+.0f} deg, "
            f"heading {np.rad2deg(target_angle):+.0f} deg -> "
            f"speed {speed:.2f} m/s, steering {np.rad2deg(trimmed_angle):+.1f} deg",
            throttle_duration_sec=1.0)

    def find_owner_beams(self, ranges, angles, bearing, owner_range):
        """
        Find the beams that hit the owner.

        A beam belongs to the owner if it points within OWNER_HALF_WIDTH of
        the owner's bearing (at the owner's range) and reads no nearer than
        the owner minus OWNER_RANGE_TOLERANCE. Nearer readings in that span
        are an obstacle between the car and the owner and are left alone.
        Farther readings (between the legs, past the owner) and invalid ones
        count as the owner.

        Args:
            ranges: Preprocessed ranges (m), 0 = blocked or ignored.
            angles: Direction of each beam (rad, positive = left).
            bearing: Owner's bearing (rad, positive = left).
            owner_range: Owner's range (m).

        Returns:
            owner_beams: Boolean mask, True for the owner's beams.
        """
        half_angle = np.arctan(OWNER_HALF_WIDTH / max(owner_range, MIN_LOOKAHEAD))
        in_span = (np.abs(angles - bearing) <= half_angle) & (np.abs(angles) <= np.pi / 2)
        not_nearer = (ranges == 0.0) | (ranges >= owner_range - OWNER_RANGE_TOLERANCE)
        return in_span & not_nearer

    def choose_follow_angle(self, ranges, angles, bearing, clearance):
        """
        Choose the free direction closest to the owner.

        Beams clear for at least `clearance` form gaps. In each gap the
        candidate direction is the owner's bearing, moved inside the gap (at
        least GAP_EDGE_MARGIN from its edges) if the owner is outside it. The
        candidate closest to the bearing wins, so with a clear line the car
        heads straight at the owner, and otherwise around the obstacle on the
        side nearer the owner.

        Args:
            ranges: Ranges after disparity extension and the safety bubble
                (m), 0 = blocked.
            angles: Direction of each beam (rad, positive = left), increasing
                with beam index.
            bearing: Owner's bearing (rad, positive = left).
            clearance: Distance a beam must be clear for to count as free (m).

        Returns:
            target_angle: Direction to steer toward (rad), or None if no beam
                is free.
        """
        gap_starts, gap_ends = self.find_gaps(np.where(ranges >= clearance, ranges, 0.0))
        if len(gap_starts) == 0:
            return None

        best_angle = None
        best_error = np.inf
        for gap_start, gap_end in zip(gap_starts, gap_ends):
            low, high = angles[gap_start], angles[gap_end]
            margin = min(GAP_EDGE_MARGIN, (high - low) / 2)
            candidate = float(np.clip(bearing, low + margin, high - margin))
            error = abs(candidate - bearing)
            if error < best_error:
                best_angle, best_error = candidate, error

        return best_angle

    def follow_speed(self, owner_range, now):
        """
        Compute the forward speed from a PID on the distance error.

        error = owner_range - target_distance. Within APPROACH_MARGIN of the
        target distance (or closer) the speed is 0; farther than that it is
        between MIN_SPEED and max_follow_speed. The car never reverses.

        Args:
            owner_range: Distance to the owner (m).
            now: Current time (rclpy Time), used to get the time step.

        Returns:
            speed: Forward speed (m/s).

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

        return float(np.clip(speed, MIN_SPEED, self.max_follow_speed))

    def reset_controller(self):
        """
        Clear the distance PID state, so an old error can't cause a jump in
        speed when following resumes.
        """
        self.integral = 0.0
        self.prev_error = None
        self.prev_time = None

    def preprocess_scan(self, range_data):
        """
        Clean up raw scan ranges so every beam has a usable number.
 
        NaN readings and readings closer than MIN_RANGE become 0 (treated as
        blocked); inf readings become MAX_RANGE (open space); everything is
        then capped at MAX_RANGE. After this step, 0 means "don't go this
        way" and any other value is open space up to that distance.
 
        Args:
            range_data: Raw ranges from the LaserScan (m), one per beam, in
                beam order.
 
        Returns:
            ranges: Processed ranges (m), same length and order as the input.
                A new array; the input is not modified.
        """

        # Convert the LaserScan range sequence into a NumPy array
        ranges = np.array(range_data, dtype=float)

        ranges[np.isnan(ranges)] = 0  # NaN (unusable reading) -> 0, treated as blocked
        ranges[np.isinf(ranges)] = MAX_RANGE  # Inf (nothing hit) -> open space at MAX_RANGE

        ranges[ranges < MIN_RANGE] = 0  # Remove readings too close to be real obstacles

        # Limit the range values to MAX_RANGE: every value above it becomes MAX_RANGE
        ranges = np.clip(ranges, 0, MAX_RANGE)

        return ranges

    def extend_disparities(self, range_data):
        """
        Widen every obstacle edge by half the car's width (slides 23-28).

        A disparity is a jump larger than DISPARITY_THRESHOLD between two
        neighbouring beams: the edge of an obstacle with open space beside it.
        The open-looking beams next to that edge are overwritten with the
        nearer distance, for as many beams as CAR_HALF_WIDTH covers at that
        distance (arctan(CAR_HALF_WIDTH / near) / angle_increment). A gap
        between two obstacles is therefore squeezed by about one car width,
        and a gap narrower than the car disappears.

        Args:
            range_data: Processed ranges (m), where 0 means blocked.

        Returns:
            ranges: A new array with every disparity extended. The input is
                not modified.

        Side effects:
            None. Uses self.angle_increment, which must already be set for
            this scan.
        """

        # Detect disparities on the unmodified values, but write into a copy,
        # so one extension can't create or hide another disparity
        raw = range_data
        ranges = range_data.copy()

        # Indices i where beams i and i+1 differ by more than the threshold.
        # np.diff gives raw[i+1] - raw[i]; abs() catches jumps in both directions.
        disparities = np.where(np.abs(np.diff(raw)) > DISPARITY_THRESHOLD)[0]

        for i in disparities:
            # The obstacle edge is at the nearer of the two distances
            near = min(raw[i], raw[i + 1])

            # A jump to or from a blocked/ignored beam (0) is not a real obstacle
            # edge (e.g. the boundary of the front 180-degree mask), so skip it
            if near <= 0.0:
                continue

            # Number of beams that half the car's width covers at that distance.
            # Closer edges cover a wider angle, so they are extended over more beams.
            # ceil rounds up so the extension is never smaller than the car needs.
            n = int(np.ceil(np.arctan(CAR_HALF_WIDTH / near) / self.angle_increment))

            if raw[i] < raw[i + 1]:
                # Near -> far (low -> high): obstacle on the lower-index side,
                # open space above it, so extend toward higher indices
                end = min(len(ranges), i + 1 + n)
                ranges[i + 1:end] = np.minimum(ranges[i + 1:end], near)
            else:
                # Far -> near (high -> low): obstacle on the higher-index side,
                # open space below it, so extend toward lower indices
                start = max(0, i - n + 1)
                ranges[start:i + 1] = np.minimum(ranges[start:i + 1], near)

            # np.minimum means readings only ever get shorter: an extension can
            # make space look more blocked, never more open

        return ranges

    def find_closest_point(self, range_data):
        """
        Find the beam with the smallest non-zero distance (the nearest obstacle).
 
        Beams equal to 0 (blocked or ignored) are skipped, so they can never
        be picked as the closest obstacle.
 
        Args:
            range_data: Processed ranges (m), where 0 means blocked or
                ignored.
 
        Returns:
            closest_index: Index of the nearest beam, or None if every beam
                is 0.
            closest_distance: Distance to the nearest beam (m), or None if
                every beam is 0.
        """

        ranges = range_data

        # Indices (beam numbers) of every beam with a usable distance (> 0).
        # Beams set to 0 earlier (NaN, too close, outside the front field of
        # view) are left out so they can't be picked as the "closest obstacle".
        # np.where returns a tuple with one array per dimension; [0] takes the array.
        valid_beams = np.where(ranges > 0)[0]

        # If every beam is invalid or zero, there is no closest point.
        if len(valid_beams) == 0:
            return None, None

        # ranges[valid_beams] = distances of the valid beams only.
        # np.argmin gives the position of the smallest one within that shorter list,
        # and valid_beams[...] converts that position back to the real beam index.
        closest_index = valid_beams[np.argmin(ranges[valid_beams])]
        closest_distance = ranges[closest_index]

        return closest_index, closest_distance

    def find_max_gap(self, range_data):
        """
        Find the best run of consecutive non-zero beams (a gap).
 
        Finds every gap, then chooses the deepest one (largest maximum
        reading), using width to break ties. Used both to pick which gap to
        drive into and, from find_best_point, to find the longest stretch of
        the deepest beams within that gap.
 
        Args:
            range_data: Range values (m), where 0 means blocked and any
                non-zero value is free space.
 
        Returns:
            max_gap_start: Index of the first beam in the chosen gap, or None
                if there are no gaps.
            max_gap_end: Index of the last beam in the chosen gap (inclusive),
                or None if there are no gaps.
        """
        ranges = range_data

        gap_starts, gap_ends = self.find_gaps(ranges)

        # No valid gaps found
        if len(gap_starts) == 0:
            return None, None

        # Deepest reading in each gap, so a long corridor beats a wide but
        # shallow pocket. zip pairs each gap's start with its end; the slice
        # includes +1 because Python slices stop before the end index.
        gap_depths = np.array([
            np.max(ranges[gap_start:gap_end + 1])
            for gap_start, gap_end in zip(gap_starts, gap_ends)
        ])

        # Width of each gap in beams (+1 to count both end beams)
        gap_sizes = gap_ends - gap_starts + 1

        # Choose the deepest gap; among equally deep gaps, take the widest.
        # np.lexsort returns the gap numbers ordered worst to best, sorting by the
        # last key (depth) first and the earlier key (size) to break ties;
        # [-1] takes the best one.
        best_gap = np.lexsort((gap_sizes, gap_depths))[-1]

        max_gap_start = gap_starts[best_gap]
        max_gap_end = gap_ends[best_gap]

        return max_gap_start, max_gap_end

    def find_gaps(self, range_data):
        """
        Find every run of consecutive non-zero beams.

        Args:
            range_data: Range values (m), where 0 means blocked.

        Returns:
            gap_starts: Index of the first beam of each gap.
            gap_ends: Index of the last beam of each gap (inclusive).
        """
        ranges = range_data

        # True where the scan reading is usable/free space
        valid = ranges > 0.0

        # Add False at both ends so gaps at the beginning or end
        # of the array are also detected correctly
        padded = np.concatenate(([False], valid, [False]))

        # Find where the boolean value changes.
        # astype(int) turns True/False into 1/0, and np.diff computes each value
        # minus the one before it: +1 = blocked -> open (a gap starts here),
        # -1 = open -> blocked (a gap ended just before here), 0 = no change.
        # Thanks to the padding, changes[i] lines up with beam i.
        changes = np.diff(padded.astype(int))

        # False -> True means a gap starts
        gap_starts = np.where(changes == 1)[0]

        # True -> False means a gap ends
        # Subtract 1 because this index is the first blocked beam after the gap,
        # so the gap's last valid beam is one before it
        gap_ends = np.where(changes == -1)[0] - 1

        return gap_starts, gap_ends

    def apply_safety_bubble(self, range_data, closest_index, closest_distance):
        """
        Zero out every beam within bubble_radius of the closest obstacle.
 
        Converts the bubble's physical radius into an angle as seen from the
        car (arcsin(radius / distance)), then into a number of beams, and sets
        that many beams on each side of the closest beam to 0 so no gap can
        pass through them. Closer obstacles block a wider range of beams.
 
        Args:
            range_data: Processed ranges (m), where 0 means blocked.
            closest_index: Index of the closest beam, from find_closest_point.
            closest_distance: Distance to that beam (m), from find_closest_point.

        Returns:
            ranges: The ranges with the bubble set to 0.
 
        Side effects:
            Modifies range_data in place (the returned array is the same
            object). Uses self.angle_increment, which must already be set for
            this scan.
        """

        ranges = range_data

        # Convert the physical safety radius into an angular radius.
        # Seen from the car, a circle of radius bubble_radius at distance d covers
        # an angle of arcsin(radius / d) on each side of the beam pointing at it.
        # The ratio is capped at 1.0 because arcsin only accepts values up to 1;
        # if the obstacle is closer than the radius, this gives 90 degrees.
        ratio = min(self.bubble_radius / closest_distance, 1.0)
        bubble_angle = min(np.arcsin(ratio), MAX_BUBBLE_ANGLE)  # rad, half-width of the bubble

        # Convert the angular radius into a number of scan beams to zero out on
        # either side of the closest point. int() rounds down to a whole beam.
        # This only includes the beams outward on one side from the closest beam,
        # not the beams including it. So total # of beams for instance
        # would be given by 2*bubble_size + 1
        bubble_size = int(bubble_angle / self.angle_increment)

        # Determine the first and last beams in the bubble, ensuring they stay
        # within the bounds of the scan array.
        bubble_start = max(0, closest_index - bubble_size)
        bubble_end = min(len(ranges) - 1, closest_index + bubble_size)

        # Set every scan beam inside the bubble to zero
        # This tells the gap algorithm that this region cannot be selected as a valid driving path
        ranges[bubble_start:bubble_end + 1] = 0.0
        return ranges

    def find_best_point(self, range_data, gap_start, gap_end):
        """
        Choose the beam to steer toward within the chosen gap.
 
        Keeps only the beams at the gap's maximum depth, finds the longest
        stretch of them, and returns the beam in the middle of that stretch.
        Aiming at the centre of the deepest stretch, rather than the single
        furthest beam, keeps the target stable from scan to scan instead of
        jumping between far beams.
 
        Args:
            range_data: Ranges after the safety bubble (m).
            gap_start: Index of the first beam in the chosen gap.
            gap_end: Index of the last beam in the chosen gap (inclusive).
 
        Returns:
            best_index: Index, in the full scan, of the beam to steer toward.
        """

        ranges = range_data

        # Just the beams in the chosen gap
        gap = ranges[gap_start:gap_end + 1]

        # Keep only the deepest beams in the gap and set the rest to 0.
        # A beam counts as deepest if it is within 1 mm (1e-3 m) of the gap's
        # maximum: big enough to absorb floating-point rounding, small enough
        # not to merge beams at genuinely different distances.
        deepest = np.where(gap >= np.max(gap) - 1e-3, gap, 0.0)

        # The deepest beams may form several separate stretches; reuse
        # find_max_gap to pick the longest one. These positions are counted
        # from the start of the gap, not from the start of the full scan.
        deepest_start, deepest_end = self.find_max_gap(deepest)

        # Choose the middle of the deepest stretch (// keeps it a whole number),
        # then add gap_start to convert it back to an index in the full scan.
        best_index = gap_start + (deepest_start + deepest_end) // 2

        return best_index


def main(args=None):
    """
    Start the gap-follow node and keep it running until shutdown.

    Args:
        args (list of str, optional): Command-line arguments passed to ROS.
    """
    rclpy.init(args=args)
    print("GapFollow Initialized")
    gap_follow_node = GapFollow()
    rclpy.spin(gap_follow_node)

    gap_follow_node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
