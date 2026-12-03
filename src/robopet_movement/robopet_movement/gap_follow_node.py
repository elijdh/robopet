"""
Follow-the-gap node, LiDAR.

Two modes, chosen by the FSM state:
    SEARCH (any state but FOLLOW): steer into the deepest open gap at
        SEARCH_SPEED.
    FOLLOW: steer toward the free direction closest to the owner, at a speed
        proportional to how far they are past TARGET_DISTANCE. Stops if the
        owner position goes stale.

Commands go to /drive_request so safety_node can check them first.

Topics:
    Subscribes: /scan (sensor_msgs/LaserScan)
                /follow_target (std_msgs/Float32MultiArray), data = [bearing
                    (rad, positive = left), range (m)], forwarded by the FSM
                    in FOLLOW
                /fsm_state (std_msgs/String)
    Publishes:  /drive_request (ackermann_msgs/AckermannDriveStamped)

Parameters:
    steering_trim_deg: offset added to every published steering angle (deg,
        positive = left), default 0. Compensates for a car whose wheels don't
        point straight at a 0 command.
"""

import rclpy
from rclpy.node import Node

import numpy as np
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Float32MultiArray, String
from rclpy.qos import qos_profile_sensor_data
from ackermann_msgs.msg import AckermannDriveStamped

# Readings are capped here (m), so the car aims at the middle of open space
# instead of chasing the single furthest beam. inf (nothing hit) becomes this.
MAX_RANGE = 2.25

# Readings closer than this are noise or the car's own body (m).
MIN_RANGE = 0.05

# Safety bubble radius around the closest obstacle (m).
BUBBLE_RADIUS = 0.30

# Cap on the bubble's half-width (rad), so a very close wall can't blank half the scan.
MAX_BUBBLE_ANGLE = np.deg2rad(50)

# Disparity extender: a jump larger than this between neighbouring beams is an
# obstacle edge (m), and edges are widened by half the car's width plus a margin (m).
DISPARITY_THRESHOLD = 0.1
CAR_HALF_WIDTH = 0.32

MAX_STEER = np.deg2rad(15)

# Speed in SEARCH (m/s), the same as safety_node's SEARCH cap.
SEARCH_SPEED = 0.7

# Half-width of the beam window used to measure clear distance (rad).
SPEED_WINDOW = np.deg2rad(5)

# Beams shorter than this don't count as open (m).
MIN_GAP = 0.3

# --- FOLLOW mode ---

# Pure pursuit steering: axle distance (m), lookahead (m), and the smallest
# lookahead, so an owner right in front can't divide by ~zero (m).
WHEELBASE = 0.33
LOOKAHEAD_DISTANCE = 1.0
MIN_LOOKAHEAD = 0.2

# Beams within this half-width of the owner (m), and no more than
# OWNER_RANGE_TOLERANCE nearer than them (m), are the owner, not an obstacle.
OWNER_HALF_WIDTH = 0.3
OWNER_RANGE_TOLERANCE = 0.4

# A direction is free if clear for this far, or up to the owner if nearer (m).
FOLLOW_CLEARANCE = 1.5

# Keep the heading this far inside the chosen gap's edges (rad).
GAP_EDGE_MARGIN = np.deg2rad(3)

# Distance to hold from the owner (m).
TARGET_DISTANCE = 1.75

# speed (m/s) = KP * (range - TARGET_DISTANCE), clipped to MIN_SPEED..MAX_FOLLOW_SPEED.
KP = 0.8
MAX_FOLLOW_SPEED = 0.7
MIN_SPEED = 0.5

# Within this of TARGET_DISTANCE the car stays stopped, so it doesn't creep (m).
APPROACH_MARGIN = 0.2

# Owner positions older than this are a lost track (s).
TRACK_TIMEOUT = 0.5

# Don't drive if the LiDAR sees anything this close along the heading (m),
# in case the camera range is wrong.
FOLLOW_STOP_DISTANCE = 1.2

# The owner must be far enough for this long before the car starts (s), so
# one bad range reading can't start it.
START_DELAY = 0.3


class GapFollow(Node):
    """
    Steer the car toward the deepest open gap, or toward the owner in FOLLOW.

    Attributes:
        angle_increment: Angle between neighbouring scan beams (rad), updated
            on every scan; used to size the safety bubble and the disparity
            extensions.
        fsm_state: Latest FSM state name; 'FOLLOW' selects follow mode.
        owner_bearing, owner_range: Latest owner position (rad, m), or None
            if none has arrived yet.
        owner_time: Time the latest owner position was received (rclpy Time).
    """
    def __init__(self):
        super().__init__('gap_follow_node')

        self.declare_parameter('steering_trim_deg', 0.0)
        self.steering_trim = np.deg2rad(float(self.get_parameter('steering_trim_deg').value))

        self.publisher_ = self.create_publisher(AckermannDriveStamped, '/drive_request', 10)
        self.subscriber_ = self.create_subscription(LaserScan, '/scan', self.scan_callback, qos_profile_sensor_data)
        self.owner_subscriber_ = self.create_subscription(
            Float32MultiArray, '/follow_target', self.owner_callback, 10)
        self.state_subscriber_ = self.create_subscription(
            String, '/fsm_state', self.state_callback, 10)

        self.angle_increment = 0.0

        # Last published speed (m/s), FOLLOW only starts from a stop after START_DELAY
        self.prev_speed = 0.0

        self.fsm_state = None
        self.owner_bearing = None
        self.owner_range = None
        self.owner_time = None

        # When the owner was first seen far enough to start moving, or None.
        self.far_since = None

        # Last steering command sent, trim included (rad). Stops keep it, so
        # the wheels don't snap when the car brakes.
        self.prev_steer_cmd = self.steering_trim

    def state_callback(self, msg):
        """Remember the FSM state, which selects the mode."""
        self.fsm_state = msg.data

    def owner_callback(self, msg):
        """
        Store the latest owner position.

        Args:
            msg: Incoming Float32MultiArray with data = [bearing (rad,
                positive = left), range (m)], as forwarded by the FSM.

        Side effects:
            Updates self.owner_bearing, self.owner_range and self.owner_time
            (receive time). Ignores messages with fewer than two values.
        """
        if len(msg.data) < 2:
            return

        self.owner_bearing = float(msg.data[0])
        self.owner_range = float(msg.data[1])
        self.owner_time = self.get_clock().now()

    def scan_callback(self, msg):
        """
        Publish one drive command for this scan: toward the deepest gap, or
        via follow_step in FOLLOW. Publishes a stop if no gap is free.
        """
        ranges = self.preprocess_scan(msg.ranges)

        # Untouched copy for FOLLOW's clear-distance check
        clean_ranges = ranges.copy()

        self.angle_increment = msg.angle_increment

        # angles[i] is the direction of beam i (rad, 0 = straight ahead, positive = left)
        angles = msg.angle_min + np.arange(len(ranges)) * msg.angle_increment

        # Ignore beams beside and behind the car
        front_mask = (angles >= -np.deg2rad(90)) & (angles <= np.deg2rad(90))
        ranges[~front_mask] = 0.0

        if self.fsm_state == 'FOLLOW':
            self.follow_step(ranges, clean_ranges, angles)
            return

        ranges = self.extend_disparities(ranges)

        closest_index, closest_distance = self.find_closest_point(ranges)
        if closest_index is None:
            self.publish_stop()
            return

        ranges = self.apply_safety_bubble(ranges, closest_index, closest_distance)
        ranges[ranges < MIN_GAP] = 0.0

        max_gap_start, max_gap_end = self.find_max_gap(ranges)
        if max_gap_start is None:
            self.publish_stop()
            return

        best_index = self.find_best_point(ranges, max_gap_start, max_gap_end)
        steering_angle = np.clip(angles[best_index], -MAX_STEER, MAX_STEER)

        drive_msg = AckermannDriveStamped()
        trimmed_angle = self.apply_trim(steering_angle)
        drive_msg.drive.steering_angle = trimmed_angle
        drive_msg.drive.speed = SEARCH_SPEED
        self.prev_steer_cmd = trimmed_angle
        self.prev_speed = SEARCH_SPEED
        self.publisher_.publish(drive_msg)

    def apply_trim(self, steering_angle):
        """
        Add the steering trim, shifting the clip window with it so the wheels
        keep the full +/- MAX_STEER each side.
        """
        return float(np.clip(
            steering_angle + self.steering_trim,
            -MAX_STEER + self.steering_trim,
            MAX_STEER + self.steering_trim
        ))

    def publish_stop(self):
        """
        Publish a zero-speed command, keeping the last steering angle so the
        wheels don't snap back.
        """
        stop_msg = AckermannDriveStamped()
        stop_msg.drive.speed = 0.0
        stop_msg.drive.steering_angle = float(self.prev_steer_cmd)
        self.prev_speed = 0.0
        self.publisher_.publish(stop_msg)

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

        Marks the owner's beams as the goal, blocks obstacles, steers toward
        the free direction closest to the owner with pure pursuit, and holds
        the steering while stopped.

        Args:
            ranges: Preprocessed ranges (m) with beams outside the front 180
                degrees set to 0. Modified in place.
            clean_ranges: Preprocessed ranges (m) before any masking.
            angles: Direction of each beam (rad, positive = left).

        Side effects:
            Publishes to /drive_request (a stop if the owner is lost, behind
            the car, or unreachable). Updates self.prev_speed.
        """
        now = self.get_clock().now()

        if self.owner_time is None or (now - self.owner_time).nanoseconds * 1e-9 > TRACK_TIMEOUT:
            self.get_logger().warn("Owner track lost, stopping", throttle_duration_sec=1.0)
            self.publish_stop()
            return

        bearing = self.owner_bearing
        owner_range = self.owner_range

        if abs(bearing) >= np.pi / 2:
            self.get_logger().warn("Owner is not in front of the car, stopping", throttle_duration_sec=1.0)
            self.publish_stop()
            return

        owner_beams = self.find_owner_beams(ranges, angles, bearing, owner_range)

        # Closest obstacle that isn't the owner
        obstacles = ranges.copy()
        obstacles[owner_beams] = 0.0
        closest_index, closest_distance = self.find_closest_point(obstacles)

        # The owner is the goal, not an obstacle
        goal_range = min(owner_range, MAX_RANGE)
        ranges[owner_beams] = goal_range

        ranges = self.extend_disparities(ranges)

        if closest_index is not None:
            ranges = self.apply_safety_bubble(ranges, closest_index, closest_distance)

        clearance = min(goal_range, FOLLOW_CLEARANCE)
        target_angle = self.choose_follow_angle(ranges, angles, bearing, clearance)

        if target_angle is None:
            self.get_logger().warn("No free direction toward the owner, stopping", throttle_duration_sec=1.0)
            self.publish_stop()
            return

        # Pure pursuit toward a point ld along the chosen direction
        ld = max(min(owner_range, LOOKAHEAD_DISTANCE), MIN_LOOKAHEAD)
        curvature = 2.0 * np.sin(target_angle) / ld
        steering_angle = np.clip(np.arctan(WHEELBASE * curvature), -MAX_STEER, MAX_STEER)

        speed = self.follow_speed(owner_range)

        # Don't drive into something close, even if the camera range says the
        # owner is far. From a stop, also check toward the owner, since a bad
        # range makes the heading point around them.
        close_ahead = self.clear_distance(clean_ranges, angles, target_angle) < FOLLOW_STOP_DISTANCE
        if self.prev_speed == 0.0:
            close_ahead |= self.clear_distance(clean_ranges, angles, bearing) < FOLLOW_STOP_DISTANCE
        if speed > 0.0 and close_ahead:
            self.get_logger().warn("LiDAR sees something close ahead, not driving", throttle_duration_sec=1.0)
            speed = 0.0

        # Only start from a stop after START_DELAY of being clear to go
        if speed == 0.0:
            self.far_since = None
        elif self.prev_speed == 0.0:
            if self.far_since is None:
                self.far_since = now
            if (now - self.far_since).nanoseconds * 1e-9 < START_DELAY:
                speed = 0.0

        self.prev_speed = speed

        drive_msg = AckermannDriveStamped()
        if speed > 0.0:
            trimmed_angle = self.apply_trim(steering_angle)
            self.prev_steer_cmd = trimmed_angle
        else:
            # Hold the wheels while stopped so they don't twitch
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

        Beams within OWNER_HALF_WIDTH of the owner and no more than
        OWNER_RANGE_TOLERANCE nearer than them. Nearer readings are an
        obstacle in front of the owner.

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

        In each gap clear for `clearance`, the owner's bearing is clipped to
        stay GAP_EDGE_MARGIN inside it; the result closest to the bearing wins.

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

    def follow_speed(self, owner_range):
        """
        Forward speed (m/s) for the owner's range: 0 within APPROACH_MARGIN of
        TARGET_DISTANCE (or closer), otherwise KP * error clipped to
        MIN_SPEED..MAX_FOLLOW_SPEED. The car never reverses.
        """
        error = owner_range - TARGET_DISTANCE
        if error <= APPROACH_MARGIN:
            return 0.0
        return float(np.clip(KP * error, MIN_SPEED, MAX_FOLLOW_SPEED))

    def preprocess_scan(self, range_data):
        """
        Clean up raw ranges: NaN and below MIN_RANGE become 0 (blocked), inf
        and above MAX_RANGE become MAX_RANGE.

        Args:
            range_data: Raw ranges from the LaserScan (m), one per beam.

        Returns:
            ranges: Processed ranges (m), a new array.
        """
        ranges = np.array(range_data, dtype=float)
        ranges[np.isnan(ranges)] = 0
        ranges[np.isinf(ranges)] = MAX_RANGE
        ranges[ranges < MIN_RANGE] = 0
        return np.clip(ranges, 0, MAX_RANGE)

    def extend_disparities(self, raw):
        """
        Widen every obstacle edge by half the car's width.

        At each jump larger than DISPARITY_THRESHOLD, the beams on the open
        side are lowered to the nearer distance for CAR_HALF_WIDTH, so gaps
        narrower than the car disappear.

        Args:
            raw: Processed ranges (m), where 0 means blocked. Not modified.

        Returns:
            ranges: A new array with every disparity extended.
        """
        # Write into a copy so one extension can't affect another
        ranges = raw.copy()

        disparities = np.where(np.abs(np.diff(raw)) > DISPARITY_THRESHOLD)[0]

        for i in disparities:
            near = min(raw[i], raw[i + 1])

            # Jumps to a blocked beam aren't real edges
            if near <= 0.0:
                continue

            n = int(np.ceil(np.arctan(CAR_HALF_WIDTH / near) / self.angle_increment))

            if raw[i] < raw[i + 1]:
                end = min(len(ranges), i + 1 + n)
                ranges[i + 1:end] = np.minimum(ranges[i + 1:end], near)
            else:
                start = max(0, i - n + 1)
                ranges[start:i + 1] = np.minimum(ranges[start:i + 1], near)

        return ranges

    def find_closest_point(self, ranges):
        """
        Find the beam with the smallest non-zero distance (the nearest obstacle).

        Args:
            ranges: Processed ranges (m), where 0 means blocked or ignored.

        Returns:
            closest_index, closest_distance: The nearest beam and its distance
                (m), or (None, None) if every beam is 0.
        """
        valid_beams = np.where(ranges > 0)[0]
        if len(valid_beams) == 0:
            return None, None

        closest_index = valid_beams[np.argmin(ranges[valid_beams])]
        return closest_index, ranges[closest_index]

    def find_max_gap(self, ranges):
        """
        Find the best run of consecutive non-zero beams (a gap).

        Deepest gap wins, so a long corridor beats a wide shallow pocket;
        width breaks ties.

        Args:
            ranges: Range values (m), where 0 means blocked.

        Returns:
            max_gap_start, max_gap_end: First and last (inclusive) beam of the
                chosen gap, or (None, None) if there are no gaps.
        """
        gap_starts, gap_ends = self.find_gaps(ranges)
        if len(gap_starts) == 0:
            return None, None

        gap_depths = np.array([
            np.max(ranges[gap_start:gap_end + 1])
            for gap_start, gap_end in zip(gap_starts, gap_ends)
        ])
        gap_sizes = gap_ends - gap_starts + 1

        best_gap = np.lexsort((gap_sizes, gap_depths))[-1]
        return gap_starts[best_gap], gap_ends[best_gap]

    def find_gaps(self, ranges):
        """
        Find every run of consecutive non-zero beams.

        Args:
            ranges: Range values (m), where 0 means blocked.

        Returns:
            gap_starts: Index of the first beam of each gap.
            gap_ends: Index of the last beam of each gap (inclusive).
        """
        # Padding catches gaps touching either end
        padded = np.concatenate(([False], ranges > 0.0, [False]))
        changes = np.diff(padded.astype(int))

        gap_starts = np.where(changes == 1)[0]
        gap_ends = np.where(changes == -1)[0] - 1
        return gap_starts, gap_ends

    def apply_safety_bubble(self, ranges, closest_index, closest_distance):
        """
        Zero out every beam within BUBBLE_RADIUS of the closest obstacle.

        The bubble covers arcsin(BUBBLE_RADIUS / d) each side, capped at
        MAX_BUBBLE_ANGLE, so closer obstacles block more beams.

        Args:
            ranges: Processed ranges (m), where 0 means blocked. Modified in
                place and returned.
            closest_index: Index of the closest beam, from find_closest_point.
            closest_distance: Distance to that beam (m), from find_closest_point.

        Returns:
            ranges: The ranges with the bubble set to 0.
        """
        ratio = min(BUBBLE_RADIUS / closest_distance, 1.0)
        bubble_angle = min(np.arcsin(ratio), MAX_BUBBLE_ANGLE)

        bubble_size = int(bubble_angle / self.angle_increment)

        bubble_start = max(0, closest_index - bubble_size)
        bubble_end = min(len(ranges) - 1, closest_index + bubble_size)
        ranges[bubble_start:bubble_end + 1] = 0.0
        return ranges

    def find_best_point(self, ranges, gap_start, gap_end):
        """
        Choose the beam to steer toward within the chosen gap.

        The middle of the longest stretch of the gap's deepest beams, which
        is steadier than the single furthest beam.

        Args:
            ranges: Ranges after the safety bubble (m).
            gap_start: Index of the first beam in the chosen gap.
            gap_end: Index of the last beam in the chosen gap (inclusive).

        Returns:
            best_index: Index, in the full scan, of the beam to steer toward.
        """
        gap = ranges[gap_start:gap_end + 1]

        # 1 mm tolerance for rounding
        deepest = np.where(gap >= np.max(gap) - 1e-3, gap, 0.0)

        deepest_start, deepest_end = self.find_max_gap(deepest)
        return gap_start + (deepest_start + deepest_end) // 2


def main(args=None):
    """
    Start the gap-follow node and keep it running until shutdown.

    Args:
        args (list of str, optional): Command-line arguments passed to ROS.
    """
    rclpy.init(args=args)
    gap_follow_node = GapFollow()
    rclpy.spin(gap_follow_node)

    gap_follow_node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
