"""
Behaviour state machine node for the RoboPet project (F1Tenth).

Takes the hand gesture commands and the owner's position and decides what the
car should be doing: stopped, following the owner, searching for the owner, or
spinning in a circle. The FSM itself only drives the car in STOP and SPIN.
Instead of gating the other nodes, it publishes its state, and safety_node
uses that state to decide whose drive requests to obey:

    STOP, SPIN: this node (/fsm_drive)
    FOLLOW:     pure pursuit (/pursuit_drive)
    SEARCH:     gap follow (/drive_request)

While following, this node forwards the owner's bearing and range to pure
pursuit. Drive commands from this node go to /fsm_drive, not /drive, so that
safety_node can check them before they reach the car.

States:
    STOP: hold still. Start-up state, and also where the car goes after a
        spin, a search timeout, or a switch_owner gesture.
    FOLLOW: pure pursuit drives toward the owner. This node publishes no
        drive commands, only the owner's position.
    SEARCH: the owner was lost. Gap follow drives (safety_node caps its speed)
        until the owner is seen again. This node publishes no drive commands.

    ======================================================
                    NO LONGER DOING SPIN
    SPIN: drive one lap of a tight circle, then go to STOP.
    ======================================================
    
    WIGGLE: wiggly wobbly wiggly wobbly those wheels with the hand signal of spin.



Topics:
    Subscribes: gesture_topic parameter (std_msgs/String), /hand_gesture by default
                owner_topic parameter (std_msgs/Float32MultiArray),
                    /owner_info by default, data = [bearing (rad), range (m)]
    Publishes:  /fsm_drive (ackermann_msgs/AckermannDriveStamped)
                /owner/switch_request (std_msgs/String): asks owner_node to hand
                    ownership to the person the owner points at
                follow_target_topic parameter (std_msgs/Float32MultiArray),
                    /follow_target by default
                state_topic parameter (std_msgs/String), /fsm_state by default.
                    Published every tick; safety_node reads it to pick which
                    source it obeys.

Parameters (defaults are the values used on the car; override for tuning):
    gesture_topic: gesture commands: "stop", "spin", "come" or "switch_owner"
    owner_topic: owner bearing and range from the tracker
    follow_target_topic: owner info forwarded to pure pursuit while following
    state_topic: name of the current state, read by safety_node
    owner_timeout: seconds without owner info before the owner counts as lost
    search_timeout: seconds of searching before giving up and stopping, 0 or
        less to search forever
    spin_speed: speed during the spin (m/s)
    spin_steer_deg: steering angle during the spin (deg, positive = left)
"""

from enum import Enum, auto

import rclpy
from rclpy.node import Node

import numpy as np
from std_msgs.msg import Float32MultiArray, String
from ackermann_msgs.msg import AckermannDriveStamped

# How often the state machine checks timeouts and publishes commands (s).
# 20 Hz is fast enough that STOP and SPIN commands never look stale to
# safety_node, and the state is republished often enough that safety_node
# always knows who to obey.
TICK_PERIOD = 0.05

# How long the owner can go without a new owner_info message before they are
# treated as lost (s). There is no "track valid" flag from the tracker, so a
# silent topic is how we tell the owner is gone. Too low and a single dropped
# frame sends the car into SEARCH; too high and the car keeps driving at an
# owner it can no longer see.
OWNER_TIMEOUT = 0.5

# How long to search before giving up and going to STOP (s). 0 or less means
# search forever.
SEARCH_TIMEOUT = 10.0

# Spin: the car drives a circle at constant speed with the steering held at a
# fixed angle. An Ackermann car can't rotate in place, so this is the tightest
# turn it can do. Positive steering is left, so the spin is always
# anticlockwise.
SPIN_SPEED = 0.8
SPIN_STEER = np.deg2rad(15)

# The amount of times the wheels go left to right
# The time it gives for the wheels to stay on each side.
WIGGLE_COUNT = 3 
WIGGLE_HALF_PERIOD = 0.3

# Distance between the front and rear axles (m). Used with the spin steering
# angle to work out the circle radius: radius = WHEELBASE / tan(steer).
WHEELBASE = 0.33

# Gesture names expected on gesture_topic.
GESTURE_STOP = "stop"
GESTURE_SPIN = "spin"
GESTURE_COME = "come"
GESTURE_SWITCH_OWNER = "switch_owner"


class State(Enum):
    """The behaviours the car can be in. Only one is active at a time."""
    STOP = auto()
    FOLLOW = auto()
    SEARCH = auto()
    SPIN = auto()


class BehaviourFSM(Node):
    """
    Switch the car between STOP, FOLLOW, SEARCH and SPIN.

    Subscribes to the hand gesture and the owner's position. Gestures cause
    transitions (stop always wins, and only stop is accepted during a spin).
    Owner visibility causes the FOLLOW <-> SEARCH transitions. A timer runs the
    current state's behaviour and republishes the state on every tick.

    Attributes:
        Publishes AckermannDriveStamped commands to /fsm_drive.
        Receives gestures and owner info, and calls the matching callbacks.
        state: The current State.
        state_entered: Time the current state was entered (s), used for the
            spin and search timers.
        owner_msg: The most recent owner_info message, or None before the
            first one.
        owner_time: When owner_msg arrived (s). -inf before the first one, so
            the owner starts out as not visible.
        spin_duration: How long one lap of the spin circle takes (s), worked
            out from the spin speed, steering angle and wheelbase.
    """
    def __init__(self):
        super().__init__('fsm_node')

        self.declare_parameter('gesture_topic', '/hand_gesture')
        self.declare_parameter('owner_topic', '/owner_info')
        self.declare_parameter('follow_target_topic', '/follow_target')
        self.declare_parameter('state_topic', '/fsm_state')
        self.declare_parameter('owner_timeout', OWNER_TIMEOUT)
        self.declare_parameter('search_timeout', SEARCH_TIMEOUT)
        self.declare_parameter('spin_speed', SPIN_SPEED)
        self.declare_parameter('spin_steer_deg', float(np.rad2deg(SPIN_STEER)))

        gesture_topic = self.get_parameter('gesture_topic').value
        owner_topic = self.get_parameter('owner_topic').value
        follow_target_topic = self.get_parameter('follow_target_topic').value
        state_topic = self.get_parameter('state_topic').value
        self.owner_timeout = self.get_parameter('owner_timeout').value
        self.search_timeout = self.get_parameter('search_timeout').value
        self.spin_speed = self.get_parameter('spin_speed').value
        self.spin_steer = np.deg2rad(float(self.get_parameter('spin_steer_deg').value))
        drive_topic = '/fsm_drive'

        # One lap of the spin circle. The turning radius at a fixed steering
        # angle is WHEELBASE / tan(steer), and a lap is 2 * pi * radius long,
        # so the time for one lap is that distance divided by the speed.

        """
        still using spin so we dont have to change gesture node and launch files
        """

        # spin_radius = WHEELBASE / np.tan(self.spin_steer)
        # if self.spin_speed <= 0 or abs(self.spin_steer) < 1e-6:
        #     raise ValueError('Spin speed must be positive and steering nonzero')
        # self.spin_duration = abs(2.0 * np.pi * spin_radius / self.spin_speed)
        # self.get_logger().info(
        #     f"Spin radius {spin_radius:.2f} m, lap time {self.spin_duration:.1f} s")

        """
        Wiggle: Wiggle the steering left and right WIGGLE_COUNT times with the
        car standing still. Each side is held for WIGGLE_HALF_PERIOD seconds,
        to gives the wheels time to reach the end of its travel.
        """

        self.spin_duration = 2 * WIGGLE_COUNT * WIGGLE_HALF_PERIOD
        self.get_logger().info(f"Wiggle time {self.spin_duration:.1f} s")

        # Publisher used to send steering and speed commands (STOP and SPIN).
        self.publisher_ = self.create_publisher(AckermannDriveStamped, drive_topic, 10)

        # Publishers used to tell pure pursuit who to follow, and to tell
        # safety_node which source to obey.
        self.target_publisher_ = self.create_publisher(Float32MultiArray, follow_target_topic, 10)
        self.state_publisher_ = self.create_publisher(String, state_topic, 10)
        self.switch_publisher_ = self.create_publisher(String, '/owner/switch_request', 10)

        # Subscribers used to receive gestures and owner info.
        self.gesture_subscriber_ = self.create_subscription(
            String, gesture_topic, self.gesture_callback, 10)
        self.owner_subscriber_ = self.create_subscription(
            Float32MultiArray, owner_topic, self.owner_callback, 10)

        self.state = State.STOP
        self.state_entered = self.now()
        self.owner_msg = None
        self.owner_time = -np.inf

        # Timer that runs the current state's behaviour.
        self.timer_ = self.create_timer(TICK_PERIOD, self.timer_callback)
        self.publish_state()

    def now(self):
        """
        Get the current ROS time in seconds.

        Uses the node's clock rather than the system clock, so the timers
        also behave correctly under simulated time.

        Returns:
            seconds: Current time (s) as a float.
        """
        return self.get_clock().now().nanoseconds * 1e-9

    def gesture_callback(self, msg):
        """
        Handle a hand gesture command and change state if it calls for it.

        The gesture node only publishes once a new command has been read for
        long enough, so every message here is a real command. Rules:
            stop: always goes to STOP, even in the middle of a spin.
            Any other gesture during a spin is ignored.
            come: go to FOLLOW. If the owner isn't visible, the next tick
                drops straight to SEARCH.
            spin: go to SPIN, only from STOP or FOLLOW.
            switch_owner: go to STOP and ask owner_node to switch owner.

        Args:
            msg: Incoming String message holding the gesture name.

        Returns:
            None

        Side effects:
            May change self.state through transition().
        """
        gesture = msg.data.strip().lower()
        self.get_logger().info(f"Gesture '{gesture}' received in {self.state.name}")

        # Stop beats everything else, including a spin in progress.
        if gesture == GESTURE_STOP:
            self.transition(State.STOP)
            return

        # While spinning, only stop is accepted, so the car finishes its circle.
        if self.state == State.SPIN:
            return

        if gesture == GESTURE_COME:
            if self.owner_visible():
                self.transition(State.FOLLOW)
            else:
                self.get_logger().warn('COME blocked: no fresh /owner_info tracker data; staying STOP')
                self.transition(State.STOP)
        elif gesture == GESTURE_SPIN:
            # Spinning while searching would just waste the search, so the
            # spin is only allowed from the two calm states.
            if self.state in (State.STOP, State.FOLLOW):
                self.transition(State.SPIN)
        elif gesture == GESTURE_SWITCH_OWNER:
            self.get_logger().info('SWITCH OWNER: stopped, asking owner_node to switch')
            self.switch_publisher_.publish(String(data=GESTURE_SWITCH_OWNER))
            self.transition(State.STOP)
        else:
            self.get_logger().warn(f"Unknown gesture '{gesture}', ignoring")

    def owner_callback(self, msg):
        """
        Remember the owner's latest bearing and range, and when it arrived.

        The message is expected to hold [bearing (rad), range (m)]. The time
        it arrived is what owner_visible() uses to decide if the owner is lost.

        Args:
            msg: Incoming Float32MultiArray with data = [bearing, range].

        Returns:
            None

        Side effects:
            Updates self.owner_msg and self.owner_time. Malformed messages
            (fewer than two values) are ignored.
        """
        if len(msg.data) < 2:
            return

        self.owner_msg = msg
        self.owner_time = self.now()

    def owner_visible(self):
        """
        Check whether owner info has arrived recently enough to be trusted.

        Returns:
            visible: True if the last owner_info message is newer than
                owner_timeout, False otherwise (including before the first
                message).
        """
        return (self.now() - self.owner_time) < self.owner_timeout

    def transition(self, new_state):
        """
        Switch to a new state and restart the state timer.

        Does nothing if the car is already in new_state, so repeated gestures
        don't restart a timer (for example a second 'come' during FOLLOW).

        Args:
            new_state: The State to switch to.

        Returns:
            None

        Side effects:
            Updates self.state and self.state_entered, logs the change, and
            publishes the new state name.
        """
        if new_state == self.state:
            return

        self.get_logger().info(f"{self.state.name} -> {new_state.name}")
        self.state = new_state
        self.state_entered = self.now()
        self.publish_state()

    def timer_callback(self):
        """
        Run the current state's behaviour once. Called by the timer every tick.

        STOP: publish a stop so nothing stale keeps the car moving.
        FOLLOW: if the owner is lost go to SEARCH, otherwise forward the
            owner info to pure pursuit. No drive command is published here;
            safety_node obeys pure pursuit in this state.
        SEARCH: if the owner is back go to FOLLOW, if the search has gone on
            too long go to STOP. No drive command is published here;
            safety_node obeys gap follow in this state.
        SPIN: drive the circle until one lap is done, then go to STOP.

        The state is republished every tick, so safety_node always knows who
        to obey, even if it starts after this node.

        Returns:
            None

        Side effects:
            May change self.state, and publishes to /fsm_drive,
            follow_target_topic and state_topic.
        """
        now = self.now()

        if self.state == State.STOP:
            self.publish_stop()

        elif self.state == State.FOLLOW:
            if not self.owner_visible():
                # The owner has gone quiet, so stop trusting the old position
                # and start looking for them.
                self.transition(State.SEARCH)
            else:
                self.target_publisher_.publish(self.owner_msg)

        elif self.state == State.SEARCH:
            if self.owner_visible():
                self.transition(State.FOLLOW)
            elif self.search_timeout > 0 and now - self.state_entered > self.search_timeout:
                self.get_logger().warn("Search timed out, stopping")
                self.transition(State.STOP)

        # elif self.state == State.SPIN:
        #     if now - self.state_entered >= self.spin_duration:
        #         self.transition(State.STOP)
        #     else:
        #         drive_msg = AckermannDriveStamped()
        #         drive_msg.drive.steering_angle = float(self.spin_steer)
        #         drive_msg.drive.speed = float(self.spin_speed)
        #         self.publisher_.publish(drive_msg)

        elif self.state == State.SPIN:
            elapsed = now - self.state_entered
            if elapsed >= self.spin_duration:
                self.transition(State.STOP)
            else:
            # Even half-periods steer left, odd ones steer right.
                side = 1.0 if int(elapsed / WIGGLE_HALF_PERIOD) % 2 == 0 else -1.0
                drive_msg = AckermannDriveStamped()
                drive_msg.drive.steering_angle = float(side * self.spin_steer)
                drive_msg.drive.speed = 0.0   # wheels turn, car stays put
                self.publisher_.publish(drive_msg)

        self.publish_state()

    def publish_state(self):
        """
        Publish the name of the current state on state_topic.

        safety_node uses this to pick which source's drive requests it obeys.
        It can also be watched with 'ros2 topic echo' or logged in a bag.
        """
        self.state_publisher_.publish(String(data=self.state.name))

    def publish_stop(self):
        """
        Publish a zero-speed, straight-wheel command to /fsm_drive.

        Used while stopped, so safety_node keeps receiving requests from the
        active source and doesn't mistake this node for having crashed.
        """
        stop_msg = AckermannDriveStamped()
        stop_msg.drive.speed = 0.0
        self.publisher_.publish(stop_msg)


def main(args=None):
    """
    Start the behaviour FSM node and keep it running until shutdown.

    Args:
        args (list of str, optional): Command-line arguments passed to ROS.
    """
    rclpy.init(args=args)
    print("BehaviourFSM Initialized")
    fsm_node = BehaviourFSM()
    rclpy.spin(fsm_node)

    fsm_node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()