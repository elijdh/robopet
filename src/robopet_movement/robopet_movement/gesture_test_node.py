"""Publish one selected gesture to the behaviour FSM for testing."""

import rclpy
from rclpy.node import Node
from std_msgs.msg import String


GESTURES = ('stop', 'wiggle', 'come', 'switch_owner')


class GestureTestNode(Node):
    """Send one valid gesture after an FSM subscriber is available."""

    def __init__(self):
        super().__init__('gesture_test_node')
        self.declare_parameter('gesture', 'stop')
        self.declare_parameter('gesture_topic', '/hand_gesture')

        gesture = str(self.get_parameter('gesture').value).strip().lower()
        if gesture not in GESTURES:
            choices = ', '.join(GESTURES)
            raise ValueError(f"Unknown gesture '{gesture}'. Choose one of: {choices}")

        gesture_topic = self.get_parameter('gesture_topic').value
        self.publisher_ = self.create_publisher(String, gesture_topic, 10)
        self.gesture = gesture
        self.timer_ = self.create_timer(0.1, self.publish_when_connected)
        self.get_logger().info(
            f"Waiting to publish '{self.gesture}' on {gesture_topic}")

    def publish_when_connected(self):
        """Publish once a subscriber exists, avoiding a lost startup message."""
        if self.publisher_.get_subscription_count() == 0:
            return

        self.publisher_.publish(String(data=self.gesture))
        self.get_logger().info(f"Published gesture '{self.gesture}'")
        self.timer_.cancel()
        self.create_timer(0.5, self.shutdown_after_publish)

    def shutdown_after_publish(self):
        """Allow the published message time to be delivered, then exit."""
        rclpy.shutdown()


def main(args=None):
    rclpy.init(args=args)
    node = GestureTestNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
