"""Recognize hand signs and publish debounced movement requests.

When body_node has found the owner (/owner/box), MediaPipe only looks at a square over
their upper body, so hands stay findable at 2-3 m; otherwise it looks at the full frame.
"""
from pathlib import Path
import json
import time
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from ament_index_python.packages import get_package_share_directory
from cv_bridge import CvBridge, CvBridgeError
from sensor_msgs.msg import Image
from std_msgs.msg import String
from robopet_gestures.pipeline import GesturePipeline, HandCrop
from robopet_gestures.command_gate import CommandGate

class HandSignNode(Node):
    def __init__(self):
        super().__init__('hand_sign_node')
        defaults = dict(image_topic='/camera/camera/color/image_raw',
                        confidence_threshold=0.8, hold_frames=5, loss_timeout=1.0, box_timeout=0.5,
                        palm_command='stop', point_command='switch_owner',
                        point_down_command='come', thumb_side_command='wiggle')
        for name, value in defaults.items():
            self.declare_parameter(name, value)
        p = lambda name: self.get_parameter(name).value
        mapping = {label: p(label + '_command') for label in
                   ('palm', 'point', 'point_down', 'thumb_side')}
        if not set(mapping.values()) <= {'stop', 'come', 'wiggle', 'switch_owner'}:
            raise ValueError('Gesture mappings must be stop, come, wiggle or switch_owner')
        if not 0 < p('confidence_threshold') <= 1 or p('hold_frames') < 1 or p('loss_timeout') <= 0:
            raise ValueError('Invalid gesture threshold, frame count or timeout')
        checkpoint = Path(get_package_share_directory('robopet_gestures')) / 'checkpoints/gesture_model.npz'
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        self.pipeline = GesturePipeline(str(checkpoint), p('confidence_threshold'), p('hold_frames'))
        self.gate = CommandGate(mapping, p('loss_timeout'))
        self.crop = HandCrop()
        self.box_timeout = p('box_timeout')
        self.owner_box = None
        self.bridge = CvBridge()
        self.publisher = self.create_publisher(String, '/hand_gesture', 10)
        self.status = self.create_publisher(String, '/gesture/status', 10)
        self.point_pub = self.create_publisher(String, '/gesture/point', 10)
        self.hand_pub = self.create_publisher(String, '/gesture/hand', 10)
        self.last_image = None
        self.camera_stop_sent = False
        self.last_status = 0.0
        self.subscription = self.create_subscription(Image, p('image_topic'), self.on_image, qos_profile_sensor_data)
        # owner's body box from body_node, used to crop around their hands
        self.create_subscription(String, '/owner/box', self.on_owner_box, 10)
        self.timer = self.create_timer(0.1, self.watchdog)
        self.get_logger().info('HAND mappings: ' + str(mapping))
        self.get_logger().info('Waiting for RGB images on ' + p('image_topic'))

    def publish_command(self, command):
        if command is not None:
            self.publisher.publish(String(data=command))
            self.get_logger().info('HAND -> drive request: ' + command.upper())

    def watchdog(self):
        # Hand signs latch in fsm_node; only losing the camera itself stops the car
        # (once), since a stop sign could no longer be seen.
        now = time.monotonic()
        if self.last_image is not None and now - self.last_image > self.gate.loss_timeout:
            if not self.camera_stop_sent:
                self.get_logger().warn('No fresh camera frames; requesting STOP')
                self.publish_command('stop')
                self.camera_stop_sent = True
        else:
            self.camera_stop_sent = False

    def on_owner_box(self, msg):
        try:
            self.owner_box = (time.monotonic(), json.loads(msg.data)['box'])
        except (ValueError, KeyError) as error:
            self.get_logger().warn(f'Bad /owner/box message: {error}', throttle_duration_sec=5.0)

    def on_image(self, msg):
        try:
            frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
            fresh = self.owner_box is not None and time.monotonic() - self.owner_box[0] < self.box_timeout
            region = self.crop.update(self.owner_box[1] if fresh else None, frame.shape)
            result = self.pipeline.process(frame, region)
        except (CvBridgeError, ValueError, RuntimeError) as error:
            self.get_logger().error(str(error), throttle_duration_sec=2.0)
            return
        now = time.monotonic()
        self.last_image = now
        # every frame, for body_node's annotated view: this frame's sign and the hand's box
        box = None
        if result.landmarks is not None:
            (x0, y0), (x1, y1) = result.landmarks.min(0), result.landmarks.max(0)
            box = [float(x0), float(y0), float(x1 - x0), float(y1 - y0)]
        self.hand_pub.publish(String(data=json.dumps(dict(
            label=result.label or 'no_hand', confidence=round(float(result.confidence), 3),
            held=result.command is not None, box=box,
            crop=list(region) if region is not None else None))))
        if result.label == 'point' and result.landmarks is not None:
            # index knuckle (5) and fingertip (8) in image pixels, for owner_node
            base, tip = result.landmarks[5], result.landmarks[8]
            self.point_pub.publish(String(data=json.dumps(
                dict(base=[float(v) for v in base], tip=[float(v) for v in tip]))))
        command = self.gate.update(result.command, now)
        self.publish_command(command)
        if command or now - self.last_status >= 1.0:
            payload = dict(label=result.label or 'no_hand', confidence=round(result.confidence, 3),
                           stable=result.command or 'none', request=command or 'none')
            self.status.publish(String(data=json.dumps(payload)))
            self.get_logger().info(f"HAND: {payload['label']} ({result.confidence:.0%}) | stable: {payload['stable']} | new request: {payload['request']}")
            self.last_status = now

def main(args=None):
    rclpy.init(args=args)
    node = HandSignNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if rclpy.ok():
            node.publish_command('stop')
        node.pipeline.tracker.close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
