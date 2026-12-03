"""
Owner node for RoboPet (F1Tenth).

Keeps track of who the owner is. body_node follows whoever this node names.
The first registered owner that face_node names in LOCK_RESULTS results in a
row becomes the owner. After that, the owner only changes when fsm_node asks
for a switch (the owner points at someone):
  1. Candidates: every known face (not "unknown", not the owner) seen in the
     last recent_window seconds.
  2. If hand_sign_node sent a pointing direction, the new owner is the nearest
     candidate on the side (left/right in the image) the finger points to.
  3. With no direction, the switch only goes ahead if there is exactly one
     candidate.

Topics:
    Subscribes: /face/detections (std_msgs/String): face_node's JSON
                /owner/switch_request (std_msgs/String): sent by fsm_node on a switch_owner gesture
                /gesture/point (std_msgs/String): JSON {"base": [x, y], "tip": [x, y]}, index
                    knuckle and fingertip in image pixels, from hand_sign_node
    Publishes:  /owner/name (std_msgs/String): current owner's name, transient local so
                    nodes that start later still get it

Parameters:
    owner_name: registered owner names, comma separated; the first one recognised
        becomes the owner (default 'elijah,jerry', same as body_node)
    recent_window: s a face or pointing direction counts as current (default 1.0)
    min_point_side: how sideways the finger must point, as the left/right part of
        the knuckle-to-tip direction (0-1, default 0.5)
"""

import json
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from std_msgs.msg import String

# face_node results in a row naming a registered owner before they are first taken as owner
LOCK_RESULTS = 3


class OwnerNode(Node):
    """
    Pick the first owner, then hand ownership to whoever the owner points at.

    Attributes:
        owner: Current owner's name, or None before the first lock.
        streaks: Registered owner -> face_node results in a row naming them.
        faces: (arrival time, name, face centre [x, y]) for recently seen known faces.
        point: (arrival time, base [x, y], tip [x, y]) of the newest pointing hand, or None.
    """
    def __init__(self) -> None:
        super().__init__('owner_node')

        self.declare_parameter('owner_name', 'elijah,jerry,nole')
        self.declare_parameter('recent_window', 1.0)
        self.declare_parameter('min_point_side', 0.5)
        self.owner_names = [n.strip() for n in
                            str(self.get_parameter('owner_name').value).split(',') if n.strip()]
        self.recent_window = self.get_parameter('recent_window').value
        self.min_point_side = self.get_parameter('min_point_side').value

        self.owner = None
        self.streaks: Dict[str, int] = {}
        self.faces: List[Tuple[float, str, np.ndarray]] = []
        self.point = None

        # Publisher for the owner's name, latched for late joiners
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.owner_publisher = self.create_publisher(String, '/owner/name', latched)

        self.create_subscription(String, '/face/detections', self.faces_callback, 10)
        self.create_subscription(String, '/owner/switch_request', self.switch_callback, 10)
        self.create_subscription(String, '/gesture/point', self.point_callback, 10)

        self.get_logger().info(f"Owner Node started. Registered owners: {self.owner_names}")

    def faces_callback(self, msg: String) -> None:
        """
        Remember recent known faces, and lock onto the first registered owner.

        Args:
            msg: face_node's JSON detections.
        """
        try:
            faces = json.loads(msg.data)['faces']
            named = [(f['name'], np.array([f['box'][0] + f['box'][2] / 2,
                                           f['box'][1] + f['box'][3] / 2])) for f in faces]
        except (ValueError, KeyError, TypeError, IndexError) as e:
            self.get_logger().warn(f"Bad /face/detections message: {e}", throttle_duration_sec=5.0)
            return

        now = time.monotonic()
        self.faces = [f for f in self.faces if now - f[0] <= self.recent_window]
        self.faces += [(now, name, c) for name, c in named if name not in ('unknown', 'none')]

        if self.owner is None:
            seen = {name for name, _ in named if name in self.owner_names}
            self.streaks = {n: self.streaks.get(n, 0) + 1 for n in seen}
            ready = [n for n in self.owner_names if self.streaks.get(n, 0) >= LOCK_RESULTS]
            if ready:
                self.set_owner(ready[0], 'first registered owner recognised')

    def point_callback(self, msg: String) -> None:
        """
        Remember the newest pointing hand.

        Args:
            msg: JSON {"base": [x, y], "tip": [x, y]} in image pixels.
        """
        try:
            data = json.loads(msg.data)
            self.point = (time.monotonic(), np.array(data['base'], float), np.array(data['tip'], float))
        except (ValueError, KeyError, TypeError) as e:
            self.get_logger().warn(f"Bad /gesture/point message: {e}", throttle_duration_sec=5.0)

    def switch_callback(self, msg: String) -> None:
        """
        Hand ownership to the person the owner is pointing at, if one can be picked.

        Args:
            msg: Switch request from fsm_node (contents unused).
        """
        if self.owner is None:
            self.get_logger().warn("Switch ignored: no owner yet")
            return

        now = time.monotonic()
        recent = self.latest_faces(now)
        recent.pop(self.owner, None)
        if not recent:
            self.get_logger().warn("Switch ignored: no other known face in view")
            return

        point = self.point if self.point and now - self.point[0] <= self.recent_window else None
        if point is None:
            if len(recent) != 1:
                self.get_logger().warn(
                    f"Switch ignored: {sorted(recent)} in view and no pointing direction")
                return
            target = next(iter(recent))
        else:
            target = self.pointed_at(point[1], point[2], recent)
            if target is None:
                return

        self.set_owner(target, f"switched from {self.owner}")

    def latest_faces(self, now: float) -> Dict[str, np.ndarray]:
        """
        Newest face centre per known name within recent_window.

        Args:
            now: Current monotonic time (s).

        Returns:
            name -> face centre [x, y] in image pixels.
        """
        latest = {}
        for t, name, c in self.faces:
            if now - t <= self.recent_window:
                latest[name] = c
        return latest

    def pointed_at(self, base: np.ndarray, tip: np.ndarray,
                   candidates: Dict[str, np.ndarray]) -> Optional[str]:
        """
        Pick the nearest candidate on the side the finger points to (left/right in the image).

        Args:
            base: Index knuckle [x, y] in image pixels.
            tip: Index fingertip [x, y] in image pixels.
            candidates: name -> face centre of everyone except the owner.

        Returns:
            The target's name, or None (reason logged).
        """
        direction = tip - base
        length = np.linalg.norm(direction)
        if length < 1e-3 or abs(direction[0]) < self.min_point_side * length:
            self.get_logger().warn("Switch ignored: finger not pointing left or right")
            return None

        side = np.sign(direction[0])
        on_side = {n: (c[0] - tip[0]) * side for n, c in candidates.items()
                   if (c[0] - tip[0]) * side > 0}
        if not on_side:
            self.get_logger().warn(
                f"Switch ignored: no known face to the {'right' if side > 0 else 'left'} of the hand "
                f"(in view: {sorted(candidates)})")
            return None
        return min(on_side, key=on_side.get)

    def set_owner(self, name: str, why: str) -> None:
        """
        Change the owner and publish it.

        Args:
            name: New owner's name.
            why: Reason, for the log.
        """
        self.owner = name
        self.owner_publisher.publish(String(data=name))
        self.get_logger().info(f"Owner is now '{name}' ({why})")


def main(args: Optional[List[str]] = None) -> None:
    rclpy.init(args=args)
    owner_node = OwnerNode()

    try:
        rclpy.spin(owner_node)
    except KeyboardInterrupt:
        pass
    owner_node.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()


if __name__ == '__main__':
    main()
