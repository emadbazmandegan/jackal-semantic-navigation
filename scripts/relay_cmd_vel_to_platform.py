#!/usr/bin/env python3
from __future__ import annotations

import os
import time

import rclpy
from geometry_msgs.msg import Twist
from rclpy.node import Node


class CmdVelRelay(Node):
    def __init__(self) -> None:
        super().__init__("jackal_cmd_vel_platform_relay")
        self.source_topic = os.getenv("JACKAL_NAV2_CMD_VEL_TOPIC", "/j100_kg/cmd_vel")
        self.target_topic = os.getenv(
            "JACKAL_PLATFORM_CMD_VEL_TOPIC",
            "/j100_kg/platform/cmd_vel_unstamped",
        )
        self.timeout_s = float(os.getenv("JACKAL_CMD_RELAY_TIMEOUT_S", "0.35"))
        self._last_msg_s = 0.0
        self._last_sent_zero = True
        self._publisher = self.create_publisher(Twist, self.target_topic, 10)
        self.create_subscription(Twist, self.source_topic, self._on_twist, 10)
        self.create_timer(0.05, self._watchdog)
        self.get_logger().info(f"Relaying {self.source_topic} -> {self.target_topic}")

    def _on_twist(self, message: Twist) -> None:
        self._last_msg_s = time.monotonic()
        self._last_sent_zero = _is_zero_twist(message)
        self._publisher.publish(message)

    def _watchdog(self) -> None:
        if not self._last_msg_s:
            return
        if self._last_sent_zero:
            return
        if time.monotonic() - self._last_msg_s < self.timeout_s:
            return
        self._publisher.publish(Twist())
        self._last_sent_zero = True


def _is_zero_twist(message: Twist) -> bool:
    return (
        abs(float(message.linear.x)) < 1e-6
        and abs(float(message.linear.y)) < 1e-6
        and abs(float(message.linear.z)) < 1e-6
        and abs(float(message.angular.x)) < 1e-6
        and abs(float(message.angular.y)) < 1e-6
        and abs(float(message.angular.z)) < 1e-6
    )


def main() -> None:
    rclpy.init()
    node = CmdVelRelay()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
