#!/usr/bin/env python3
"""Publish a ROS /clock when the Gazebo clock bridge is absent.

This is a fallback for headless simulation runs. The preferred clock source is
the ros_gz_bridge /clock bridge. By default this node shells out to Ignition's
own /clock topic and republishes Gazebo sim time into ROS. Wall time is kept as
a last-resort mode because Nav2 TF requires the same time base as Gazebo.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import threading
import time

import rclpy
from builtin_interfaces.msg import Time as RosTime
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from rosgraph_msgs.msg import Clock


class WallClockPublisher(Node):
    def __init__(self, rate_hz: float, source: str) -> None:
        super().__init__("jackal_wall_clock_fallback")
        clock_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
        )
        self._publisher = self.create_publisher(Clock, "/clock", clock_qos)
        self._source = source
        self._latest_ignition_clock: tuple[int, int] | None = None
        self._latest_ignition_clock_wall_s = 0.0
        if source == "ign":
            threading.Thread(target=self._read_ignition_clock, daemon=True).start()
        period_s = 1.0 / max(rate_hz, 1.0)
        self.create_timer(period_s, self._publish_clock)

    def _publish_clock(self) -> None:
        if self._source == "ign":
            latest = self._latest_ignition_clock
            if latest and (time.monotonic() - self._latest_ignition_clock_wall_s) < 2.0:
                msg = Clock()
                msg.clock = RosTime(sec=latest[0], nanosec=latest[1])
                self._publisher.publish(msg)
            return
        now = time.time()
        sec = int(now)
        nsec = int((now - sec) * 1_000_000_000)
        msg = Clock()
        msg.clock = RosTime(sec=sec, nanosec=nsec)
        self._publisher.publish(msg)

    def _read_ignition_clock(self) -> None:
        while rclpy.ok():
            try:
                process = subprocess.Popen(
                    ["ign", "topic", "-e", "-t", "/clock"],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                    text=True,
                    bufsize=1,
                )
            except OSError as exc:
                self.get_logger().warning(f"Unable to start Ignition clock reader: {exc}")
                time.sleep(2.0)
                continue
            sim_sec: int | None = None
            sim_nsec: int | None = None
            in_sim_block = False
            try:
                assert process.stdout is not None
                for raw_line in process.stdout:
                    line = raw_line.strip()
                    if line == "sim {":
                        in_sim_block = True
                        sim_sec = None
                        sim_nsec = None
                        continue
                    if in_sim_block and line == "}":
                        if sim_sec is not None:
                            self._latest_ignition_clock = (sim_sec, sim_nsec or 0)
                            self._latest_ignition_clock_wall_s = time.monotonic()
                        in_sim_block = False
                        continue
                    if not in_sim_block:
                        continue
                    sec_match = re.match(r"sec:\s*(-?\d+)", line)
                    if sec_match:
                        sim_sec = int(sec_match.group(1))
                        continue
                    nsec_match = re.match(r"nsec:\s*(\d+)", line)
                    if nsec_match:
                        sim_nsec = int(nsec_match.group(1))
            finally:
                process.kill()
                process.wait(timeout=2)
            time.sleep(0.5)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rate-hz", type=float, default=50.0)
    parser.add_argument("--source", choices=["ign", "wall"], default="ign")
    args = parser.parse_args()
    rclpy.init()
    node = WallClockPublisher(args.rate_hz, args.source)
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
