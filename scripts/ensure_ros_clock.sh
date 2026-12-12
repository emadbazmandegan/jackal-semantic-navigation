#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

set +u
source /opt/ros/humble/setup.bash
set -u

clock_timeout="${JACKAL_CLOCK_CHECK_TIMEOUT_S:-2.0}"
bridge_log="${JACKAL_CLOCK_BRIDGE_LOG:-/tmp/jackal_clock_bridge.log}"
fallback_log="${JACKAL_CLOCK_FALLBACK_LOG:-/tmp/jackal_clock_fallback.log}"

clock_is_advancing() {
  local timeout_s="${1:-${clock_timeout}}"
  python3 - "${timeout_s}" <<'PY'
import sys
import time

import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from rosgraph_msgs.msg import Clock

timeout_s = float(sys.argv[1])
clock_qos = QoSProfile(
    history=HistoryPolicy.KEEP_LAST,
    depth=10,
    reliability=ReliabilityPolicy.BEST_EFFORT,
    durability=DurabilityPolicy.VOLATILE,
)

class ClockProbe(Node):
    def __init__(self):
        super().__init__("jackal_clock_probe")
        self.first = None
        self.last = None
        self.create_subscription(Clock, "/clock", self._on_clock, clock_qos)

    def _on_clock(self, msg):
        value = (int(msg.clock.sec), int(msg.clock.nanosec))
        if self.first is None:
            self.first = value
        self.last = value

    @property
    def advancing(self):
        return self.first is not None and self.last is not None and self.last > self.first

rclpy.init()
node = ClockProbe()
deadline = time.monotonic() + timeout_s
while time.monotonic() < deadline and not node.advancing:
    rclpy.spin_once(node, timeout_sec=0.05)
advancing = node.advancing
node.destroy_node()
rclpy.shutdown()
sys.exit(0 if advancing else 1)
PY
}

kill_matching_processes() {
  # Never stop clocks or bridges belonging to another ROS session by default.
  [[ "${JACKAL_CLEAN_SCENARIO_RESET:-0}" =~ ^(1|true|TRUE|yes|YES|on|ON)$ ]] || return 0
  local pattern="$1"
  mapfile -t pids < <(ps -eo pid=,args= | awk -v pat="${pattern}" '$0 ~ pat && $0 !~ /awk -v pat/ {print $1}')
  if [ "${#pids[@]}" -gt 0 ]; then
    kill "${pids[@]}" 2>/dev/null || true
    sleep 0.5
    kill -9 "${pids[@]}" 2>/dev/null || true
  fi
}

process_exists() {
  local pattern="$1"
  ps -eo pid=,args= | awk -v pat="${pattern}" '$0 ~ pat && $0 !~ /awk -v pat/ {found=1} END {exit found ? 0 : 1}'
}

start_gazebo_clock_bridge() {
  kill_matching_processes 'parameter_bridge .*/clock@rosgraph_msgs/msg/Clock'
  kill_matching_processes 'scripts/ros_wall_clock_publisher.py'
  setsid /opt/ros/humble/lib/ros_gz_bridge/parameter_bridge \
    '/clock@rosgraph_msgs/msg/Clock[ignition.msgs.Clock' \
    --ros-args -r __node:=clock_bridge >"${bridge_log}" 2>&1 &
}

start_wall_clock_fallback() {
  kill_matching_processes 'scripts/ros_wall_clock_publisher.py'
  setsid python3 scripts/ros_wall_clock_publisher.py \
    --rate-hz "${JACKAL_WALL_CLOCK_RATE_HZ:-50}" \
    --source "${JACKAL_CLOCK_FALLBACK_SOURCE:-ign}" >"${fallback_log}" 2>&1 &
}

if [[ "${JACKAL_FORCE_WALL_CLOCK_FALLBACK:-0}" =~ ^(1|true|TRUE|yes|YES|on|ON)$ ]]; then
  if clock_is_advancing "${clock_timeout}"; then
    echo "  ROS /clock: advancing"
    exit 0
  fi
  echo "  ROS /clock: forcing fallback" >&2
  kill_matching_processes 'parameter_bridge .*/clock@rosgraph_msgs/msg/Clock'
  start_wall_clock_fallback
  sleep 1
  if clock_is_advancing "${JACKAL_CLOCK_FALLBACK_VERIFY_TIMEOUT_S:-8.0}"; then
    echo "  ROS /clock: advancing from fallback"
    exit 0
  fi
  echo "Warning: failed to establish forced /clock fallback." >&2
  exit 1
fi

if clock_is_advancing "${clock_timeout}"; then
  if process_exists 'parameter_bridge .*/clock@rosgraph_msgs/msg/Clock'; then
    kill_matching_processes 'scripts/ros_wall_clock_publisher.py'
  fi
  echo "  ROS /clock: advancing"
  exit 0
fi

if ! [[ "${JACKAL_CLEAN_SCENARIO_RESET:-0}" =~ ^(1|true|TRUE|yes|YES|on|ON)$ ]] &&
    process_exists 'parameter_bridge .*/clock@rosgraph_msgs/msg/Clock|scripts/ros_wall_clock_publisher.py'; then
  echo "Clock publisher already exists. Check that process before starting a replacement." >&2
  exit 1
fi

echo "  ROS /clock: missing or stale; restarting Gazebo clock bridge" >&2
start_gazebo_clock_bridge
sleep 2

if clock_is_advancing "${JACKAL_CLOCK_BRIDGE_VERIFY_TIMEOUT_S:-3.0}"; then
  echo "  ROS /clock: advancing from Gazebo bridge"
  exit 0
fi

if [[ "${JACKAL_ALLOW_WALL_CLOCK_FALLBACK:-0}" =~ ^(0|false|FALSE|no|NO|off|OFF)$ ]]; then
  echo "Warning: ROS /clock is still unavailable and wall-clock fallback is disabled." >&2
  exit 1
fi

echo "  ROS /clock: Gazebo bridge unavailable; starting wall-clock fallback" >&2
start_wall_clock_fallback
sleep 1

if clock_is_advancing "${JACKAL_CLOCK_FALLBACK_VERIFY_TIMEOUT_S:-2.0}"; then
  echo "  ROS /clock: advancing from fallback"
  exit 0
fi

echo "Warning: failed to establish ROS /clock." >&2
exit 1
