#!/usr/bin/env bash
set -euo pipefail

set +u
source /opt/ros/humble/setup.bash
set -u
export ROS2CLI_DISABLE_DAEMON=1

is_truthy() {
  [[ "${1:-0}" =~ ^(1|true|TRUE|yes|YES|on|ON)$ ]]
}

uses_live_slam() {
  [[ "${JACKAL_MAP_SOURCE:-slam_toolbox}" =~ ^(slam|slam_toolbox|live_slam|occupancy_grid)$ ]]
}

wait_for_node() {
  local node="$1"
  local deadline=$((SECONDS + 20))
  until ros2 node list 2>/dev/null | grep -qx "$node"; do
    if ((SECONDS >= deadline)); then
      echo "Nav2 lifecycle node not found: $node" >&2
      return 1
    fi
    sleep 0.5
  done
}

transition_node() {
  local node="$1"
  wait_for_node "$node" || return 0
  local state
  state="$(ros2 lifecycle get "$node" 2>/dev/null | awk '{print $1}' || true)"
  case "$state" in
    active)
      return 0
      ;;
    inactive)
      timeout 12 ros2 lifecycle set "$node" activate || true
      ;;
    unconfigured)
      timeout 12 ros2 lifecycle set "$node" configure || true
      timeout 12 ros2 lifecycle set "$node" activate || true
      ;;
    *)
      echo "Nav2 lifecycle node $node is in unexpected state: ${state:-unknown}" >&2
      ;;
  esac
}

if is_truthy "${JACKAL_MAPLESS_PLANNING:-0}"; then
  echo "Skipping map_server/amcl activation for mapless Nav2."
elif uses_live_slam; then
  echo "Skipping map_server/amcl activation for live SLAM Nav2."
else
  transition_node /j100_kg/map_server
  transition_node /j100_kg/amcl
fi
transition_node /j100_kg/controller_server
transition_node /j100_kg/planner_server
transition_node /j100_kg/behavior_server
transition_node /j100_kg/bt_navigator
transition_node /j100_kg/waypoint_follower
transition_node /j100_kg/velocity_smoother

if ! is_truthy "${JACKAL_MAPLESS_PLANNING:-0}" && ! uses_live_slam \
  && is_truthy "${JACKAL_NAV2_PUBLISH_INITIALPOSE_ON_ACTIVATE:-1}"; then
  initial_x="${JACKAL_INITIALPOSE_X:-${JACKAL_GAZEBO_SPAWN_X:-0.0}}"
  initial_y="${JACKAL_INITIALPOSE_Y:-${JACKAL_GAZEBO_SPAWN_Y:-0.0}}"
  initial_yaw="${JACKAL_INITIALPOSE_YAW:-${JACKAL_GAZEBO_SPAWN_YAW:-0.0}}"
  read -r initial_qz initial_qw < <(
    python3 - <<'PY' "${initial_yaw}"
import math
import sys

yaw = float(sys.argv[1])
print(math.sin(yaw / 2.0), math.cos(yaw / 2.0))
PY
  )
  ros2 topic pub --once --wait-matching-subscriptions 1 \
    /j100_kg/initialpose \
    geometry_msgs/msg/PoseWithCovarianceStamped \
    "{header: {frame_id: map}, pose: {pose: {position: {x: ${initial_x}, y: ${initial_y}, z: 0.0}, orientation: {z: ${initial_qz}, w: ${initial_qw}}}}}" >/tmp/j100_kg_initialpose.log 2>&1 || true
fi

echo "Nav2 lifecycle states:"
summary_nodes=(/j100_kg/controller_server /j100_kg/planner_server /j100_kg/bt_navigator)
if ! is_truthy "${JACKAL_MAPLESS_PLANNING:-0}" && ! uses_live_slam; then
  summary_nodes=(/j100_kg/map_server /j100_kg/amcl "${summary_nodes[@]}")
fi
for node in "${summary_nodes[@]}"; do
  printf "  %s: " "$node"
  ros2 lifecycle get "$node" 2>/dev/null || true
done
