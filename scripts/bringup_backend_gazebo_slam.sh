#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

export JACKAL_MAPLESS_PLANNING="${JACKAL_MAPLESS_PLANNING:-0}"
export JACKAL_MAP_SOURCE="${JACKAL_MAP_SOURCE:-slam_toolbox}"
export JACKAL_MAP_TOPIC="${JACKAL_MAP_TOPIC:-/j100_kg/map}"
export JACKAL_MAP_FRAME="${JACKAL_MAP_FRAME:-map}"
export JACKAL_ODOM_FRAME="${JACKAL_ODOM_FRAME:-odom}"
export JACKAL_PUBLISH_MAP_TO_ODOM="${JACKAL_PUBLISH_MAP_TO_ODOM:-0}"
export JACKAL_REQUIRE_LIVE_MAP_FRONTIERS="${JACKAL_REQUIRE_LIVE_MAP_FRONTIERS:-1}"
export JACKAL_REQUIRE_GEOMETRIC_FRONTIER_EVIDENCE="${JACKAL_REQUIRE_GEOMETRIC_FRONTIER_EVIDENCE:-1}"
export JACKAL_NAV2_ACTION="${JACKAL_NAV2_ACTION:-/j100_kg/navigate_to_pose}"
export JACKAL_NAV2_COMPUTE_PATH_ACTION="${JACKAL_NAV2_COMPUTE_PATH_ACTION:-/j100_kg/compute_path_to_pose}"

echo "Gazebo backend in live SLAM frontier mode:"
echo "  ROS map: ${JACKAL_MAP_TOPIC}"
echo "  Goal frame: ${JACKAL_MAP_FRAME}"
echo "  Map source: ${JACKAL_MAP_SOURCE}"
echo

exec ./scripts/bringup_backend_gazebo.sh
