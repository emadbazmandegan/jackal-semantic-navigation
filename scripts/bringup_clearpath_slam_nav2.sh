#!/usr/bin/env bash
set -euo pipefail
set +u
source /opt/ros/humble/setup.bash
set -u
cd "$(dirname "$0")/.."
source scripts/sim_world_env.sh
setup_path="${1:-$PWD/clearpath}"
setup_path="${setup_path%/}/"
use_sim_time="${2:-true}"

if [ -f robot_ws/install/setup.bash ]; then
  set +u
  # shellcheck disable=SC1091
  source robot_ws/install/setup.bash
  set -u
fi

echo "Clearpath J100 live SLAM + Nav2 stack:"
echo "  setup_path: ${setup_path}"
echo "  world:      ${JACKAL_SIM_WORLD_PROFILE}"
echo "  map source: slam_toolbox online occupancy grid"
echo "  map topic:  /j100_kg/map"
echo

ros2 launch jackal_gazebo_sim clearpath_j100_slam_nav2.launch.py use_sim_time:="${use_sim_time}" &
launch_pid=$!

cleanup() {
  kill "${launch_pid}" 2>/dev/null || true
  wait "${launch_pid}" 2>/dev/null || true
}
trap cleanup INT TERM

sleep 20
timeout 15 ./scripts/activate_clearpath_nav2_lifecycle.sh || true

set_velocity_param() {
  local name="$1"
  local value="$2"
  for _ in {1..8}; do
    if timeout 8 ros2 param set --no-daemon /j100_kg/velocity_smoother "${name}" "${value}"; then
      return 0
    fi
    sleep 2
  done
  echo "Warning: could not set /j100_kg/velocity_smoother ${name}=${value}" >&2
  return 0
}

set_velocity_param max_velocity "${JACKAL_NAV2_MAX_VELOCITY:-[2.0, 0.0, 2.0]}"
set_velocity_param min_velocity "${JACKAL_NAV2_MIN_VELOCITY:-[-1.0, 0.0, -2.0]}"
set_velocity_param max_accel "${JACKAL_NAV2_MAX_ACCEL:-[3.0, 0.0, 4.0]}"
set_velocity_param max_decel "${JACKAL_NAV2_MAX_DECEL:-[-3.0, 0.0, -4.0]}"
wait "${launch_pid}"
