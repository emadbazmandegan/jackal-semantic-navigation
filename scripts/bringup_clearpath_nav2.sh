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
map_path="${JACKAL_NAV2_MAP:-/opt/ros/humble/share/clearpath_nav2_demos/maps/warehouse.yaml}"
mapless="${JACKAL_MAPLESS_PLANNING:-0}"
map_source="${JACKAL_MAP_SOURCE:-}"
if [ -f robot_ws/install/setup.bash ]; then
  set +u
  # shellcheck disable=SC1091
  source robot_ws/install/setup.bash
  set -u
fi
if [[ "${map_source}" =~ ^(slam|slam_toolbox|live_slam|occupancy_grid)$ ]]; then
  launch_file="clearpath_j100_slam_nav2.launch.py"
  echo "Clearpath Nav2 live SLAM frontier stack:"
elif [[ "${mapless}" =~ ^(1|true|TRUE|yes|YES|on|ON)$ ]]; then
  launch_file="clearpath_j100_nav2_mapless.launch.py"
  echo "Clearpath Nav2 mapless local waypoint stack:"
else
  launch_file="clearpath_j100_nav2_warehouse.launch.py"
  echo "Clearpath Nav2 map:"
fi
echo "  setup_path: ${setup_path}"
echo "  world:      ${JACKAL_SIM_WORLD_PROFILE}"
if [[ "${launch_file}" == *mapless* ]]; then
  echo "  map:       disabled"
elif [[ "${launch_file}" == *slam* ]]; then
  echo "  map:       live SLAM on /j100_kg/map"
else
  echo "  map:       ${map_path}"
fi
echo
if [[ "${launch_file}" == *mapless* || "${launch_file}" == *slam* ]]; then
  ros2 launch jackal_gazebo_sim "${launch_file}" use_sim_time:="${use_sim_time}" &
else
  ros2 launch jackal_gazebo_sim "${launch_file}" \
    setup_path:="${setup_path}" use_sim_time:="${use_sim_time}" map:="${map_path}" &
fi
launch_pid=$!

python3 scripts/relay_cmd_vel_to_platform.py &
relay_pid=$!

cleanup() {
  kill "${relay_pid}" 2>/dev/null || true
  kill "${launch_pid}" 2>/dev/null || true
  wait "${relay_pid}" 2>/dev/null || true
  wait "${launch_pid}" 2>/dev/null || true
}
trap cleanup INT TERM

sleep 18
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
