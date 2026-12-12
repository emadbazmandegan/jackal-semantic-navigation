#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
set +u
source /opt/ros/humble/setup.bash
set -u
setup_path="${1:-$PWD/clearpath}"
mode="${2:-headless}"
if [ $# -ge 3 ]; then
  export JACKAL_SIM_WORLD_PROFILE="$3"
fi
# shellcheck disable=SC1091
source scripts/sim_world_env.sh
world="${JACKAL_GAZEBO_WORLD_NAME:-${JACKAL_GAZEBO_WORLD:-warehouse}}"
world_path="${JACKAL_GAZEBO_WORLD_PATH:-}"
echo "Clearpath J100 Gazebo:"
echo "  setup_path: ${setup_path}"
echo "  robot.yaml: ${setup_path}/robot.yaml"
echo "  world:      ${world}"
if [ -n "${world_path}" ]; then
  echo "  world_path: ${world_path}"
fi
echo "  mode:       ${mode}"
echo
if [ "${mode}" = "gui" ]; then
  ros2 launch clearpath_gz simulation.launch.py setup_path:="${setup_path}" world:="${world}" rviz:=false
else
  if [ -f robot_ws/install/setup.bash ]; then
    set +u
    # shellcheck disable=SC1091
    source robot_ws/install/setup.bash
    set -u
  fi
  launch_args=(
    setup_path:="${setup_path}"
    world:="${world}"
    rviz:=false
    x:="${JACKAL_GAZEBO_SPAWN_X:-0.0}"
    y:="${JACKAL_GAZEBO_SPAWN_Y:-0.0}"
    z:="${JACKAL_GAZEBO_SPAWN_Z:-0.15}"
    yaw:="${JACKAL_GAZEBO_SPAWN_YAW:-0.0}"
  )
  if [ -n "${world_path}" ]; then
    launch_args+=(world_path:="${world_path}")
  fi
  ros2 launch jackal_gazebo_sim clearpath_j100_warehouse_headless.launch.py "${launch_args[@]}" &
  launch_pid=$!
  clock_watch_pid=""

  cleanup() {
    if [ -n "${clock_watch_pid}" ]; then
      kill "${clock_watch_pid}" 2>/dev/null || true
      wait "${clock_watch_pid}" 2>/dev/null || true
    fi
    kill "${launch_pid}" 2>/dev/null || true
    wait "${launch_pid}" 2>/dev/null || true
  }
  trap cleanup INT TERM

  activate_platform_controller() {
    sleep "${JACKAL_PLATFORM_CONTROLLER_RECOVERY_DELAY_S:-8}"
    for _ in {1..12}; do
      controller_state="$(
        timeout 8 ros2 control list_controllers \
          --spin-time 2 \
          -c /j100_kg/controller_manager \
          2>/tmp/jackal_controller_state.log || true
      )"
      if printf '%s\n' "${controller_state}" | grep -q "platform_velocity_controller.*active"; then
        echo "  platform_velocity_controller: active"
        return 0
      fi
      if grep -q "rclpy.ok" /tmp/jackal_controller_state.log 2>/dev/null; then
        ros2 daemon stop >/dev/null 2>&1 || true
      fi
      if printf '%s\n' "${controller_state}" | grep -q "platform_velocity_controller"; then
        timeout 12 ros2 control switch_controllers \
          -c /j100_kg/controller_manager \
          --activate platform_velocity_controller >/tmp/jackal_controller_activate.log 2>&1 || true
      else
        timeout 35 /opt/ros/humble/lib/controller_manager/spawner \
          --controller-manager-timeout 30 \
          platform_velocity_controller \
          --ros-args -r __ns:=/j100_kg >/tmp/jackal_controller_activate.log 2>&1 || true
      fi
      sleep 3
    done
    echo "Warning: platform_velocity_controller did not become active; joystick/Nav2 movement may not work." >&2
    cat /tmp/jackal_controller_activate.log >&2 2>/dev/null || true
    return 0
  }

  ensure_ros_clock() {
    for _ in {1..8}; do
      if ./scripts/ensure_ros_clock.sh; then
        return 0
      fi
      sleep 2
    done
    echo "Warning: ROS /clock did not become available; use_sim_time controllers may not move." >&2
    return 0
  }

  ensure_ros_clock_loop() {
    while kill -0 "${launch_pid}" 2>/dev/null; do
      ensure_ros_clock || true
      sleep "${JACKAL_CLOCK_WATCHDOG_INTERVAL_S:-5}"
    done
  }

  if [[ "${JACKAL_CLOCK_STARTUP_CHECK_ENABLED:-1}" =~ ^(0|false|FALSE|no|NO|off|OFF)$ ]]; then
    :
  elif [[ ! "${JACKAL_CLOCK_WATCHDOG_ENABLED:-1}" =~ ^(0|false|FALSE|no|NO|off|OFF)$ ]]; then
    ensure_ros_clock_loop &
    clock_watch_pid=$!
  else
    ensure_ros_clock || true
  fi
  activate_platform_controller &
  wait "${launch_pid}"
fi
