#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

set +u
source /opt/ros/humble/setup.bash
if [ -f robot_ws/install/setup.bash ]; then
  source robot_ws/install/setup.bash
fi
set -u

database_path="${JACKAL_RTABMAP_DB:-/tmp/jackal_kg_rtabmap.db}"
clear_on_start="${JACKAL_RTABMAP_CLEAR_DB_ON_START:-1}"
max_db_mb="${JACKAL_RTABMAP_MAX_DB_MB:-2048}"
watch_interval_s="${JACKAL_RTABMAP_WATCH_INTERVAL_S:-15}"
restart_on_limit="${JACKAL_RTABMAP_RESTART_ON_DB_LIMIT:-1}"

if ! [[ "${max_db_mb}" =~ ^[0-9]+$ ]]; then
  echo "Invalid JACKAL_RTABMAP_MAX_DB_MB=${max_db_mb}; using 2048." >&2
  max_db_mb=2048
fi

if ! [[ "${watch_interval_s}" =~ ^[0-9]+$ ]]; then
  echo "Invalid JACKAL_RTABMAP_WATCH_INTERVAL_S=${watch_interval_s}; using 15." >&2
  watch_interval_s=15
fi

max_db_bytes=$((max_db_mb * 1024 * 1024))
launch_pid=""

is_enabled() {
  [[ "${1:-}" =~ ^(1|true|TRUE|yes|YES|on|ON)$ ]]
}

db_files() {
  printf '%s\n' \
    "${database_path}" \
    "${database_path}-journal" \
    "${database_path}-shm" \
    "${database_path}-wal"
}

db_bytes() {
  db_files | xargs -r du -cb 2>/dev/null | awk '/total$/ {print $1}' | tail -n 1
}

remove_db_files() {
  db_files | xargs -r rm -f --
}

stop_launch() {
  if [ -n "${launch_pid}" ] && kill -0 "${launch_pid}" 2>/dev/null; then
    kill -TERM -- "-${launch_pid}" 2>/dev/null || kill -TERM "${launch_pid}" 2>/dev/null || true
    sleep 2
    kill -KILL -- "-${launch_pid}" 2>/dev/null || kill -KILL "${launch_pid}" 2>/dev/null || true
  fi
}

handle_shutdown() {
  stop_launch
  exit 143
}

trap handle_shutdown INT TERM
trap stop_launch EXIT

mkdir -p "$(dirname "${database_path}")"

current_db_bytes="$(db_bytes || true)"
current_db_bytes="${current_db_bytes:-0}"
if is_enabled "${clear_on_start}"; then
  echo "Clearing RTAB-Map DB on startup: ${database_path}"
  remove_db_files
elif [ "${current_db_bytes}" -gt "${max_db_bytes}" ]; then
  echo "Existing RTAB-Map DB is over ${max_db_mb} MB; deleting ${database_path} before startup." >&2
  remove_db_files
fi

echo "Starting RTAB-Map RGB-D 3D mapping:"
echo "  RGB:     /j100_kg/sensors/camera_0/color/image"
echo "  Depth:   /j100_kg/sensors/camera_0/depth/image"
echo "  Odom:    /j100_kg/platform/odom/filtered"
echo "  TF:      /j100_kg/tf"
echo "  Cloud:   /j100_kg/rtabmap/cloud_map plus /j100_kg/rtabmap/live_cloud"
echo "  DB:      ${database_path}"
echo "  DB cap:  ${max_db_mb} MB; watchdog every ${watch_interval_s}s; restart_on_limit=${restart_on_limit}"
echo

while true; do
  limit_exceeded=0
  setsid ros2 launch jackal_gazebo_sim clearpath_j100_rtabmap.launch.py database_path:="${database_path}" &
  launch_pid="$!"

  while kill -0 "${launch_pid}" 2>/dev/null; do
    sleep "${watch_interval_s}"
    current_db_bytes="$(db_bytes || true)"
    current_db_bytes="${current_db_bytes:-0}"
    if [ "${current_db_bytes}" -gt "${max_db_bytes}" ]; then
      echo "RTAB-Map DB exceeded ${max_db_mb} MB (${current_db_bytes} bytes); restarting RTAB-Map and clearing DB." >&2
      limit_exceeded=1
      stop_launch
      break
    fi
  done

  set +e
  wait "${launch_pid}" 2>/dev/null
  status="$?"
  set -e
  launch_pid=""

  if [ "${limit_exceeded}" -eq 1 ]; then
    remove_db_files
    if is_enabled "${restart_on_limit}"; then
      sleep 2
      continue
    fi
    exit 75
  fi

  exit "${status}"
done
