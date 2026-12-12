#!/usr/bin/env bash
# Shared Gazebo world profile defaults for launch/backend scripts.

selected_file=".jackal_kg_agent/selected_sim_world.json"
selected_profile=""
if [ -z "${JACKAL_SIM_WORLD_PROFILE:-}" ] && [ -f "${selected_file}" ]; then
  selected_profile="$(python3 - <<'PY' "${selected_file}" 2>/dev/null || true
import json
import sys
from pathlib import Path

path = Path(sys.argv[1])
try:
    print(str(json.loads(path.read_text()).get("profile_id", "")).strip())
except Exception:
    print("")
PY
)"
fi

profile="${JACKAL_SIM_WORLD_PROFILE:-${selected_profile:-clearpath_warehouse}}"
case "${profile}" in
  warehouse|clearpath|clearpath_warehouse)
    export JACKAL_SIM_WORLD_PROFILE="clearpath_warehouse"
    export JACKAL_GAZEBO_WORLD_NAME="${JACKAL_GAZEBO_WORLD_NAME:-warehouse}"
    export JACKAL_GAZEBO_WORLD_PATH="${JACKAL_GAZEBO_WORLD_PATH:-/opt/ros/humble/share/clearpath_gz/worlds/warehouse.sdf}"
    export JACKAL_GAZEBO_SPAWN_X="${JACKAL_GAZEBO_SPAWN_X:-0.0}"
    export JACKAL_GAZEBO_SPAWN_Y="${JACKAL_GAZEBO_SPAWN_Y:-0.0}"
    export JACKAL_GAZEBO_SPAWN_Z="${JACKAL_GAZEBO_SPAWN_Z:-0.15}"
    export JACKAL_GAZEBO_SPAWN_YAW="${JACKAL_GAZEBO_SPAWN_YAW:-0.0}"
    export JACKAL_NAV2_MAP="${JACKAL_NAV2_MAP:-/opt/ros/humble/share/clearpath_nav2_demos/maps/warehouse.yaml}"
    ;;
  office|husarion|husarion_office)
    export JACKAL_SIM_WORLD_PROFILE="husarion_office"
    export JACKAL_GAZEBO_WORLD_NAME="${JACKAL_GAZEBO_WORLD_NAME:-husarion_office}"
    export JACKAL_GAZEBO_WORLD_PATH="${JACKAL_GAZEBO_WORLD_PATH:-$PWD/third_party/husarion_gz_worlds/worlds/husarion_office.sdf}"
    office_resources="$PWD/third_party/husarion_gz_worlds/models:$PWD/third_party/husarion_gz_worlds/worlds"
    if [ -n "${JACKAL_GAZEBO_EXTRA_RESOURCE_PATHS:-}" ]; then
      export JACKAL_GAZEBO_EXTRA_RESOURCE_PATHS="${office_resources}:${JACKAL_GAZEBO_EXTRA_RESOURCE_PATHS}"
    else
      export JACKAL_GAZEBO_EXTRA_RESOURCE_PATHS="${office_resources}"
    fi
    export JACKAL_GAZEBO_SPAWN_X="${JACKAL_GAZEBO_SPAWN_X:-1.0}"
    export JACKAL_GAZEBO_SPAWN_Y="${JACKAL_GAZEBO_SPAWN_Y:--1.0}"
    export JACKAL_GAZEBO_SPAWN_Z="${JACKAL_GAZEBO_SPAWN_Z:-0.15}"
    export JACKAL_GAZEBO_SPAWN_YAW="${JACKAL_GAZEBO_SPAWN_YAW:-0.0}"
    export JACKAL_MAPLESS_PLANNING="${JACKAL_MAPLESS_PLANNING:-0}"
    export JACKAL_MAP_SOURCE="${JACKAL_MAP_SOURCE:-slam_toolbox}"
    export JACKAL_MAP_TOPIC="${JACKAL_MAP_TOPIC:-/j100_kg/map}"
    export JACKAL_MAP_FRAME="${JACKAL_MAP_FRAME:-map}"
    export JACKAL_ODOM_FRAME="${JACKAL_ODOM_FRAME:-odom}"
    export JACKAL_BASE_FRAME="${JACKAL_BASE_FRAME:-base_link}"
    ;;
  *)
    export JACKAL_SIM_WORLD_PROFILE="${profile}"
    export JACKAL_GAZEBO_WORLD_NAME="${JACKAL_GAZEBO_WORLD_NAME:-${profile}}"
    ;;
esac
