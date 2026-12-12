from __future__ import annotations

import json
import math
import os
import random
import re
import shutil
import signal
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import yaml

ROBOT_STARTS = [
    {
        "id": "center_start",
        "aisle_id": "center_warehouse_aisle",
        "pose": {"x": 5.50, "y": -3.00, "z": 0.064, "yaw": 2.45},
    },
    {
        "id": "east_start",
        "aisle_id": "east_pick_aisle",
        "pose": {"x": 10.50, "y": 1.00, "z": 0.064, "yaw": -1.70},
    },
    {
        "id": "south_east_start",
        "aisle_id": "south_east_pick_aisle",
        "pose": {"x": 14.00, "y": -4.00, "z": 0.064, "yaw": 2.75},
    },
]

OBJECT_AISLES = {
    "center_warehouse_aisle": [
        {"x": 2.80, "y": -2.80, "yaw": 1.18},
        {"x": 3.05, "y": 3.00, "yaw": -1.95},
        {"x": 5.25, "y": -1.80, "yaw": 2.30},
        {"x": 6.15, "y": 1.25, "yaw": -2.55},
        {"x": 0.65, "y": -3.35, "yaw": 0.85},
    ],
    "east_pick_aisle": [
        {"x": 10.70, "y": -2.50, "yaw": 2.70},
        {"x": 13.50, "y": -4.80, "yaw": 2.85},
        {"x": 12.10, "y": -1.20, "yaw": -2.90},
        {"x": 15.00, "y": -3.35, "yaw": 2.45},
        {"x": 9.55, "y": -4.15, "yaw": 1.75},
    ],
    "northwest_pick_aisle": [
        {"x": -7.75, "y": 9.35, "yaw": 0.90},
        {"x": -7.90, "y": 9.90, "yaw": 0.90},
        {"x": -7.70, "y": 10.55, "yaw": 0.90},
        {"x": -8.05, "y": 9.25, "yaw": 0.90},
        {"x": -7.55, "y": 10.95, "yaw": 0.90},
    ],
}

OFFICE_ROBOT_STARTS = [
    {
        "id": "office_entry_start",
        "aisle_id": "office_entry_corridor",
        "pose": {"x": 1.0, "y": -1.0, "z": 0.15, "yaw": 0.0},
    },
    {
        "id": "office_south_start",
        "aisle_id": "office_south_corridor",
        "pose": {"x": 2.0, "y": -7.0, "z": 0.15, "yaw": 0.0},
    },
    {
        "id": "office_east_start",
        "aisle_id": "office_east_room",
        "pose": {"x": 10.0, "y": -5.0, "z": 0.15, "yaw": 0.0},
    },
]

OFFICE_OBJECT_AISLES = {
    "office_entry_corridor": [
        {"x": 4.0, "y": -5.0, "yaw": -1.2},
        {"x": 6.0, "y": -3.0, "yaw": -0.7},
        {"x": 8.0, "y": -2.0, "yaw": -2.1},
    ],
    "office_south_corridor": [
        {"x": 3.0, "y": -7.0, "yaw": 0.6},
        {"x": 5.0, "y": -7.0, "yaw": 2.4},
        {"x": 7.0, "y": -7.0, "yaw": 2.9},
        {"x": 9.0, "y": -7.0, "yaw": -2.8},
        {"x": 11.0, "y": -7.0, "yaw": -2.4},
    ],
    "office_east_room": [
        {"x": 8.0, "y": -5.0, "yaw": 2.9},
        {"x": 9.0, "y": -3.0, "yaw": -2.7},
        {"x": 11.0, "y": -3.0, "yaw": 2.6},
        {"x": 8.0, "y": 0.0, "yaw": 2.8},
        {"x": 10.0, "y": 0.0, "yaw": 2.2},
    ],
    "office_meeting_room": [
        {"x": 5.0, "y": -5.0, "yaw": 0.2},
        {"x": 7.0, "y": -3.0, "yaw": 1.7},
        {"x": 8.0, "y": -5.0, "yaw": -2.9},
    ],
}

OBJECT_CATALOG: list[dict[str, Any]] = [
    {
        "model_key": "red_backpack",
        "model_name": "kg_target_red_backpack",
        "label": "red backpack",
        "category": "backpack",
        "recognition": "yolo_known",
        "spawn_z": 0.01,
        "aliases": ["backpack", "red backpack"],
    },
    {
        "model_key": "black_backpack",
        "model_name": "kg_black_backpack_distractor",
        "label": "black backpack",
        "category": "backpack",
        "recognition": "scene_distractor",
        "spawn_z": 0.01,
        "aliases": ["black backpack"],
    },
    {
        "model_key": "stop_sign",
        "model_name": "kg_target_stop_sign",
        "label": "stop sign",
        "category": "stop sign",
        "recognition": "yolo_known",
        "spawn_z": 0.70,
        "aliases": ["stop sign"],
    },
    {
        "model_key": "blue_suitcase",
        "model_name": "kg_blue_suitcase",
        "label": "blue suitcase",
        "category": "suitcase",
        "recognition": "yolo_known",
        "spawn_z": 0.02,
        "aliases": ["suitcase", "blue suitcase"],
    },
    {
        "model_key": "water_bottle",
        "model_name": "kg_water_bottle",
        "label": "water bottle",
        "category": "bottle",
        "recognition": "yolo_known",
        "spawn_z": 0.32,
        "aliases": ["bottle", "water bottle"],
    },
    {
        "model_key": "white_cup",
        "model_name": "kg_white_cup",
        "label": "white cup",
        "category": "cup",
        "recognition": "yolo_known",
        "spawn_z": 0.02,
        "aliases": ["cup", "white cup", "mug"],
    },
    {
        "model_key": "potted_plant",
        "model_name": "kg_potted_plant",
        "label": "potted plant",
        "category": "potted plant",
        "recognition": "yolo_known",
        "spawn_z": 0.02,
        "aliases": ["plant", "potted plant"],
    },
    {
        "model_key": "laptop",
        "model_name": "kg_laptop",
        "label": "open laptop",
        "category": "laptop",
        "recognition": "yolo_known",
        "spawn_z": 0.05,
        "aliases": ["laptop", "open laptop"],
    },
    {
        "model_key": "yellow_hard_hat",
        "model_name": "kg_yellow_hard_hat",
        "label": "yellow hard hat",
        "category": "hard hat",
        "recognition": "vlm_open_vocab",
        "spawn_z": 0.48,
        "aliases": ["hard hat", "helmet", "yellow hard hat", "yellow helmet"],
    },
    {
        "model_key": "orange_traffic_cone",
        "model_name": "kg_orange_traffic_cone",
        "label": "orange traffic cone",
        "category": "traffic cone",
        "recognition": "vlm_open_vocab",
        "spawn_z": 0.02,
        "aliases": ["traffic cone", "orange traffic cone", "cone"],
    },
    {
        "model_key": "cardboard_box",
        "model_name": "kg_cardboard_box_distractor",
        "label": "cardboard box",
        "category": "box",
        "recognition": "scene_distractor",
        "spawn_z": 0.25,
        "aliases": ["box", "cardboard box"],
    },
]

OBJECT_SPAWN_Z_BY_KEY = {str(item["model_key"]): float(item["spawn_z"]) for item in OBJECT_CATALOG}
OBJECT_NAVIGATION_BLOCKER_FOOTPRINTS_M = {
    "red_backpack": (0.68, 0.52),
    "black_backpack": (0.68, 0.52),
    "stop_sign": (0.70, 0.70),
    "blue_suitcase": (0.76, 0.56),
    "water_bottle": (0.34, 0.34),
    "white_cup": (0.36, 0.36),
    "potted_plant": (0.46, 0.46),
    "laptop": (0.62, 0.46),
    "yellow_hard_hat": (0.42, 0.42),
    "orange_traffic_cone": (0.62, 0.62),
    "cardboard_box": (0.64, 0.64),
}

BENCHMARK_MODEL_NAMES = list(
    dict.fromkeys(
        [
            "kg_yolo_stop_sign_target",
            "kg_yolo_red_box_distractor",
            "kg_yolo_blue_cylinder_distractor",
            "kg_yolo_dark_box_distractor",
            "kg_red_backpack_benchmark",
            "kg_black_backpack_distractor",
            "kg_blue_cylinder_distractor",
            "kg_red_box_distractor",
            "kg_dark_box_distractor",
        ]
        + [item["model_name"] for item in OBJECT_CATALOG]
    )
)


def _is_benchmark_model_name(model_name: str) -> bool:
    return _benchmark_model_base_name(model_name) is not None


def _benchmark_model_base_name(model_name: str) -> str | None:
    for base_name in BENCHMARK_MODEL_NAMES:
        if model_name == base_name:
            return base_name
        suffix = model_name.removeprefix(f"{base_name}_")
        if suffix != model_name and suffix.isdigit():
            return base_name
    return None


def _benchmark_duplicate_model_names(model_names: set[str]) -> list[str]:
    by_base: dict[str, list[str]] = {}
    for model_name in model_names:
        base_name = _benchmark_model_base_name(model_name)
        if base_name is None:
            continue
        by_base.setdefault(base_name, []).append(model_name)
    duplicates: list[str] = []
    for names in by_base.values():
        if len(names) > 1 or any(name.rsplit("_", 1)[-1].isdigit() for name in names):
            duplicates.extend(sorted(names))
    return sorted(duplicates)


DEFAULT_WAREHOUSE_WORLD = Path("/opt/ros/humble/share/clearpath_gz/worlds/warehouse.sdf")
DEFAULT_WAREHOUSE_MAP = Path("/opt/ros/humble/share/clearpath_nav2_demos/maps/warehouse.yaml")
ALT_MAP_CANDIDATES = [
    {
        "name": "clearpath_warehouse",
        "map": DEFAULT_WAREHOUSE_MAP,
        "world": DEFAULT_WAREHOUSE_WORLD,
        "note": "Current baseline: warehouse aisles with the Clearpath J100 Gazebo world.",
    },
    {
        "name": "nav2_turtlebot3_world",
        "map": Path("/opt/ros/humble/share/nav2_bringup/maps/turtlebot3_world.yaml"),
        "world": None,
        "note": "Good small indoor maze map for offline planner and frontier experiments.",
    },
]

SELECTED_WORLD_FILE = Path(".jackal_kg_agent/selected_sim_world.json")
NAVIGATION_RESET_PATTERNS = [
    "bringup_clearpath_slam_nav2.sh",
    "bringup_clearpath_nav2.sh",
    "relay_cmd_vel_to_platform.py",
    "clearpath_j100_slam_nav2.launch.py",
    "clearpath_j100_nav2_warehouse.launch.py",
    "clearpath_j100_nav2_mapless.launch.py",
    "j100_kg_tf_relay",
    "async_slam_toolbox_node.*__ns:=/j100_kg",
    "nav2_controller/controller_server.*__ns:=/j100_kg",
    "nav2_smoother/smoother_server.*__ns:=/j100_kg",
    "nav2_planner/planner_server.*__ns:=/j100_kg",
    "nav2_behaviors/behavior_server.*__ns:=/j100_kg",
    "nav2_bt_navigator/bt_navigator.*__ns:=/j100_kg",
    "nav2_waypoint_follower/waypoint_follower.*__ns:=/j100_kg",
    "nav2_velocity_smoother/velocity_smoother.*__ns:=/j100_kg",
    "nav2_lifecycle_manager/lifecycle_manager.*__ns:=/j100_kg",
    "nav2_map_server/map_server.*__ns:=/j100_kg",
    "nav2_amcl/amcl.*__ns:=/j100_kg",
]
RTABMAP_RESET_PATTERNS = [
    "bringup_rtabmap_3d.sh",
    "clearpath_j100_rtabmap.launch.py",
    "rtabmap_launch",
    "rtabmap_slam/rtabmap",
    "rtabmap_util/point_cloud_xyzrgb",
    "rtabmap_util/rgbd_sync",
    "rtabmap_sync/rgbd_sync",
]


class GazeboSimInspector:
    def __init__(self, repo_root: Path) -> None:
        self.repo_root = repo_root
        self._status_cache: dict[str, Any] | None = None
        self._status_cache_until_s = 0.0
        self._status_lock = threading.Lock()

    def status(self) -> dict[str, Any]:
        now = time.monotonic()
        if self._status_cache is not None and now < self._status_cache_until_s:
            return dict(self._status_cache)
        with self._status_lock:
            now = time.monotonic()
            if self._status_cache is not None and now < self._status_cache_until_s:
                return dict(self._status_cache)
            status = self._build_status()
            self._status_cache = status
            self._status_cache_until_s = time.monotonic() + float(
                os.getenv("JACKAL_GAZEBO_STATUS_CACHE_S", "20.0")
            )
            return dict(status)

    def _build_status(self) -> dict[str, Any]:
        ign_path = shutil.which("ign")
        ros2_path = shutil.which("ros2")
        fast_status = _env_flag("JACKAL_FAST_GAZEBO_STATUS", default=True)
        ros_prefix = Path("/opt/ros/humble")
        gazebo_version = (
            None
            if fast_status
            else self._run(["ign", "gazebo", "--versions"])
            if ign_path
            else None
        )
        ros_gz_sim = (
            str(ros_prefix)
            if fast_status and (ros_prefix / "share" / "ros_gz_sim").exists()
            else self._run(["ros2", "pkg", "prefix", "ros_gz_sim"])
            if ros2_path
            else None
        )
        ros_gz_bridge = (
            str(ros_prefix)
            if fast_status and (ros_prefix / "share" / "ros_gz_bridge").exists()
            else self._run(["ros2", "pkg", "prefix", "ros_gz_bridge"])
            if ros2_path
            else None
        )
        clearpath_gz = (
            str(ros_prefix)
            if fast_status and DEFAULT_WAREHOUSE_WORLD.exists()
            else self._run(["ros2", "pkg", "prefix", "clearpath_gz"])
            if ros2_path
            else None
        )
        clearpath_description = (
            str(ros_prefix)
            if fast_status and (ros_prefix / "share" / "clearpath_platform_description").exists()
            else self._run(["ros2", "pkg", "prefix", "clearpath_platform_description"])
            if ros2_path
            else None
        )
        selected_profile_id = self.selected_world_profile_id()
        world_profile = self.world_profile(
            os.getenv("JACKAL_SIM_WORLD_PROFILE", selected_profile_id)
        )
        world_path = Path(os.getenv("JACKAL_GAZEBO_WORLD_PATH", str(world_profile["world"])))
        world_name = os.getenv("JACKAL_GAZEBO_WORLD_NAME", str(world_profile["world_name"]))
        active_map = Path(
            os.getenv("JACKAL_NAV2_MAP", str(world_profile.get("map") or DEFAULT_WAREHOUSE_MAP))
        )
        mapless_planning = _env_flag("JACKAL_MAPLESS_PLANNING", default=False)
        default_map_topic = "/j100_kg/map" if world_profile["id"] == "husarion_office" else ""
        configured_map_topic = os.getenv("JACKAL_MAP_TOPIC", default_map_topic).strip()
        default_map_source = (
            "mapless_lidar"
            if mapless_planning
            else "slam_toolbox"
            if world_profile["id"] == "husarion_office"
            else "prebuilt_map"
        )
        map_source = os.getenv(
            "JACKAL_MAP_SOURCE",
            default_map_source,
        ).strip()
        live_slam_map = (
            not mapless_planning
            and configured_map_topic
            and map_source in {"slam", "slam_toolbox", "live_slam", "occupancy_grid"}
        )
        use_nav2 = _env_flag("JACKAL_USE_NAV2", default=True)
        map_metadata = (
            None if mapless_planning or live_slam_map else self._read_map_metadata(active_map)
        )
        planning_mode = (
            "mapless_vlm_lidar"
            if mapless_planning
            else "slam_frontier"
            if live_slam_map
            else "prebuilt_map_frontier"
        )
        return {
            "available": bool(
                ign_path and ros_gz_sim and ros_gz_bridge and clearpath_gz and clearpath_description
            ),
            "ign_path": ign_path,
            "ros2_path": ros2_path,
            "gazebo_version": gazebo_version,
            "ros_gz_sim": ros_gz_sim,
            "ros_gz_bridge": ros_gz_bridge,
            "clearpath_gz": clearpath_gz,
            "clearpath_description": clearpath_description,
            "world": str(world_path),
            "world_name": world_name,
            "world_profile": world_profile["id"],
            "world_label": world_profile["label"],
            "selected_world_profile": selected_profile_id,
            "selection_restart_required": selected_profile_id != world_profile["id"],
            "model": "Generated Clearpath J100 from clearpath/robot.yaml",
            "robot_yaml": str(self.repo_root / "clearpath" / "robot.yaml"),
            "map": None if mapless_planning or live_slam_map else str(active_map),
            "map_image_url": None if mapless_planning or live_slam_map else "/sim/map/current.pgm",
            "map_metadata": map_metadata,
            "map_source": map_source,
            "map_topic": configured_map_topic or None,
            "planning_mode": planning_mode,
            "mapless_planning": mapless_planning,
            "navigation_mode": (
                "nav2_local_waypoints"
                if mapless_planning and use_nav2
                else "nav2_slam_frontiers"
                if live_slam_map and use_nav2
                else "local_velocity_waypoints"
                if not use_nav2
                else "nav2"
            ),
            "available_maps": self.available_maps(),
            "available_worlds": self.available_worlds(),
            "cmd_vel_topic": os.getenv(
                "JACKAL_CMD_VEL_TOPIC",
                "/j100_kg/platform/cmd_vel_unstamped",
            ),
            "odom_topics": ["/j100_kg/platform/odom", "/j100_kg/platform/odom/filtered"],
            "camera_topic": "/j100_kg/sensors/camera_0/color/compressed",
            "scan_topic": "/j100_kg/sensors/lidar2d_0/scan",
            "bringup_command": "./scripts/bringup_clearpath_gazebo.sh",
            "nav2_command": (
                "./scripts/bringup_clearpath_slam_nav2.sh"
                if live_slam_map
                else "./scripts/bringup_clearpath_nav2.sh"
            ),
            "backend_command": (
                "./scripts/bringup_backend_gazebo_slam.sh"
                if live_slam_map
                else "./scripts/bringup_backend_gazebo.sh"
            ),
            "backend_profile": "gazebo",
            "note": (
                "This profile uses Clearpath's generated J100 robot inside the Husarion office "
                "Gazebo world. Planning should use SLAM Toolbox live occupancy frontiers because "
                "no prebuilt Nav2 map is bundled for this office world."
                if world_profile["id"] == "husarion_office"
                else "This profile uses Clearpath's generated J100 robot and the Clearpath warehouse "
                "Gazebo world. Planning uses live LiDAR scan viewpoints plus bounded VLM advice; "
                "short waypoint execution is delegated to Nav2 rolling odom costmaps when enabled."
                if mapless_planning
                else "This profile uses Clearpath's generated J100 robot, the Clearpath warehouse "
                "Gazebo world, SLAM Toolbox to publish a live occupancy grid, and Nav2 for "
                "path-cost checks plus selected frontier execution."
                if live_slam_map
                else "This profile uses Clearpath's generated J100 robot, the Clearpath warehouse "
                "Gazebo world, and the matching Nav2 warehouse occupancy map."
            ),
        }

    def current_map_image_path(self) -> Path | None:
        if _env_flag("JACKAL_MAPLESS_PLANNING", default=False):
            return None
        map_source = os.getenv("JACKAL_MAP_SOURCE", "").strip()
        if map_source in {"slam", "slam_toolbox", "live_slam", "occupancy_grid"}:
            return None
        active_map = Path(os.getenv("JACKAL_NAV2_MAP", str(DEFAULT_WAREHOUSE_MAP)))
        metadata = self._read_map_metadata(active_map)
        if not metadata or not metadata.get("image"):
            return None
        image = Path(str(metadata["image"]))
        return image if image.exists() else None

    def available_maps(self) -> list[dict[str, Any]]:
        maps: list[dict[str, Any]] = []
        for candidate in ALT_MAP_CANDIDATES:
            map_path = candidate["map"]
            metadata = self._read_map_metadata(map_path)
            maps.append(
                {
                    "name": candidate["name"],
                    "map": str(map_path),
                    "world": str(candidate["world"]) if candidate["world"] else None,
                    "installed": map_path.exists(),
                    "metadata": metadata,
                    "note": candidate["note"],
                }
            )
        return maps

    def available_worlds(self) -> list[dict[str, Any]]:
        return [self.world_profile_public(profile["id"]) for profile in self._world_profiles()]

    def selected_world_profile_id(self) -> str:
        configured = os.getenv("JACKAL_SIM_WORLD_PROFILE", "").strip()
        if configured:
            return self._normalize_world_profile_id(configured)
        selected_path = self.repo_root / SELECTED_WORLD_FILE
        if selected_path.exists():
            try:
                data = json.loads(selected_path.read_text(encoding="utf-8"))
                return self._normalize_world_profile_id(str(data.get("profile_id", "")))
            except (OSError, json.JSONDecodeError):
                pass
        return "clearpath_warehouse"

    def select_world_profile(self, profile_id: str) -> dict[str, Any]:
        profile = self.world_profile(profile_id)
        selected_path = self.repo_root / SELECTED_WORLD_FILE
        selected_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "profile_id": profile["id"],
            "selected_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "world_name": profile["world_name"],
            "world": str(profile["world"]),
            "map": str(profile["map"]) if profile.get("map") else None,
            "restart_required": True,
        }
        selected_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        self._status_cache = None
        return {"selected": payload, "profile": self.world_profile_public(profile["id"])}

    def world_profile_public(self, profile_id: str) -> dict[str, Any]:
        profile = self.world_profile(profile_id)
        world_path = Path(str(profile["world"]))
        map_path = profile.get("map")
        return {
            "id": profile["id"],
            "label": profile["label"],
            "world_name": profile["world_name"],
            "world": str(world_path),
            "map": str(map_path) if map_path else None,
            "installed": world_path.exists(),
            "kind": profile["kind"],
            "source": profile.get("source"),
            "license": profile.get("license"),
            "note": profile["note"],
            "requires_restart": True,
        }

    def world_profile(self, profile_id: str | None) -> dict[str, Any]:
        normalized = self._normalize_world_profile_id(profile_id or "")
        for profile in self._world_profiles():
            if profile["id"] == normalized:
                return profile
        raise ValueError(f"Unknown simulation world profile: {profile_id}")

    def _world_profiles(self) -> list[dict[str, Any]]:
        return [
            {
                "id": "clearpath_warehouse",
                "label": "Clearpath warehouse",
                "kind": "warehouse",
                "world_name": "warehouse",
                "world": DEFAULT_WAREHOUSE_WORLD,
                "map": DEFAULT_WAREHOUSE_MAP,
                "note": "Large Clearpath warehouse baseline with aisles and a matching installed Nav2 map.",
            },
            {
                "id": "husarion_office",
                "label": "Husarion office",
                "kind": "office",
                "world_name": "husarion_office",
                "world": self.repo_root
                / "third_party"
                / "husarion_gz_worlds"
                / "worlds"
                / "husarion_office.sdf",
                "map": None,
                "source": "https://github.com/husarion/husarion_gz_worlds",
                "license": "Apache-2.0",
                "note": "Smaller office-style Gazebo world; use live SLAM/frontiers because no prebuilt map is bundled.",
            },
        ]

    def _normalize_world_profile_id(self, profile_id: str) -> str:
        value = profile_id.strip().lower().replace("-", "_")
        aliases = {
            "": "clearpath_warehouse",
            "warehouse": "clearpath_warehouse",
            "clearpath": "clearpath_warehouse",
            "clearpath_warehouse": "clearpath_warehouse",
            "office": "husarion_office",
            "husarion": "husarion_office",
            "husarion_office": "husarion_office",
        }
        return aliases.get(value, value)

    def reset_object_find_scene(
        self,
        *,
        seed: int | None = None,
        target_label: str = "stop sign",
        min_robot_target_distance_m: float | None = None,
    ) -> dict[str, Any]:
        """Reset Gazebo into a far cross-aisle object-find scenario."""

        scenario_seed = seed if seed is not None else random.SystemRandom().randrange(1_000_000_000)
        rng = random.Random(scenario_seed)
        min_distance = float(
            min_robot_target_distance_m
            if min_robot_target_distance_m is not None
            else os.getenv("JACKAL_SCENARIO_MIN_ROBOT_TARGET_DISTANCE_M", "6.0")
        )
        world_profile = self.world_profile(
            os.getenv("JACKAL_SIM_WORLD_PROFILE", self.selected_world_profile_id())
        )
        robot_starts, object_aisles = _scenario_layout_for_world(world_profile["id"])
        scenario = build_cross_aisle_scenario(
            rng=rng,
            target_label=target_label,
            min_robot_target_distance_m=min_distance,
            robot_starts=robot_starts,
            object_aisles=object_aisles,
            world_profile_id=world_profile["id"],
            world_name=str(world_profile["world_name"]),
        )
        scenario["seed"] = scenario_seed
        if self.status().get("available"):
            self._apply_gazebo_scenario(scenario)
        reports = self.repo_root / "experiments" / "object_find" / "reports"
        reports.mkdir(parents=True, exist_ok=True)
        (reports / "latest_reset_scenario.json").write_text(
            json.dumps(scenario, indent=2),
            encoding="utf-8",
        )
        return scenario

    def restart_navigation_stack(self, *, reason: str = "scenario_reset") -> dict[str, Any]:
        stopped = self.stop_navigation_stack(reason=reason)
        started = self.start_navigation_stack(reason=reason)
        return {**started, "stopped": stopped}

    def start_navigation_stack(self, *, reason: str = "scenario_reset") -> dict[str, Any]:
        run_id = time.strftime("%Y%m%d_%H%M%S", time.localtime())
        log_dir = self.repo_root / "logs" / "navigation_reset" / run_id
        log_dir.mkdir(parents=True, exist_ok=True)
        log_path = log_dir / "slam_nav2.log"
        command = self._navigation_restart_command()
        env = os.environ.copy()
        env.setdefault("JACKAL_MAPLESS_PLANNING", os.getenv("JACKAL_MAPLESS_PLANNING", "0"))
        env.setdefault("JACKAL_MAP_SOURCE", os.getenv("JACKAL_MAP_SOURCE", "slam_toolbox"))
        env.setdefault("JACKAL_MAP_TOPIC", os.getenv("JACKAL_MAP_TOPIC", "/j100_kg/map"))
        env.setdefault("JACKAL_RESET_REASON", reason)
        with log_path.open("ab") as log_file:
            process = subprocess.Popen(
                ["bash", "-lc", f"exec {command}"],
                cwd=self.repo_root,
                env=env,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        (log_dir / "slam_nav2.pid").write_text(str(process.pid), encoding="utf-8")
        self._status_cache = None
        return {
            "enabled": True,
            "reason": reason,
            "started": True,
            "pid": process.pid,
            "command": command,
            "log": str(log_path),
        }

    def start_3d_mapping_stack(self, *, reason: str = "scenario_reset") -> dict[str, Any]:
        run_id = time.strftime("%Y%m%d_%H%M%S", time.localtime())
        log_dir = self.repo_root / "logs" / "rtabmap_reset" / run_id
        log_dir.mkdir(parents=True, exist_ok=True)
        log_path = log_dir / "rtabmap_3d.log"
        env = os.environ.copy()
        env.setdefault("JACKAL_RESET_REASON", reason)
        env.setdefault(
            "JACKAL_RTABMAP_CLEAR_DB_ON_START", os.getenv("JACKAL_RTABMAP_CLEAR_DB_ON_START", "1")
        )
        env.setdefault("JACKAL_RTABMAP_MAX_DB_MB", os.getenv("JACKAL_RTABMAP_MAX_DB_MB", "2048"))
        env.setdefault(
            "JACKAL_RTABMAP_WATCH_INTERVAL_S", os.getenv("JACKAL_RTABMAP_WATCH_INTERVAL_S", "15")
        )
        env.setdefault(
            "JACKAL_RTABMAP_RESTART_ON_DB_LIMIT",
            os.getenv("JACKAL_RTABMAP_RESTART_ON_DB_LIMIT", "1"),
        )
        database_path = Path(os.getenv("JACKAL_RTABMAP_DB", "/tmp/jackal_kg_rtabmap.db"))
        if os.getenv("JACKAL_RTABMAP_CLEAR_DB_ON_RESET", "1").strip().lower() in {
            "1",
            "true",
            "yes",
            "on",
        }:
            for suffix in ("", "-journal", "-shm", "-wal"):
                Path(f"{database_path}{suffix}").unlink(missing_ok=True)
        with log_path.open("ab") as log_file:
            process = subprocess.Popen(
                ["bash", "-lc", "exec ./scripts/bringup_rtabmap_3d.sh"],
                cwd=self.repo_root,
                env=env,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        (log_dir / "rtabmap_3d.pid").write_text(str(process.pid), encoding="utf-8")
        self._status_cache = None
        return {
            "enabled": True,
            "reason": reason,
            "started": True,
            "pid": process.pid,
            "command": "./scripts/bringup_rtabmap_3d.sh",
            "log": str(log_path),
            "database": str(database_path),
        }

    def stop_navigation_stack(self, *, reason: str = "scenario_reset") -> dict[str, Any]:
        _ = reason
        stopped_patterns: list[str] = []
        for signal_name in ("TERM", "KILL"):
            for pattern in NAVIGATION_RESET_PATTERNS:
                kill_pattern = _self_avoiding_pkill_pattern(pattern)
                result = self._run_shell(
                    f"pkill -{signal_name} -f {_shell_quote(kill_pattern)}",
                    timeout_s=2.0,
                    check=False,
                )
                if result.returncode == 0 and pattern not in stopped_patterns:
                    stopped_patterns.append(pattern)
            if signal_name == "TERM":
                time.sleep(float(os.getenv("JACKAL_NAVIGATION_RESET_TERM_WAIT_S", "2.0")))
        if _env_flag("JACKAL_NAVIGATION_RESET_RESTART_ROS_DAEMON", default=False):
            self._run_shell("ros2 daemon stop >/dev/null 2>&1 || true", timeout_s=4.0, check=False)
        return {"patterns": stopped_patterns, "count": len(stopped_patterns)}

    def stop_3d_mapping_stack(self, *, reason: str = "scenario_reset") -> dict[str, Any]:
        _ = reason
        stopped_patterns: list[str] = []
        for signal_name in ("TERM", "KILL"):
            for pattern in RTABMAP_RESET_PATTERNS:
                kill_pattern = _self_avoiding_pkill_pattern(pattern)
                result = self._run_shell(
                    f"pkill -{signal_name} -f {_shell_quote(kill_pattern)}",
                    timeout_s=2.0,
                    check=False,
                )
                if result.returncode == 0 and pattern not in stopped_patterns:
                    stopped_patterns.append(pattern)
            if signal_name == "TERM":
                time.sleep(float(os.getenv("JACKAL_RTABMAP_RESET_TERM_WAIT_S", "1.5")))
        return {"patterns": stopped_patterns, "count": len(stopped_patterns)}

    def _navigation_restart_command(self) -> str:
        mapless_planning = _env_flag("JACKAL_MAPLESS_PLANNING", default=False)
        map_source = os.getenv("JACKAL_MAP_SOURCE", "slam_toolbox").strip()
        if mapless_planning or map_source == "prebuilt_map":
            return "./scripts/bringup_clearpath_nav2.sh"
        return "./scripts/bringup_clearpath_slam_nav2.sh"

    def _run(self, command: list[str]) -> str | None:
        try:
            result = subprocess.run(
                command,
                check=True,
                capture_output=True,
                text=True,
                timeout=float(os.getenv("JACKAL_GAZEBO_STATUS_CMD_TIMEOUT_S", "0.8")),
            )
        except (OSError, subprocess.SubprocessError):
            return None
        return result.stdout.strip()

    def _apply_gazebo_scenario(self, scenario: dict[str, Any]) -> None:
        world = os.getenv("JACKAL_GAZEBO_WORLD_NAME", "warehouse")
        robot_model = os.getenv("JACKAL_GAZEBO_ROBOT_MODEL", "j100_kg/robot")
        ros_ns = os.getenv("JACKAL_ROS_NAMESPACE", "/j100_kg")
        robot_pose = scenario["robot_spawn"]["pose"]
        os.environ["JACKAL_INITIALPOSE_X"] = str(robot_pose["x"])
        os.environ["JACKAL_INITIALPOSE_Y"] = str(robot_pose["y"])
        os.environ["JACKAL_INITIALPOSE_YAW"] = str(robot_pose["yaw"])
        qz, qw = _yaw_to_q(robot_pose["yaw"])
        if _env_flag("JACKAL_GAZEBO_VERIFY_ROBOT_RESET_POSE", default=True):
            self._set_robot_pose_with_verification(world, robot_model, robot_pose)
        else:
            self._set_gazebo_model_pose(world, robot_model, robot_pose, qz=qz, qw=qw)
        self._run_ros_command(
            [
                "ros2",
                "topic",
                "pub",
                "--once",
                f"{ros_ns}/cmd_vel",
                "geometry_msgs/msg/Twist",
                "{}",
            ],
            timeout_s=3,
            check=False,
        )
        self._run_ros_command(
            [
                "ros2",
                "topic",
                "pub",
                "--once",
                f"{ros_ns}/initialpose",
                "geometry_msgs/msg/PoseWithCovarianceStamped",
                (
                    "{header: {frame_id: map}, pose: {pose: {position: "
                    f"{{x: {robot_pose['x']}, y: {robot_pose['y']}, z: 0.0}}, "
                    f"orientation: {{z: {qz}, w: {qw}}}}}}}"
                ),
            ],
            timeout_s=3,
            check=False,
        )
        reset_workers = max(1, int(os.getenv("JACKAL_GAZEBO_RESET_WORKERS", "4")))
        verify_by_model_list = not _env_flag(
            "JACKAL_GAZEBO_SKIP_MODEL_LIST_VERIFICATION",
            default=False,
        )
        if verify_by_model_list:
            self._remove_benchmark_models(world, reset_workers=reset_workers)
        else:
            self._remove_expected_benchmark_models(
                world,
                scenario["objects"],
                reset_workers=reset_workers,
            )
        model_cache = self.repo_root / ".jackal_kg_agent" / "gazebo_models" / "reset_scene"
        shutil.rmtree(model_cache, ignore_errors=True)
        model_cache.mkdir(parents=True, exist_ok=True)
        models = _write_benchmark_models(model_cache, self.repo_root)

        def create_item(item: dict[str, Any]) -> subprocess.CompletedProcess[str]:
            pose = item["pose"]
            if os.getenv("JACKAL_GAZEBO_SPAWN_METHOD", "ign_service") == "ros_gz_sim":
                result = self._run_ros_command(
                    [
                        "ros2",
                        "run",
                        "ros_gz_sim",
                        "create",
                        "-world",
                        world,
                        "-file",
                        str(models[item["model_key"]]),
                        "-name",
                        item["model_name"],
                        "-allow_renaming",
                        "false",
                        "-x",
                        str(pose["x"]),
                        "-y",
                        str(pose["y"]),
                        "-z",
                        str(pose["z"]),
                        "-Y",
                        str(pose["yaw"]),
                    ],
                    timeout_s=float(os.getenv("JACKAL_GAZEBO_CREATE_TIMEOUT_S", "5")),
                    check=False,
                )
            else:
                qz, qw = _yaw_to_q(float(pose["yaw"]))
                result = self._run_ros_command(
                    [
                        "ign",
                        "service",
                        "-s",
                        f"/world/{world}/create",
                        "--reqtype",
                        "ignition.msgs.EntityFactory",
                        "--reptype",
                        "ignition.msgs.Boolean",
                        "--timeout",
                        str(
                            int(
                                float(os.getenv("JACKAL_GAZEBO_CREATE_SERVICE_TIMEOUT_S", "1.5"))
                                * 1000
                            )
                        ),
                        "--req",
                        (
                            f'sdf_filename: "{models[item["model_key"]]}" '
                            f'name: "{item["model_name"]}" '
                            "allow_renaming: false "
                            f"pose {{ position {{ x: {pose['x']} y: {pose['y']} z: {pose['z']} }} "
                            f"orientation {{ z: {qz} w: {qw} }} }}"
                        ),
                    ],
                    timeout_s=float(os.getenv("JACKAL_GAZEBO_CREATE_TIMEOUT_S", "3")),
                    check=False,
                )
            if verify_by_model_list:
                self._wait_for_model_name(
                    world,
                    item["model_name"],
                    timeout_s=float(os.getenv("JACKAL_GAZEBO_CREATE_SETTLE_TIMEOUT_S", "2.0")),
                )
            return result

        with ThreadPoolExecutor(max_workers=reset_workers) as executor:
            list(executor.map(create_item, scenario["objects"]))
        if verify_by_model_list:
            self._verify_scenario_models(world, scenario["objects"], create_item)

    def _set_robot_pose_with_verification(
        self,
        world: str,
        robot_model: str,
        robot_pose: dict[str, Any],
    ) -> None:
        qz, qw = _yaw_to_q(robot_pose["yaw"])
        attempts = max(1, int(os.getenv("JACKAL_GAZEBO_ROBOT_POSE_SET_ATTEMPTS", "5")))
        tolerance_m = float(os.getenv("JACKAL_GAZEBO_ROBOT_POSE_TOLERANCE_M", "0.2"))
        settle_s = max(0.0, float(os.getenv("JACKAL_GAZEBO_ROBOT_POSE_SETTLE_S", "0.35")))
        last_pose: tuple[float, float, float] | None = None
        last_set_pose_ok = False
        for attempt in range(attempts):
            result = self._set_gazebo_model_pose(world, robot_model, robot_pose, qz=qz, qw=qw)
            last_set_pose_ok = result.returncode == 0 and "data: true" in result.stdout
            if settle_s > 0:
                time.sleep(settle_s)
            last_pose = self._gazebo_model_pose_xyz(robot_model)
            if last_pose is None:
                continue
            error_m = math.hypot(
                last_pose[0] - float(robot_pose["x"]),
                last_pose[1] - float(robot_pose["y"]),
            )
            if error_m <= tolerance_m:
                return
            if attempt < attempts - 1:
                time.sleep(settle_s)
        if (
            last_pose is None
            and last_set_pose_ok
            and _env_flag("JACKAL_GAZEBO_ACCEPT_SET_POSE_SERVICE_TRUE", default=True)
        ):
            return
        if _env_flag("JACKAL_GAZEBO_REQUIRE_ROBOT_RESET_POSE", default=True):
            raise RuntimeError(
                "Gazebo scenario reset could not place robot at requested pose "
                f"({robot_pose['x']:.3f}, {robot_pose['y']:.3f}); "
                f"last observed pose was {last_pose}."
            )

    def _set_gazebo_model_pose(
        self,
        world: str,
        robot_model: str,
        robot_pose: dict[str, Any],
        *,
        qz: float,
        qw: float,
    ) -> subprocess.CompletedProcess[str]:
        return self._run_ros_command(
            [
                "ign",
                "service",
                "-s",
                f"/world/{world}/set_pose",
                "--reqtype",
                "ignition.msgs.Pose",
                "--reptype",
                "ignition.msgs.Boolean",
                "--timeout",
                str(
                    int(float(os.getenv("JACKAL_GAZEBO_SET_POSE_SERVICE_TIMEOUT_S", "2.0")) * 1000)
                ),
                "--req",
                (
                    f'name: "{robot_model}" '
                    f"position {{ x: {robot_pose['x']} y: {robot_pose['y']} z: {robot_pose['z']} }} "
                    f"orientation {{ z: {qz} w: {qw} }}"
                ),
            ],
            timeout_s=float(os.getenv("JACKAL_GAZEBO_SET_POSE_TIMEOUT_S", "3.0")),
            check=False,
        )

    def _gazebo_model_pose_xyz(self, model_name: str) -> tuple[float, float, float] | None:
        result = self._run_ros_command(
            ["ign", "model", "-m", model_name, "-p", "--force-version", "6"],
            timeout_s=float(os.getenv("JACKAL_GAZEBO_MODEL_POSE_TIMEOUT_S", "6.0")),
            check=False,
        )
        if result.returncode != 0:
            return None
        lines = result.stdout.splitlines()
        for index, line in enumerate(lines):
            if "Pose [" not in line or index + 1 >= len(lines):
                continue
            match = re.search(r"\[([^\]]+)\]", lines[index + 1])
            if not match:
                continue
            values = [float(item) for item in match.group(1).split()[:3]]
            if len(values) == 3:
                return (values[0], values[1], values[2])
        return None

    def _remove_benchmark_models(self, world: str, *, reset_workers: int) -> None:
        attempts = max(1, int(os.getenv("JACKAL_GAZEBO_REMOVE_VERIFY_ATTEMPTS", "5")))
        delay_s = max(0.0, float(os.getenv("JACKAL_GAZEBO_REMOVE_RETRY_DELAY_S", "0.4")))
        remaining: list[str] = []
        for attempt in range(attempts):
            names = self._gazebo_model_names(world)
            remaining = sorted(
                model_name for model_name in names if _is_benchmark_model_name(model_name)
            )
            if not remaining:
                return
            with ThreadPoolExecutor(max_workers=reset_workers) as executor:
                list(
                    executor.map(
                        lambda model_name: self._remove_model(world, model_name),
                        remaining,
                    )
                )
            if attempt < attempts - 1 and delay_s > 0:
                time.sleep(delay_s)
        if _env_flag("JACKAL_GAZEBO_REQUIRE_CLEAN_RESET", default=True):
            raise RuntimeError(
                "Gazebo scenario reset could not remove stale benchmark models: "
                + ", ".join(remaining)
            )

    def _remove_expected_benchmark_models(
        self,
        world: str,
        objects: list[dict[str, Any]],
        *,
        reset_workers: int,
    ) -> None:
        """Best-effort clean reset when model-list verification is disabled.

        Some fast benchmark runs skip `ign model --list` because it can block on a
        busy Gazebo process. We still have to remove every known benchmark model
        name, not only the next scenario's objects; otherwise a previous target
        can remain in the world as stale geometry and block navigation.
        """

        names = sorted(set(BENCHMARK_MODEL_NAMES) | {str(item["model_name"]) for item in objects})
        if not names:
            return
        attempts = max(1, int(os.getenv("JACKAL_GAZEBO_REMOVE_DIRECT_ATTEMPTS", "2")))
        delay_s = max(0.0, float(os.getenv("JACKAL_GAZEBO_REMOVE_RETRY_DELAY_S", "0.4")))
        for attempt in range(attempts):
            with ThreadPoolExecutor(max_workers=max(1, reset_workers)) as executor:
                list(executor.map(lambda model_name: self._remove_model(world, model_name), names))
            if attempt < attempts - 1 and delay_s > 0:
                time.sleep(delay_s)
        settle_s = max(0.0, float(os.getenv("JACKAL_GAZEBO_REMOVE_SETTLE_S", "0.25")))
        if settle_s > 0:
            time.sleep(settle_s)

    def _verify_scenario_models(
        self,
        world: str,
        objects: list[dict[str, Any]],
        create_item,
    ) -> None:
        attempts = max(1, int(os.getenv("JACKAL_GAZEBO_CREATE_VERIFY_ATTEMPTS", "3")))
        retry_delay_s = max(0.0, float(os.getenv("JACKAL_GAZEBO_CREATE_RETRY_DELAY_S", "0.6")))
        missing: list[dict[str, Any]] = []
        for attempt in range(attempts):
            if attempt > 0 and retry_delay_s > 0:
                time.sleep(retry_delay_s)
            names = self._gazebo_model_names(world)
            duplicates = _benchmark_duplicate_model_names(names)
            missing = [item for item in objects if item["model_name"] not in names]
            if not missing and not duplicates:
                return
            if duplicates:
                self._remove_benchmark_models(
                    world,
                    reset_workers=max(1, int(os.getenv("JACKAL_GAZEBO_RESET_WORKERS", "4"))),
                )
                for item in objects:
                    create_item(item)
                continue
            for item in missing:
                create_item(item)
        if _env_flag("JACKAL_GAZEBO_REQUIRE_SCENARIO_OBJECTS", default=True):
            missing_names = ", ".join(item["model_name"] for item in missing)
            names = self._gazebo_model_names(world)
            duplicates = _benchmark_duplicate_model_names(names)
            duplicate_text = (
                f"; duplicate benchmark models still present: {', '.join(duplicates)}"
                if duplicates
                else ""
            )
            raise RuntimeError(
                f"Gazebo scenario reset did not spawn required models: {missing_names}"
                f"{duplicate_text}"
            )

    def _gazebo_model_names(self, world: str) -> set[str]:
        _ = world
        timeout_s = float(os.getenv("JACKAL_GAZEBO_MODEL_LIST_TIMEOUT_S", "12"))
        result = self._run_ros_command(
            ["ign", "model", "--list", "--force-version", "6"],
            timeout_s=timeout_s,
            check=False,
        )
        if result.returncode == 124:
            result = self._run_ros_command(
                ["ign", "model", "--list", "--force-version", "6"],
                timeout_s=max(timeout_s * 2.0, timeout_s + 8.0),
                check=False,
            )
        if result.returncode == 124:
            raise RuntimeError("Gazebo model list timed out; refusing to treat the scene as clean.")
        names: set[str] = set()
        for line in result.stdout.splitlines():
            text = line.strip()
            if text.startswith("- "):
                names.add(text.removeprefix("- ").strip())
        return names

    def _wait_for_model_name(self, world: str, model_name: str, *, timeout_s: float) -> bool:
        deadline = time.monotonic() + max(0.0, timeout_s)
        while time.monotonic() < deadline:
            if model_name in self._gazebo_model_names(world):
                return True
            time.sleep(0.2)
        return model_name in self._gazebo_model_names(world)

    def _remove_model(self, world: str, model_name: str) -> None:
        self._run_ros_command(
            [
                "ign",
                "service",
                "-s",
                f"/world/{world}/remove",
                "--reqtype",
                "ignition.msgs.Entity",
                "--reptype",
                "ignition.msgs.Boolean",
                "--timeout",
                "1000",
                "--req",
                f'name: "{model_name}" type: MODEL',
            ],
            timeout_s=float(os.getenv("JACKAL_GAZEBO_REMOVE_TIMEOUT_S", "1.5")),
            check=False,
        )

    def _run_ros_command(
        self,
        command: list[str],
        *,
        timeout_s: float = 5.0,
        check: bool = True,
    ) -> subprocess.CompletedProcess[str]:
        script = " ".join(_shell_quote(part) for part in command)
        if Path("/opt/ros/humble/setup.bash").exists():
            script = f"source /opt/ros/humble/setup.bash; {script}"
        return self._run_bash_command(
            script,
            args=command,
            timeout_s=timeout_s,
            check=check,
        )

    def _run_shell(
        self,
        script: str,
        *,
        timeout_s: float = 5.0,
        check: bool = True,
    ) -> subprocess.CompletedProcess[str]:
        if Path("/opt/ros/humble/setup.bash").exists():
            script = f"source /opt/ros/humble/setup.bash; {script}"
        return self._run_bash_command(
            script,
            args=["bash", "-lc", script],
            timeout_s=timeout_s,
            check=check,
            cwd=self.repo_root,
        )

    def _run_bash_command(
        self,
        script: str,
        *,
        args: list[str],
        timeout_s: float,
        check: bool,
        cwd: Path | None = None,
    ) -> subprocess.CompletedProcess[str]:
        process = subprocess.Popen(
            ["bash", "-lc", script],
            cwd=str(cwd) if cwd else None,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        try:
            stdout, stderr = process.communicate(timeout=timeout_s)
        except subprocess.TimeoutExpired as exc:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            stdout, stderr = process.communicate()
            completed = subprocess.CompletedProcess(args, 124, stdout, stderr or "timed out")
            if check:
                raise subprocess.TimeoutExpired(
                    args, timeout_s, output=stdout, stderr=stderr
                ) from exc
            return completed
        completed = subprocess.CompletedProcess(args, process.returncode, stdout, stderr)
        if check and completed.returncode != 0:
            raise subprocess.CalledProcessError(
                completed.returncode,
                args,
                output=stdout,
                stderr=stderr,
            )
        return completed

    def _read_map_metadata(self, map_yaml: Path) -> dict[str, Any] | None:
        if not map_yaml.exists():
            return None
        try:
            metadata = yaml.safe_load(map_yaml.read_text())
        except (OSError, yaml.YAMLError):
            return None
        image_path = map_yaml.parent / metadata["image"]
        width, height = self._pgm_size(image_path)
        return {
            "image": str(image_path),
            "resolution": float(metadata["resolution"]),
            "origin": metadata["origin"],
            "width": width,
            "height": height,
            "occupied_thresh": float(metadata.get("occupied_thresh", 0.65)),
            "free_thresh": float(metadata.get("free_thresh", 0.1)),
        }

    def _pgm_size(self, path: Path) -> tuple[int | None, int | None]:
        try:
            with path.open("rb") as handle:
                magic = handle.readline().strip()
                if magic != b"P5":
                    return None, None
                line = handle.readline().strip()
                while line.startswith(b"#"):
                    line = handle.readline().strip()
                width_text, height_text = line.split()
                return int(width_text), int(height_text)
        except (OSError, ValueError):
            return None, None


def _env_flag(name: str, *, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _scenario_layout_for_world(
    world_profile_id: str,
) -> tuple[list[dict[str, Any]], dict[str, list[dict[str, float]]]]:
    if world_profile_id == "husarion_office":
        return OFFICE_ROBOT_STARTS, OFFICE_OBJECT_AISLES
    return ROBOT_STARTS, OBJECT_AISLES


def build_cross_aisle_scenario(
    *,
    rng: random.Random,
    target_label: str = "red backpack",
    min_robot_target_distance_m: float = 6.0,
    robot_starts: list[dict[str, Any]] | None = None,
    object_aisles: dict[str, list[dict[str, float]]] | None = None,
    world_profile_id: str = "clearpath_warehouse",
    world_name: str = "warehouse",
) -> dict[str, Any]:
    starts = robot_starts or ROBOT_STARTS
    aisles = object_aisles or OBJECT_AISLES
    robot_spawn = rng.choice(starts)
    robot_pose = robot_spawn["pose"]
    candidate_aisles = [aisle_id for aisle_id in aisles if aisle_id != robot_spawn["aisle_id"]]
    rng.shuffle(candidate_aisles)
    target_result = _choose_far_target_pose(
        rng,
        candidate_aisles,
        object_aisles=aisles,
        robot_pose=robot_pose,
        min_distance=min_robot_target_distance_m,
    )
    if target_result is None:
        raise RuntimeError("No cross-aisle target pose satisfies the distance constraint.")
    target_aisle_id, target_pose = target_result

    target_spec = _target_model_spec(target_label)
    target_pose["z"] = float(target_spec["spawn_z"])
    if _env_flag("JACKAL_ORIENT_OBJECTS_TOWARD_ROBOT_START", default=False):
        target_pose["yaw"] = _yaw_front_toward(target_pose, robot_pose)
    used = [target_pose]
    object_items = [
        {
            "id": f"object_{target_spec['model_key']}_001",
            "label": target_spec["label"],
            "category": target_spec["category"],
            "role": "target",
            "is_target": True,
            "model_name": target_spec["model_name"],
            "model_key": target_spec["model_key"],
            "recognition": target_spec["recognition"],
            "aisle_id": target_aisle_id,
            "pose": target_pose,
        }
    ]
    distractors = _scenario_distractor_specs(target_spec, rng)
    for spec in distractors[:9]:
        pose_result = _choose_pose_in_any_aisle(
            rng,
            list(aisles),
            object_aisles=aisles,
            robot_pose=robot_pose,
            min_distance=1.5,
            used=used,
        )
        pose = pose_result[1] if pose_result else None
        aisle_id = pose_result[0] if pose_result else target_aisle_id
        if pose is None:
            pose = _offset_pose(rng, target_pose, used)
        pose["z"] = float(spec["spawn_z"])
        if _env_flag("JACKAL_ORIENT_OBJECTS_TOWARD_ROBOT_START", default=False):
            pose["yaw"] = _yaw_front_toward(pose, robot_pose)
        used.append(pose)
        object_items.append(
            {
                "id": f"object_{spec['model_key']}_001",
                "label": spec["label"],
                "category": spec["category"],
                "role": "distractor",
                "is_target": False,
                "model_name": spec["model_name"],
                "model_key": spec["model_key"],
                "recognition": spec["recognition"],
                "aisle_id": aisle_id,
                "pose": pose,
            }
        )

    return {
        "scenario_id": f"{world_profile_id}_cross_zone_{rng.randrange(1_000_000):06d}",
        "world_profile": world_profile_id,
        "world_name": world_name,
        "target_text": target_label,
        "robot_spawn": robot_spawn,
        "target_aisle_id": target_aisle_id,
        "objects": object_items,
        "constraints": {
            "robot_start_count": len(starts),
            "robot_object_same_aisle_allowed": False,
            "min_robot_target_distance_m": min_robot_target_distance_m,
            "actual_robot_target_distance_m": round(_distance(robot_pose, target_pose), 3),
            "min_object_separation_m": 1.35,
            "object_count": len(object_items),
            "yolo_known_count": sum(
                1 for item in object_items if item["recognition"] == "yolo_known"
            ),
            "vlm_open_vocab_count": sum(
                1 for item in object_items if item["recognition"] == "vlm_open_vocab"
            ),
            "truth_used_by_robot": False,
            "target_selection": "far_cross_aisle",
            "world_profile": world_profile_id,
        },
    }


def _choose_pose_in_aisle(
    rng: random.Random,
    aisle_id: str,
    *,
    object_aisles: dict[str, list[dict[str, float]]] | None = None,
    robot_pose: dict[str, float],
    min_distance: float,
    used: list[dict[str, float]],
) -> dict[str, float] | None:
    aisles = object_aisles or OBJECT_AISLES
    candidates = list(aisles[aisle_id])
    rng.shuffle(candidates)
    for base in candidates:
        for _ in range(20):
            pose = _jitter_pose(rng, base)
            if _distance(robot_pose, pose) < min_distance:
                continue
            if any(_distance(existing, pose) < 1.35 for existing in used):
                continue
            return pose
    return None


def _choose_far_target_pose(
    rng: random.Random,
    aisle_ids: list[str],
    *,
    object_aisles: dict[str, list[dict[str, float]]] | None = None,
    robot_pose: dict[str, float],
    min_distance: float,
) -> tuple[str, dict[str, float]] | None:
    aisles = object_aisles or OBJECT_AISLES
    candidates: list[tuple[float, float, str, dict[str, float]]] = []
    for aisle_id in aisle_ids:
        for base in aisles[aisle_id]:
            for _ in range(20):
                pose = _jitter_pose(rng, base)
                distance = _distance(robot_pose, pose)
                if distance < min_distance:
                    continue
                # Keep target placement random while strongly preferring distance.
                candidates.append((distance, rng.random(), aisle_id, pose))
    if not candidates:
        return None
    candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
    _, _, aisle_id, pose = rng.choice(candidates[: min(4, len(candidates))])
    return aisle_id, pose


def _choose_pose_in_any_aisle(
    rng: random.Random,
    aisle_ids: list[str],
    *,
    object_aisles: dict[str, list[dict[str, float]]] | None = None,
    robot_pose: dict[str, float],
    min_distance: float,
    used: list[dict[str, float]],
) -> tuple[str, dict[str, float]] | None:
    aisles = list(aisle_ids)
    rng.shuffle(aisles)
    for aisle_id in aisles:
        pose = _choose_pose_in_aisle(
            rng,
            aisle_id,
            object_aisles=object_aisles,
            robot_pose=robot_pose,
            min_distance=min_distance,
            used=used,
        )
        if pose is not None:
            return aisle_id, pose
    return None


def _target_model_spec(target_label: str) -> dict[str, Any]:
    target = target_label.lower()
    for item in OBJECT_CATALOG:
        aliases = [str(alias).lower() for alias in item.get("aliases", [])]
        if target == item["label"].lower() or any(alias in target for alias in aliases):
            return item
    return OBJECT_CATALOG[0]


def _scenario_distractor_specs(
    target_spec: dict[str, Any], rng: random.Random
) -> list[dict[str, Any]]:
    by_key = {item["model_key"]: item for item in OBJECT_CATALOG}
    if target_spec["model_key"] == "red_backpack":
        return [
            by_key[key]
            for key in (
                "black_backpack",
                "stop_sign",
                "blue_suitcase",
                "water_bottle",
                "white_cup",
                "potted_plant",
                "laptop",
                "yellow_hard_hat",
                "orange_traffic_cone",
            )
        ]
    distractors = [item for item in OBJECT_CATALOG if item["model_key"] != target_spec["model_key"]]
    rng.shuffle(distractors)
    return distractors


def _jitter_pose(rng: random.Random, base: dict[str, float]) -> dict[str, float]:
    return {
        "x": round(base["x"] + rng.uniform(-0.35, 0.35), 3),
        "y": round(base["y"] + rng.uniform(-0.35, 0.35), 3),
        "z": 0.70,
        "yaw": round(base["yaw"] + rng.uniform(-0.25, 0.25), 4),
    }


def _offset_pose(
    rng: random.Random,
    target_pose: dict[str, float],
    used: list[dict[str, float]],
) -> dict[str, float]:
    for radius in (1.2, 1.6, 2.0):
        angle = rng.uniform(-math.pi, math.pi)
        pose = {
            "x": round(target_pose["x"] + math.cos(angle) * radius, 3),
            "y": round(target_pose["y"] + math.sin(angle) * radius, 3),
            "z": 0.35,
            "yaw": round(rng.uniform(-math.pi, math.pi), 4),
        }
        if all(_distance(existing, pose) >= 1.0 for existing in used):
            return pose
    return {
        "x": round(target_pose["x"] + 1.8, 3),
        "y": round(target_pose["y"], 3),
        "z": 0.35,
        "yaw": 0.0,
    }


def _yaw_front_toward(
    pose: dict[str, float],
    target_pose: dict[str, float],
) -> float:
    """Orient object front panels toward the likely approach direction.

    The benchmark object models use local -Y as their visual front. This is
    only scenario setup; the robot still receives no object pose or label truth.
    """

    dx = target_pose["x"] - pose["x"]
    dy = target_pose["y"] - pose["y"]
    if abs(dx) < 1e-6 and abs(dy) < 1e-6:
        return round(float(pose.get("yaw", 0.0)), 4)
    if abs(dx) >= abs(dy):
        return round(math.pi / 2.0 if dx > 0 else -math.pi / 2.0, 4)
    if dy > 0:
        return round(math.pi, 4)
    return 0.0


def _write_benchmark_models(tmp_path: Path, repo_root: Path) -> dict[str, Path]:
    texture = repo_root / "experiments" / "object_find" / "assets" / "gazebo" / "stop_sign.png"
    backpack_texture = (
        repo_root / "experiments" / "object_find" / "assets" / "gazebo" / "red_backpack_front.png"
    )
    black_backpack_texture = (
        repo_root / "experiments" / "object_find" / "assets" / "gazebo" / "black_backpack_front.png"
    )
    models = {item["model_key"]: tmp_path / f"{item['model_key']}.sdf" for item in OBJECT_CATALOG}
    albedo = f"<albedo_map>file://{texture}</albedo_map>" if texture.exists() else ""
    models["stop_sign"].write_text(
        f"""<?xml version="1.0" ?>
<sdf version="1.8">
  <model name="kg_target_stop_sign">
    <static>true</static>
    <link name="link">
      <collision name="collision">
        <geometry><box><size>0.04 0.85 0.85</size></box></geometry>
      </collision>
      {_navigation_blocker_collision("stop_sign")}
      <visual name="visual">
        <geometry><box><size>0.04 0.85 0.85</size></box></geometry>
        <material>
          <ambient>1 1 1 1</ambient>
          <diffuse>1 1 1 1</diffuse>
          <pbr><metal>{albedo}</metal></pbr>
        </material>
      </visual>
    </link>
  </model>
</sdf>
""",
        encoding="utf-8",
    )
    _write_box(
        models["cardboard_box"],
        "kg_cardboard_box_distractor",
        "0.55 0.55 0.50",
        "0.58 0.39 0.18 1",
        model_key="cardboard_box",
    )
    _write_backpack(
        models["red_backpack"],
        "kg_target_red_backpack",
        body_color="0.86 0.02 0.04 1",
        pocket_color="0.55 0.01 0.03 1",
        texture=backpack_texture if backpack_texture.exists() else None,
    )
    _write_backpack(
        models["black_backpack"],
        "kg_black_backpack_distractor",
        body_color="0.025 0.025 0.03 1",
        pocket_color="0.10 0.10 0.12 1",
        texture=black_backpack_texture if black_backpack_texture.exists() else None,
    )
    _write_suitcase(models["blue_suitcase"], "kg_blue_suitcase")
    _write_bottle(models["water_bottle"], "kg_water_bottle")
    _write_cup(models["white_cup"], "kg_white_cup")
    _write_potted_plant(models["potted_plant"], "kg_potted_plant")
    _write_laptop(models["laptop"], "kg_laptop")
    _write_hard_hat(models["yellow_hard_hat"], "kg_yellow_hard_hat")
    _write_traffic_cone(models["orange_traffic_cone"], "kg_orange_traffic_cone")
    return models


def _write_backpack(
    path: Path,
    name: str,
    *,
    body_color: str,
    pocket_color: str,
    texture: Path | None = None,
) -> None:
    mesh_path = (
        texture.with_name("red_backpack_body.obj")
        if texture is not None
        else path.with_name(f"{path.stem}_body.obj")
    )
    _write_backpack_body_mesh(mesh_path)
    strap_color = "0.015 0.015 0.017 1"
    seam_color = "0.92 0.90 0.84 1"
    front_material = (
        f"""
        <material>
          <ambient>1 1 1 1</ambient>
          <diffuse>1 1 1 1</diffuse>
          <pbr><metal><albedo_map>file://{texture}</albedo_map></metal></pbr>
        </material>"""
        if texture is not None
        else f"<material><ambient>{body_color}</ambient><diffuse>{body_color}</diffuse></material>"
    )
    texture_billboards = (
        f"""
      <visual name="front_backpack_texture_billboard">
        <pose>0 -0.256 0.56 1.5708 0 0</pose>
        <geometry><plane><normal>0 0 1</normal><size>0.86 1.12</size></plane></geometry>
        {front_material}
      </visual>
      <visual name="rear_backpack_texture_billboard">
        <pose>0 0.256 0.56 -1.5708 0 3.1416</pose>
        <geometry><plane><normal>0 0 1</normal><size>0.78 1.04</size></plane></geometry>
        {front_material}
      </visual>"""
        if texture is not None
        else ""
    )
    path.write_text(
        f"""<?xml version="1.0" ?>
<sdf version="1.8">
  <model name="{name}">
    <static>true</static>
    <link name="link">
      <collision name="body_collision">
        <pose>0 0 0.48 0 0 0</pose>
        <geometry><box><size>0.56 0.36 0.96</size></box></geometry>
      </collision>
      {_navigation_blocker_collision("black_backpack" if "black" in name else "red_backpack")}
      <visual name="soft_main_body">
        <pose>0 0 0 0 0 0</pose>
        <geometry><mesh><uri>file://{mesh_path}</uri></mesh></geometry>
        <material><ambient>{body_color}</ambient><diffuse>{body_color}</diffuse></material>
      </visual>
      <visual name="photo_front_panel">
        <pose>0 -0.186 0.50 0 0 0</pose>
        <geometry><box><size>0.50 0.014 0.86</size></box></geometry>
        {front_material}
      </visual>
      <visual name="photo_rear_panel">
        <pose>0 0.186 0.50 0 0 0</pose>
        <geometry><box><size>0.50 0.014 0.86</size></box></geometry>
        {front_material}
      </visual>
      {texture_billboards}
      <visual name="center_zipper">
        <pose>0 -0.202 0.55 0 0 0</pose>
        <geometry><box><size>0.024 0.018 0.40</size></box></geometry>
        <material><ambient>{seam_color}</ambient><diffuse>{seam_color}</diffuse></material>
      </visual>
      <visual name="zipper_pull">
        <pose>0 -0.216 0.36 0 0 0</pose>
        <geometry><box><size>0.052 0.026 0.050</size></box></geometry>
        <material><ambient>{strap_color}</ambient><diffuse>{strap_color}</diffuse></material>
      </visual>
      <visual name="front_pocket">
        <pose>0 -0.215 0.31 0 0 0</pose>
        <geometry><box><size>0.30 0.040 0.24</size></box></geometry>
        <material><ambient>{pocket_color}</ambient><diffuse>{pocket_color}</diffuse></material>
      </visual>
      <visual name="front_pocket_zipper">
        <pose>0 -0.238 0.44 0 0 1.5708</pose>
        <geometry><box><size>0.016 0.030 0.26</size></box></geometry>
        <material><ambient>{seam_color}</ambient><diffuse>{seam_color}</diffuse></material>
      </visual>
      <visual name="rear_pocket">
        <pose>0 0.165 0.31 0 0 0</pose>
        <geometry><box><size>0.30 0.050 0.24</size></box></geometry>
        <material><ambient>{pocket_color}</ambient><diffuse>{pocket_color}</diffuse></material>
      </visual>
      <visual name="top_flap">
        <pose>0 -0.216 0.69 0 0 0</pose>
        <geometry><box><size>0.34 0.040 0.085</size></box></geometry>
        <material><ambient>{pocket_color}</ambient><diffuse>{pocket_color}</diffuse></material>
      </visual>
      <visual name="left_mesh_side_pocket">
        <pose>-0.286 -0.02 0.30 0 0 0</pose>
        <geometry><box><size>0.046 0.20 0.24</size></box></geometry>
        <material><ambient>{pocket_color}</ambient><diffuse>{pocket_color}</diffuse></material>
      </visual>
      <visual name="right_mesh_side_pocket">
        <pose>0.286 -0.02 0.30 0 0 0</pose>
        <geometry><box><size>0.046 0.20 0.24</size></box></geometry>
        <material><ambient>{pocket_color}</ambient><diffuse>{pocket_color}</diffuse></material>
      </visual>
      <visual name="left_side_black_zipper">
        <pose>-0.296 -0.07 0.52 0 0 0</pose>
        <geometry><box><size>0.018 0.028 0.56</size></box></geometry>
        <material><ambient>{strap_color}</ambient><diffuse>{strap_color}</diffuse></material>
      </visual>
      <visual name="right_side_black_zipper">
        <pose>0.296 -0.07 0.52 0 0 0</pose>
        <geometry><box><size>0.018 0.028 0.56</size></box></geometry>
        <material><ambient>{strap_color}</ambient><diffuse>{strap_color}</diffuse></material>
      </visual>
      <visual name="left_side_pocket_zip">
        <pose>-0.310 -0.02 0.43 0 0 1.5708</pose>
        <geometry><box><size>0.014 0.020 0.17</size></box></geometry>
        <material><ambient>{seam_color}</ambient><diffuse>{seam_color}</diffuse></material>
      </visual>
      <visual name="right_side_pocket_zip">
        <pose>0.310 -0.02 0.43 0 0 1.5708</pose>
        <geometry><box><size>0.014 0.020 0.17</size></box></geometry>
        <material><ambient>{seam_color}</ambient><diffuse>{seam_color}</diffuse></material>
      </visual>
      <visual name="front_left_strap">
        <pose>-0.13 -0.232 0.45 0 0 0</pose>
        <geometry><box><size>0.042 0.032 0.62</size></box></geometry>
        <material><ambient>{strap_color}</ambient><diffuse>{strap_color}</diffuse></material>
      </visual>
      <visual name="front_right_strap">
        <pose>0.13 -0.232 0.45 0 0 0</pose>
        <geometry><box><size>0.042 0.032 0.62</size></box></geometry>
        <material><ambient>{strap_color}</ambient><diffuse>{strap_color}</diffuse></material>
      </visual>
      <visual name="front_left_strap_highlight">
        <pose>-0.13 -0.254 0.45 0 0 0</pose>
        <geometry><box><size>0.020 0.012 0.54</size></box></geometry>
        <material><ambient>0.13 0.14 0.15 1</ambient><diffuse>0.13 0.14 0.15 1</diffuse></material>
      </visual>
      <visual name="front_right_strap_highlight">
        <pose>0.13 -0.254 0.45 0 0 0</pose>
        <geometry><box><size>0.020 0.012 0.54</size></box></geometry>
        <material><ambient>0.13 0.14 0.15 1</ambient><diffuse>0.13 0.14 0.15 1</diffuse></material>
      </visual>
      <visual name="rear_left_strap">
        <pose>-0.11 0.178 0.45 0 0 0</pose>
        <geometry><box><size>0.030 0.026 0.60</size></box></geometry>
        <material><ambient>{strap_color}</ambient><diffuse>{strap_color}</diffuse></material>
      </visual>
      <visual name="rear_right_strap">
        <pose>0.11 0.178 0.45 0 0 0</pose>
        <geometry><box><size>0.030 0.026 0.60</size></box></geometry>
        <material><ambient>{strap_color}</ambient><diffuse>{strap_color}</diffuse></material>
      </visual>
      <visual name="top_handle_bar">
        <pose>0 -0.02 0.97 0 1.5708 0</pose>
        <geometry><cylinder><radius>0.026</radius><length>0.25</length></cylinder></geometry>
        <material><ambient>{strap_color}</ambient><diffuse>{strap_color}</diffuse></material>
      </visual>
      <visual name="top_handle_left_post">
        <pose>-0.125 -0.02 0.90 0 0 0</pose>
        <geometry><cylinder><radius>0.020</radius><length>0.15</length></cylinder></geometry>
        <material><ambient>{strap_color}</ambient><diffuse>{strap_color}</diffuse></material>
      </visual>
      <visual name="top_handle_right_post">
        <pose>0.125 -0.02 0.90 0 0 0</pose>
        <geometry><cylinder><radius>0.020</radius><length>0.15</length></cylinder></geometry>
        <material><ambient>{strap_color}</ambient><diffuse>{strap_color}</diffuse></material>
      </visual>
      <visual name="left_bottom_foot">
        <pose>-0.14 -0.16 0.030 0 1.5708 0</pose>
        <geometry><cylinder><radius>0.034</radius><length>0.09</length></cylinder></geometry>
        <material><ambient>{strap_color}</ambient><diffuse>{strap_color}</diffuse></material>
      </visual>
      <visual name="right_bottom_foot">
        <pose>0.14 -0.16 0.030 0 1.5708 0</pose>
        <geometry><cylinder><radius>0.034</radius><length>0.09</length></cylinder></geometry>
        <material><ambient>{strap_color}</ambient><diffuse>{strap_color}</diffuse></material>
      </visual>
    </link>
  </model>
</sdf>
""",
        encoding="utf-8",
    )


def _write_backpack_body_mesh(path: Path) -> None:
    depth = 0.34
    outline = [
        (-0.22, 0.04),
        (0.22, 0.04),
        (0.27, 0.12),
        (0.27, 0.62),
        (0.22, 0.78),
        (0.12, 0.91),
        (0.0, 0.96),
        (-0.12, 0.91),
        (-0.22, 0.78),
        (-0.27, 0.62),
        (-0.27, 0.12),
    ]
    vertices: list[tuple[float, float, float]] = []
    for y in (-depth / 2.0, depth / 2.0):
        vertices.extend((x, y, z) for x, z in outline)
        vertices.append((0.0, y, 0.48))

    front_center = len(outline) + 1
    rear_offset = len(outline) + 1
    rear_center = rear_offset + len(outline) + 1
    faces: list[tuple[int, int, int]] = []
    point_count = len(outline)
    for idx in range(point_count):
        nxt = (idx + 1) % point_count
        faces.append((front_center, idx + 1, nxt + 1))
        faces.append((rear_center, rear_offset + nxt, rear_offset + idx))
        faces.append((idx + 1, rear_offset + idx, rear_offset + nxt))
        faces.append((idx + 1, rear_offset + nxt, nxt + 1))

    lines = ["# generated rounded backpack body"]
    lines.extend(f"v {x:.5f} {y:.5f} {z:.5f}" for x, y, z in vertices)
    lines.extend(f"f {a} {b} {c}" for a, b, c in faces)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_suitcase(path: Path, name: str) -> None:
    path.write_text(
        f"""<?xml version="1.0" ?>
<sdf version="1.8">
  <model name="{name}">
    <static>true</static>
    <link name="link">
      <collision name="body_collision">
        <pose>0 0 0.50 0 0 0</pose>
        <geometry><box><size>0.62 0.40 0.96</size></box></geometry>
      </collision>
      {_navigation_blocker_collision("blue_suitcase")}
      <visual name="body">
        <pose>0 0 0.50 0 0 0</pose>
        <geometry><box><size>0.62 0.40 0.96</size></box></geometry>
        <material><ambient>0.02 0.12 0.78 1</ambient><diffuse>0.02 0.12 0.78 1</diffuse></material>
      </visual>
      <visual name="front_panel">
        <pose>0 -0.225 0.50 0 0 0</pose>
        <geometry><box><size>0.50 0.050 0.70</size></box></geometry>
        <material><ambient>0.04 0.22 0.95 1</ambient><diffuse>0.04 0.22 0.95 1</diffuse></material>
      </visual>
      <visual name="rear_panel">
        <pose>0 0.225 0.50 0 0 0</pose>
        <geometry><box><size>0.50 0.050 0.70</size></box></geometry>
        <material><ambient>0.04 0.22 0.95 1</ambient><diffuse>0.04 0.22 0.95 1</diffuse></material>
      </visual>
      <visual name="left_side_panel">
        <pose>-0.335 0 0.50 0 0 0</pose>
        <geometry><box><size>0.050 0.32 0.70</size></box></geometry>
        <material><ambient>0.03 0.18 0.88 1</ambient><diffuse>0.03 0.18 0.88 1</diffuse></material>
      </visual>
      <visual name="right_side_panel">
        <pose>0.335 0 0.50 0 0 0</pose>
        <geometry><box><size>0.050 0.32 0.70</size></box></geometry>
        <material><ambient>0.03 0.18 0.88 1</ambient><diffuse>0.03 0.18 0.88 1</diffuse></material>
      </visual>
      <visual name="handle">
        <pose>0 0 1.01 0 1.5708 0</pose>
        <geometry><cylinder><radius>0.030</radius><length>0.40</length></cylinder></geometry>
        <material><ambient>0.02 0.02 0.025 1</ambient><diffuse>0.02 0.02 0.025 1</diffuse></material>
      </visual>
      <visual name="wheel_left">
        <pose>-0.22 -0.05 0.05 1.5708 0 0</pose>
        <geometry><cylinder><radius>0.055</radius><length>0.065</length></cylinder></geometry>
        <material><ambient>0.01 0.01 0.01 1</ambient><diffuse>0.01 0.01 0.01 1</diffuse></material>
      </visual>
      <visual name="wheel_right">
        <pose>0.22 -0.05 0.05 1.5708 0 0</pose>
        <geometry><cylinder><radius>0.055</radius><length>0.065</length></cylinder></geometry>
        <material><ambient>0.01 0.01 0.01 1</ambient><diffuse>0.01 0.01 0.01 1</diffuse></material>
      </visual>
    </link>
  </model>
</sdf>
""",
        encoding="utf-8",
    )


def _write_bottle(path: Path, name: str) -> None:
    path.write_text(
        f"""<?xml version="1.0" ?>
<sdf version="1.8">
  <model name="{name}">
    <static>true</static>
    <link name="link">
      <collision name="collision"><geometry><cylinder><radius>0.11</radius><length>0.62</length></cylinder></geometry></collision>
      {_navigation_blocker_collision("water_bottle")}
      <visual name="body">
        <pose>0 0 0 0 0 0</pose>
        <geometry><cylinder><radius>0.11</radius><length>0.52</length></cylinder></geometry>
        <material><ambient>0.08 0.55 0.88 0.70</ambient><diffuse>0.08 0.55 0.88 0.70</diffuse></material>
      </visual>
      <visual name="neck">
        <pose>0 0 0.33 0 0 0</pose>
        <geometry><cylinder><radius>0.055</radius><length>0.16</length></cylinder></geometry>
        <material><ambient>0.08 0.55 0.88 0.70</ambient><diffuse>0.08 0.55 0.88 0.70</diffuse></material>
      </visual>
      <visual name="cap">
        <pose>0 0 0.43 0 0 0</pose>
        <geometry><cylinder><radius>0.065</radius><length>0.055</length></cylinder></geometry>
        <material><ambient>0.04 0.04 0.05 1</ambient><diffuse>0.04 0.04 0.05 1</diffuse></material>
      </visual>
      <visual name="label_band">
        <pose>0 0 0.05 0 0 0</pose>
        <geometry><cylinder><radius>0.112</radius><length>0.12</length></cylinder></geometry>
        <material><ambient>0.92 0.94 0.90 1</ambient><diffuse>0.92 0.94 0.90 1</diffuse></material>
      </visual>
    </link>
  </model>
</sdf>
""",
        encoding="utf-8",
    )


def _write_cup(path: Path, name: str) -> None:
    path.write_text(
        f"""<?xml version="1.0" ?>
<sdf version="1.8">
  <model name="{name}">
    <static>true</static>
    <link name="link">
      <collision name="collision"><pose>0 0 0.61 0 0 0</pose><geometry><cylinder><radius>0.17</radius><length>0.32</length></cylinder></geometry></collision>
      {_navigation_blocker_collision("white_cup")}
      <visual name="stand_post">
        <pose>0 0 0.22 0 0 0</pose>
        <geometry><cylinder><radius>0.035</radius><length>0.42</length></cylinder></geometry>
        <material><ambient>0.11 0.11 0.105 1</ambient><diffuse>0.11 0.11 0.105 1</diffuse></material>
      </visual>
      <visual name="stand_top">
        <pose>0 0 0.43 0 0 0</pose>
        <geometry><box><size>0.44 0.44 0.055</size></box></geometry>
        <material><ambient>0.13 0.13 0.12 1</ambient><diffuse>0.13 0.13 0.12 1</diffuse></material>
      </visual>
      <visual name="cup_body">
        <pose>0 0 0.61 0 0 0</pose>
        <geometry><cylinder><radius>0.17</radius><length>0.32</length></cylinder></geometry>
        <material><ambient>0.95 0.94 0.88 1</ambient><diffuse>0.95 0.94 0.88 1</diffuse></material>
      </visual>
      <visual name="coffee_opening">
        <pose>0 0 0.78 0 0 0</pose>
        <geometry><cylinder><radius>0.125</radius><length>0.022</length></cylinder></geometry>
        <material><ambient>0.16 0.08 0.035 1</ambient><diffuse>0.16 0.08 0.035 1</diffuse></material>
      </visual>
      <visual name="handle_top">
        <pose>0.23 0 0.68 0 0 0</pose>
        <geometry><box><size>0.16 0.04 0.045</size></box></geometry>
        <material><ambient>0.95 0.94 0.88 1</ambient><diffuse>0.95 0.94 0.88 1</diffuse></material>
      </visual>
      <visual name="handle_side">
        <pose>0.32 0 0.59 0 0 0</pose>
        <geometry><box><size>0.045 0.04 0.22</size></box></geometry>
        <material><ambient>0.95 0.94 0.88 1</ambient><diffuse>0.95 0.94 0.88 1</diffuse></material>
      </visual>
      <visual name="handle_bottom">
        <pose>0.23 0 0.50 0 0 0</pose>
        <geometry><box><size>0.16 0.04 0.045</size></box></geometry>
        <material><ambient>0.95 0.94 0.88 1</ambient><diffuse>0.95 0.94 0.88 1</diffuse></material>
      </visual>
    </link>
  </model>
</sdf>
""",
        encoding="utf-8",
    )


def _write_potted_plant(path: Path, name: str) -> None:
    path.write_text(
        f"""<?xml version="1.0" ?>
<sdf version="1.8">
  <model name="{name}">
    <static>true</static>
    <link name="link">
      <collision name="collision"><pose>0 0 0.20 0 0 0</pose><geometry><cylinder><radius>0.18</radius><length>0.40</length></cylinder></geometry></collision>
      {_navigation_blocker_collision("potted_plant")}
      <visual name="pot">
        <pose>0 0 0.16 0 0 0</pose>
        <geometry><cylinder><radius>0.18</radius><length>0.32</length></cylinder></geometry>
        <material><ambient>0.52 0.22 0.08 1</ambient><diffuse>0.52 0.22 0.08 1</diffuse></material>
      </visual>
      <visual name="soil">
        <pose>0 0 0.33 0 0 0</pose>
        <geometry><cylinder><radius>0.155</radius><length>0.025</length></cylinder></geometry>
        <material><ambient>0.10 0.055 0.025 1</ambient><diffuse>0.10 0.055 0.025 1</diffuse></material>
      </visual>
      <visual name="stem">
        <pose>0 0 0.55 0 0 0</pose>
        <geometry><cylinder><radius>0.025</radius><length>0.42</length></cylinder></geometry>
        <material><ambient>0.12 0.34 0.10 1</ambient><diffuse>0.12 0.34 0.10 1</diffuse></material>
      </visual>
      <visual name="leaf_cluster">
        <pose>0 0 0.82 0 0 0</pose>
        <geometry><sphere><radius>0.24</radius></sphere></geometry>
        <material><ambient>0.05 0.48 0.12 1</ambient><diffuse>0.05 0.48 0.12 1</diffuse></material>
      </visual>
      <visual name="leaf_side">
        <pose>0.19 -0.05 0.70 0 0 0</pose>
        <geometry><sphere><radius>0.16</radius></sphere></geometry>
        <material><ambient>0.08 0.60 0.16 1</ambient><diffuse>0.08 0.60 0.16 1</diffuse></material>
      </visual>
    </link>
  </model>
</sdf>
""",
        encoding="utf-8",
    )


def _write_laptop(path: Path, name: str) -> None:
    path.write_text(
        f"""<?xml version="1.0" ?>
<sdf version="1.8">
  <model name="{name}">
    <static>true</static>
    <link name="link">
      <collision name="collision"><pose>0 0 0.13 0 0 0</pose><geometry><box><size>0.76 0.54 0.16</size></box></geometry></collision>
      {_navigation_blocker_collision("laptop")}
      <visual name="keyboard">
        <pose>0 -0.12 0.09 0 0 0</pose>
        <geometry><box><size>0.76 0.54 0.065</size></box></geometry>
        <material><ambient>0.16 0.17 0.18 1</ambient><diffuse>0.16 0.17 0.18 1</diffuse></material>
      </visual>
      <visual name="trackpad">
        <pose>0 -0.25 0.135 0 0 0</pose>
        <geometry><box><size>0.20 0.12 0.014</size></box></geometry>
        <material><ambient>0.36 0.37 0.38 1</ambient><diffuse>0.36 0.37 0.38 1</diffuse></material>
      </visual>
      <visual name="keyboard_keys">
        <pose>0 -0.03 0.14 0 0 0</pose>
        <geometry><box><size>0.60 0.20 0.014</size></box></geometry>
        <material><ambient>0.02 0.025 0.03 1</ambient><diffuse>0.02 0.025 0.03 1</diffuse></material>
      </visual>
      <visual name="keyboard_front_cue">
        <pose>0 0.13 0.18 0 0 0</pose>
        <geometry><box><size>0.64 0.018 0.10</size></box></geometry>
        <material><ambient>0.025 0.028 0.032 1</ambient><diffuse>0.025 0.028 0.032 1</diffuse></material>
      </visual>
      <visual name="hinge">
        <pose>0 0.15 0.20 0 0 0</pose>
        <geometry><box><size>0.76 0.055 0.075</size></box></geometry>
        <material><ambient>0.025 0.028 0.032 1</ambient><diffuse>0.025 0.028 0.032 1</diffuse></material>
      </visual>
      <visual name="screen">
        <pose>0 0.21 0.43 0 0 0</pose>
        <geometry><box><size>0.76 0.045 0.50</size></box></geometry>
        <material><ambient>0.02 0.025 0.03 1</ambient><diffuse>0.02 0.025 0.03 1</diffuse></material>
      </visual>
      <visual name="screen_glow">
        <pose>0 0.179 0.43 0 0 0</pose>
        <geometry><box><size>0.62 0.014 0.36</size></box></geometry>
        <material><ambient>0.03 0.42 0.95 1</ambient><diffuse>0.03 0.42 0.95 1</diffuse></material>
      </visual>
      <visual name="screen_header">
        <pose>0 0.172 0.66 0 0 0</pose>
        <geometry><box><size>0.74 0.012 0.045</size></box></geometry>
        <material><ambient>0.015 0.018 0.02 1</ambient><diffuse>0.015 0.018 0.02 1</diffuse></material>
      </visual>
    </link>
  </model>
</sdf>
""",
        encoding="utf-8",
    )


def _write_hard_hat(path: Path, name: str) -> None:
    path.write_text(
        f"""<?xml version="1.0" ?>
<sdf version="1.8">
  <model name="{name}">
    <static>true</static>
    <link name="link">
      <collision name="collision"><pose>0 0 0.11 0 0 0</pose><geometry><sphere><radius>0.20</radius></sphere></geometry></collision>
      {_navigation_blocker_collision("yellow_hard_hat")}
      <visual name="stand_post">
        <pose>0 0 -0.20 0 0 0</pose>
        <geometry><cylinder><radius>0.035</radius><length>0.56</length></cylinder></geometry>
        <material><ambient>0.18 0.18 0.17 1</ambient><diffuse>0.18 0.18 0.17 1</diffuse></material>
      </visual>
      <visual name="stand_top">
        <pose>0 0 0.03 0 0 0</pose>
        <geometry><cylinder><radius>0.24</radius><length>0.045</length></cylinder></geometry>
        <material><ambient>0.14 0.14 0.13 1</ambient><diffuse>0.14 0.14 0.13 1</diffuse></material>
      </visual>
      <visual name="dome">
        <pose>0 0 0.22 0 0 0</pose>
        <scale>1.42 1.05 0.50</scale>
        <geometry><sphere><radius>0.25</radius></sphere></geometry>
        <material>
          <ambient>1.0 0.78 0.02 1</ambient>
          <diffuse>1.0 0.78 0.02 1</diffuse>
          <emissive>0.28 0.18 0.0 1</emissive>
        </material>
      </visual>
      <visual name="brim">
        <pose>0 0 0.10 0 0 0</pose>
        <scale>1.20 0.85 1</scale>
        <geometry><cylinder><radius>0.32</radius><length>0.052</length></cylinder></geometry>
        <material>
          <ambient>1.0 0.78 0.02 1</ambient>
          <diffuse>1.0 0.78 0.02 1</diffuse>
          <emissive>0.28 0.18 0.0 1</emissive>
        </material>
      </visual>
      <visual name="ridge">
        <pose>0 0 0.41 1.5708 0 0</pose>
        <geometry><cylinder><radius>0.033</radius><length>0.46</length></cylinder></geometry>
        <material>
          <ambient>0.86 0.60 0.01 1</ambient>
          <diffuse>0.86 0.60 0.01 1</diffuse>
          <emissive>0.20 0.12 0.0 1</emissive>
        </material>
      </visual>
      <visual name="front_brim">
        <pose>0.31 0 0.105 0 1.5708 0</pose>
        <geometry><box><size>0.11 0.46 0.045</size></box></geometry>
        <material>
          <ambient>1.0 0.78 0.02 1</ambient>
          <diffuse>1.0 0.78 0.02 1</diffuse>
          <emissive>0.28 0.18 0.0 1</emissive>
        </material>
      </visual>
    </link>
  </model>
</sdf>
""",
        encoding="utf-8",
    )


def _write_frustum_mesh(
    path: Path,
    *,
    bottom_radius: float,
    top_radius: float,
    z_min: float,
    z_max: float,
    material_name: str,
    diffuse_rgb: tuple[float, float, float],
    segments: int = 32,
) -> None:
    vertices: list[tuple[float, float, float]] = []
    for z, radius in ((z_min, bottom_radius), (z_max, top_radius)):
        for index in range(segments):
            angle = 2.0 * math.pi * index / segments
            vertices.append((math.cos(angle) * radius, math.sin(angle) * radius, z))
    bottom_center_index = len(vertices) + 1
    vertices.append((0.0, 0.0, z_min))
    top_center_index = len(vertices) + 1
    vertices.append((0.0, 0.0, z_max))

    faces: list[tuple[int, int, int]] = []
    for index in range(segments):
        nxt = (index + 1) % segments
        b0 = index + 1
        b1 = nxt + 1
        t0 = segments + index + 1
        t1 = segments + nxt + 1
        faces.append((b0, b1, t1))
        faces.append((b0, t1, t0))
        faces.append((bottom_center_index, b1, b0))
        faces.append((top_center_index, t0, t1))

    mtl_path = path.with_suffix(".mtl")
    r, g, b = diffuse_rgb
    mtl_path.write_text(
        "\n".join(
            [
                f"newmtl {material_name}",
                f"Ka {r:.4f} {g:.4f} {b:.4f}",
                f"Kd {r:.4f} {g:.4f} {b:.4f}",
                "Ks 0.0200 0.0200 0.0200",
                "Ns 12",
                "d 1.0",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    lines = [
        "# generated traffic cone frustum",
        f"mtllib {mtl_path.name}",
        f"usemtl {material_name}",
    ]
    lines.extend(f"v {x:.5f} {y:.5f} {z:.5f}" for x, y, z in vertices)
    lines.extend(f"f {a} {b} {c}" for a, b, c in faces)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_traffic_cone(path: Path, name: str) -> None:
    bands = [
        ("orange_0", 0.08, 0.22, 0.30, "1.0 0.42 0.02 1"),
        ("orange_1", 0.22, 0.36, 0.255, "1.0 0.42 0.02 1"),
        ("white_0", 0.36, 0.45, 0.205, "0.96 0.96 0.88 1"),
        ("orange_2", 0.45, 0.58, 0.160, "1.0 0.42 0.02 1"),
        ("orange_3", 0.58, 0.63, 0.130, "1.0 0.42 0.02 1"),
        ("white_1", 0.63, 0.72, 0.105, "0.96 0.96 0.88 1"),
        ("orange_4", 0.72, 0.84, 0.075, "1.0 0.42 0.02 1"),
        ("orange_5", 0.84, 0.98, 0.045, "1.0 0.42 0.02 1"),
    ]
    band_visuals = "\n".join(
        f"""
      <visual name="{band_name}">
        <pose>0 0 {(z_min + z_max) / 2.0:.3f} 0 0 0</pose>
        <geometry><cylinder><radius>{radius:.3f}</radius><length>{(z_max - z_min):.3f}</length></cylinder></geometry>
        <material><ambient>{color}</ambient><diffuse>{color}</diffuse></material>
      </visual>"""
        for band_name, z_min, z_max, radius, color in bands
    )
    path.write_text(
        f"""<?xml version="1.0" ?>
<sdf version="1.8">
  <model name="{name}">
    <static>true</static>
    <link name="link">
      <collision name="collision"><pose>0 0 0.46 0 0 0</pose><geometry><cylinder><radius>0.28</radius><length>0.92</length></cylinder></geometry></collision>
      {_navigation_blocker_collision("orange_traffic_cone")}
      <visual name="base">
        <pose>0 0 0.04 0 0 0</pose>
        <geometry><box><size>0.62 0.62 0.08</size></box></geometry>
        <material><ambient>0.035 0.035 0.035 1</ambient><diffuse>0.035 0.035 0.035 1</diffuse></material>
      </visual>
      {band_visuals}
    </link>
  </model>
</sdf>
""",
        encoding="utf-8",
    )


def _write_box(
    path: Path,
    name: str,
    size: str,
    diffuse: str,
    *,
    model_key: str | None = None,
) -> None:
    path.write_text(
        f"""<?xml version="1.0" ?>
<sdf version="1.8">
  <model name="{name}">
    <static>true</static>
    <link name="link">
      <collision name="collision">
        <geometry><box><size>{size}</size></box></geometry>
      </collision>
      {_navigation_blocker_collision(model_key or path.stem)}
      <visual name="visual">
        <geometry><box><size>{size}</size></box></geometry>
        <material>
          <ambient>{diffuse}</ambient>
          <diffuse>{diffuse}</diffuse>
        </material>
      </visual>
    </link>
  </model>
</sdf>
""",
        encoding="utf-8",
    )


def _navigation_blocker_collision(model_key: str) -> str:
    """Collision volume that makes small spawned objects visible to 2D LiDAR/Nav2.

    Many visual targets are low or narrow, so a Jackal-mounted 2D LiDAR can miss
    them even though the camera sees them. This blocker is an explicit static
    obstacle column from the floor to above LiDAR height. It is collision-only,
    so it does not change the object appearance in the RGB camera.
    """

    footprint = OBJECT_NAVIGATION_BLOCKER_FOOTPRINTS_M.get(model_key, (0.55, 0.55))
    height = float(os.getenv("JACKAL_OBJECT_NAV_BLOCKER_HEIGHT_M", "1.05"))
    spawn_z = OBJECT_SPAWN_Z_BY_KEY.get(model_key, 0.0)
    center_z = height / 2.0 - spawn_z
    size_x, size_y = footprint
    return f"""
      <collision name="navigation_lidar_blocker">
        <pose>0 0 {center_z:.3f} 0 0 0</pose>
        <laser_retro>1000.0</laser_retro>
        <geometry><box><size>{size_x:.3f} {size_y:.3f} {height:.3f}</size></box></geometry>
        <surface>
          <contact>
            <collide_without_contact>false</collide_without_contact>
            <collide_without_contact_bitmask>1</collide_without_contact_bitmask>
          </contact>
          <friction>
            <ode>
              <mu>1.0</mu>
              <mu2>1.0</mu2>
            </ode>
          </friction>
          <bounce>
            <restitution_coefficient>0.0</restitution_coefficient>
            <threshold>100000.0</threshold>
          </bounce>
        </surface>
      </collision>"""


def _distance(left: dict[str, float], right: dict[str, float]) -> float:
    return math.hypot(float(left["x"]) - float(right["x"]), float(left["y"]) - float(right["y"]))


def _yaw_to_q(yaw: float) -> tuple[float, float]:
    return math.sin(yaw / 2.0), math.cos(yaw / 2.0)


def _shell_quote(value: str) -> str:
    return "'" + value.replace("'", "'\"'\"'") + "'"


def _self_avoiding_pkill_pattern(pattern: str) -> str:
    """Keep pkill -f from matching the shell that contains the pattern text."""

    for index, char in enumerate(pattern):
        if char.isalnum():
            return f"{pattern[:index]}[{char}]{pattern[index + 1 :]}"
    return pattern
