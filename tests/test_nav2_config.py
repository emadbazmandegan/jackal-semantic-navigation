from __future__ import annotations

from pathlib import Path

import yaml


def _load_config(name: str) -> dict:
    path = Path("robot_ws/src/jackal_gazebo_sim/config") / name
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def test_slam_nav2_uses_padded_jackal_footprint_and_scene_obstacles():
    config = _load_config("j100_slam_nav2.yaml")
    local = config["local_costmap"]["local_costmap"]["ros__parameters"]
    global_costmap = config["global_costmap"]["global_costmap"]["ros__parameters"]
    planner = config["planner_server"]["ros__parameters"]["GridBased"]
    controller = config["controller_server"]["ros__parameters"]["FollowPath"]

    assert "[0.36, 0.30]" in local["footprint"]
    assert local["footprint_padding"] == 0.06
    assert "camera_points" in local["voxel_layer"]["observation_sources"]
    assert local["inflation_layer"]["inflation_radius"] >= 1.0
    assert "[0.36, 0.30]" in global_costmap["footprint"]
    assert "camera_points" in global_costmap["obstacle_layer"]["observation_sources"]
    assert planner["allow_unknown"] is False
    assert controller["BaseObstacle.scale"] >= 0.1


def test_mapless_nav2_uses_padded_jackal_footprint_and_depth_obstacles():
    config = _load_config("j100_mapless_nav2.yaml")
    local = config["local_costmap"]["local_costmap"]["ros__parameters"]
    global_costmap = config["global_costmap"]["global_costmap"]["ros__parameters"]

    assert "[0.36, 0.30]" in local["footprint"]
    assert local["footprint_padding"] == 0.06
    assert "camera_points" in local["voxel_layer"]["observation_sources"]
    assert "[0.36, 0.30]" in global_costmap["footprint"]
    assert "camera_points" in global_costmap["obstacle_layer"]["observation_sources"]
