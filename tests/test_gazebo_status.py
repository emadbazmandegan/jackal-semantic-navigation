import math
import random
from pathlib import Path

import pytest

from jackal_kg_agent.gazebo import (
    BENCHMARK_MODEL_NAMES,
    OBJECT_AISLES,
    OBJECT_CATALOG,
    GazeboSimInspector,
    _benchmark_duplicate_model_names,
    _is_benchmark_model_name,
    _write_benchmark_models,
    build_cross_aisle_scenario,
)


def test_gazebo_status_reports_assets(monkeypatch):
    monkeypatch.setenv("JACKAL_SIM_WORLD_PROFILE", "clearpath_warehouse")
    status = GazeboSimInspector(Path.cwd()).status()

    assert status["world"].endswith("clearpath_gz/worlds/warehouse.sdf")
    assert status["world_profile"] == "clearpath_warehouse"
    assert status["model"] == "Generated Clearpath J100 from clearpath/robot.yaml"
    assert status["map"].endswith("clearpath_nav2_demos/maps/warehouse.yaml")
    assert status["bringup_command"] == "./scripts/bringup_clearpath_gazebo.sh"


def test_gazebo_status_reports_husarion_office(monkeypatch):
    monkeypatch.setenv("JACKAL_SIM_WORLD_PROFILE", "husarion_office")
    monkeypatch.delenv("JACKAL_GAZEBO_WORLD_PATH", raising=False)
    monkeypatch.delenv("JACKAL_NAV2_MAP", raising=False)

    status = GazeboSimInspector(Path.cwd()).status()

    assert status["world"].endswith("third_party/husarion_gz_worlds/worlds/husarion_office.sdf")
    assert status["world_profile"] == "husarion_office"
    assert status["world_name"] == "husarion_office"
    assert status["map"] is None
    assert status["map_source"] == "slam_toolbox"
    assert status["planning_mode"] == "slam_frontier"
    assert any(world["id"] == "husarion_office" for world in status["available_worlds"])


def test_gazebo_status_reports_mapless_planning(monkeypatch):
    monkeypatch.setenv("JACKAL_SIM_WORLD_PROFILE", "clearpath_warehouse")
    monkeypatch.setenv("JACKAL_MAPLESS_PLANNING", "1")
    monkeypatch.setenv("JACKAL_USE_NAV2", "0")

    status = GazeboSimInspector(Path.cwd()).status()

    assert status["planning_mode"] == "mapless_vlm_lidar"
    assert status["navigation_mode"] == "local_velocity_waypoints"
    assert status["map"] is None
    assert status["map_metadata"] is None


def test_gazebo_status_reports_mapless_nav2_hybrid(monkeypatch):
    monkeypatch.setenv("JACKAL_SIM_WORLD_PROFILE", "clearpath_warehouse")
    monkeypatch.setenv("JACKAL_MAPLESS_PLANNING", "1")
    monkeypatch.setenv("JACKAL_USE_NAV2", "1")

    status = GazeboSimInspector(Path.cwd()).status()

    assert status["planning_mode"] == "mapless_vlm_lidar"
    assert status["navigation_mode"] == "nav2_local_waypoints"
    assert status["map"] is None
    assert "Nav2" in status["note"]


def test_navigation_restart_command_matches_planning_mode(monkeypatch):
    inspector = GazeboSimInspector(Path.cwd())
    monkeypatch.setenv("JACKAL_MAPLESS_PLANNING", "0")
    monkeypatch.setenv("JACKAL_MAP_SOURCE", "slam_toolbox")

    assert inspector._navigation_restart_command() == "./scripts/bringup_clearpath_slam_nav2.sh"

    monkeypatch.setenv("JACKAL_MAPLESS_PLANNING", "1")
    assert inspector._navigation_restart_command() == "./scripts/bringup_clearpath_nav2.sh"

    monkeypatch.setenv("JACKAL_MAPLESS_PLANNING", "0")
    monkeypatch.setenv("JACKAL_MAP_SOURCE", "prebuilt_map")
    assert inspector._navigation_restart_command() == "./scripts/bringup_clearpath_nav2.sh"


def test_benchmark_model_cleanup_matches_gazebo_renamed_duplicates():
    assert _is_benchmark_model_name("kg_target_red_backpack")
    assert _is_benchmark_model_name("kg_target_red_backpack_0")
    assert _is_benchmark_model_name("kg_black_backpack_distractor_12")
    assert not _is_benchmark_model_name("kg_target_red_backpack_extra")
    assert not _is_benchmark_model_name("j100_kg/robot")
    assert not _is_benchmark_model_name("warehouse")


def test_benchmark_duplicate_model_names_groups_auto_renamed_models():
    duplicates = _benchmark_duplicate_model_names(
        {
            "j100_kg/robot",
            "kg_target_red_backpack",
            "kg_target_red_backpack_0",
            "kg_white_cup_2",
            "warehouse",
        }
    )

    assert duplicates == [
        "kg_target_red_backpack",
        "kg_target_red_backpack_0",
        "kg_white_cup_2",
    ]


def test_direct_reset_cleanup_removes_all_benchmark_model_names(monkeypatch):
    monkeypatch.setenv("JACKAL_GAZEBO_REMOVE_DIRECT_ATTEMPTS", "1")
    monkeypatch.setenv("JACKAL_GAZEBO_REMOVE_SETTLE_S", "0")
    inspector = GazeboSimInspector(Path.cwd())
    removed: list[str] = []
    monkeypatch.setattr(
        inspector, "_remove_model", lambda world, model_name: removed.append(model_name)
    )

    inspector._remove_expected_benchmark_models(
        "warehouse",
        [{"model_name": "kg_orange_traffic_cone"}],
        reset_workers=1,
    )

    assert set(BENCHMARK_MODEL_NAMES).issubset(set(removed))
    assert "kg_target_stop_sign" in removed


def test_generated_object_models_include_lidar_navigation_blockers(tmp_path):
    import xml.etree.ElementTree as ET

    models = _write_benchmark_models(tmp_path, Path.cwd())

    for item in OBJECT_CATALOG:
        path = models[item["model_key"]]
        root = ET.fromstring(path.read_text(encoding="utf-8"))
        blockers = root.findall(".//collision[@name='navigation_lidar_blocker']")
        assert len(blockers) == 1, item["model_key"]
        blocker = blockers[0]
        assert blocker.findtext("laser_retro") == "1000.0"
        pose = [float(value) for value in blocker.findtext("pose", "").split()]
        size = [float(value) for value in blocker.findtext("geometry/box/size", "").split()]
        world_bottom_z = float(item["spawn_z"]) + pose[2] - size[2] / 2.0
        world_top_z = float(item["spawn_z"]) + pose[2] + size[2] / 2.0
        assert world_bottom_z == pytest.approx(0.0, abs=0.02)
        assert world_top_z >= 1.0


def test_cross_aisle_scenario_keeps_target_far_from_robot():
    for seed in range(20):
        scenario = build_cross_aisle_scenario(
            rng=random.Random(seed),
            min_robot_target_distance_m=6.0,
        )

        assert scenario["robot_spawn"]["aisle_id"] != scenario["target_aisle_id"]
        assert scenario["constraints"]["actual_robot_target_distance_m"] >= 6.0
        assert scenario["constraints"]["robot_start_count"] == 3
        assert scenario["constraints"]["object_count"] == 10
        assert scenario["constraints"]["yolo_known_count"] == 7
        assert scenario["constraints"]["vlm_open_vocab_count"] == 2
        assert scenario["constraints"]["truth_used_by_robot"] is False
        assert scenario["objects"][0]["role"] == "target"
        labels = {item["label"] for item in scenario["objects"]}
        assert {
            "red backpack",
            "black backpack",
            "stop sign",
            "yellow hard hat",
            "orange traffic cone",
        } <= labels
        positions = [
            (round(item["pose"]["x"], 2), round(item["pose"]["y"], 2))
            for item in scenario["objects"]
        ]
        assert len(set(positions)) == len(positions)

        target = scenario["objects"][0]["pose"]
        robot = scenario["robot_spawn"]["pose"]
        front_x = math.sin(target["yaw"])
        front_y = -math.cos(target["yaw"])
        to_robot_x = robot["x"] - target["x"]
        to_robot_y = robot["y"] - target["y"]
        distance = math.hypot(to_robot_x, to_robot_y)
        assert distance > 0
        alignment = (front_x * to_robot_x + front_y * to_robot_y) / distance
        assert alignment > 0.70


def test_northwest_warehouse_object_points_stay_on_visible_aisle_side():
    for pose in OBJECT_AISLES["northwest_pick_aisle"]:
        assert -8.2 <= pose["x"] <= -7.4
        assert 9.0 <= pose["y"] <= 11.2
