from __future__ import annotations

import threading
from types import SimpleNamespace

import numpy as np

from jackal_kg_agent.models import Frontier, FrontierStatus, Pose, RobotState
from jackal_kg_agent.robot import (
    Ros2GazeboRobotAdapter,
    _combine_frontiers,
    _coverage_waypoints_from_occupancy_grid,
    _frontiers_from_occupancy_grid,
    _point_cloud2_to_json,
    _scan_viewpoints_from_lidar,
    _select_primary_odom_topic,
    _shorten_recovery_frontiers,
)


def test_frontiers_from_occupancy_grid_clusters_unknown_boundary():
    width = 8
    height = 8
    data = [-1] * (width * height)
    for y in range(1, 6):
        for x in range(1, 5):
            data[y * width + x] = 0
    message = SimpleNamespace(
        data=data,
        info=SimpleNamespace(
            width=width,
            height=height,
            resolution=0.5,
            origin=SimpleNamespace(position=SimpleNamespace(x=-1.0, y=-2.0)),
        ),
    )

    frontiers = _frontiers_from_occupancy_grid(message, Pose(x=0.0, y=0.0))

    assert frontiers
    assert frontiers[0].information_gain > 0.0
    assert frontiers[0].pose_map.x > -1.0
    assert frontiers[0].frontier_type == "occupancy_grid_frontier"
    assert frontiers[0].cluster_size_cells is not None
    assert frontiers[0].path_cost is not None


def test_frontiers_from_occupancy_grid_can_represent_costmap_frontiers():
    width = 8
    height = 8
    data = [-1] * (width * height)
    for y in range(1, 6):
        for x in range(1, 5):
            data[y * width + x] = 0
    message = SimpleNamespace(
        data=data,
        info=SimpleNamespace(
            width=width,
            height=height,
            resolution=0.5,
            origin=SimpleNamespace(position=SimpleNamespace(x=-1.0, y=-2.0)),
        ),
    )

    frontiers = _frontiers_from_occupancy_grid(
        message,
        Pose(x=0.0, y=0.0),
        id_prefix="local_costmap_frontier",
        source="nav2_local_costmap",
        frontier_type="costmap_frontier",
        semantic_novelty=0.3,
    )

    assert frontiers
    assert frontiers[0].id.startswith("local_costmap_frontier_")
    assert frontiers[0].frontier_type == "costmap_frontier"
    assert frontiers[0].semantic_novelty == 0.3
    assert frontiers[0].metadata["source"] == "nav2_local_costmap"


def test_coverage_waypoints_from_known_occupancy_grid():
    width = 24
    height = 24
    data = [0] * (width * height)
    message = SimpleNamespace(
        data=data,
        info=SimpleNamespace(
            width=width,
            height=height,
            resolution=0.5,
            origin=SimpleNamespace(position=SimpleNamespace(x=-6.0, y=-6.0)),
        ),
    )

    waypoints = _coverage_waypoints_from_occupancy_grid(message, Pose(x=0.0, y=0.0))

    assert waypoints
    assert waypoints[0].id.startswith("map_search_waypoint_")
    assert "coverage_region" in waypoints[0].metadata
    assert "coverage_sweep_priority" in waypoints[0].metadata


def test_coverage_waypoint_ids_are_grid_stable_across_robot_pose(monkeypatch):
    monkeypatch.setenv("JACKAL_COVERAGE_MIN_DISTANCE_M", "0")
    monkeypatch.setenv("JACKAL_COVERAGE_MAX_DISTANCE_M", "0")
    monkeypatch.setenv("JACKAL_MAX_COVERAGE_WAYPOINTS", "400")
    width = 18
    height = 18
    data = [0] * (width * height)
    message = SimpleNamespace(
        data=data,
        info=SimpleNamespace(
            width=width,
            height=height,
            resolution=0.5,
            origin=SimpleNamespace(position=SimpleNamespace(x=-4.5, y=-4.5)),
        ),
    )

    first = _coverage_waypoints_from_occupancy_grid(message, Pose(x=0.0, y=0.0))
    second = _coverage_waypoints_from_occupancy_grid(message, Pose(x=2.0, y=1.0))

    assert {frontier.id for frontier in first} == {frontier.id for frontier in second}
    assert all("coverage_grid_cell" in frontier.metadata for frontier in first)


def test_coverage_waypoints_can_be_limited_to_map_roi(monkeypatch):
    monkeypatch.setenv("JACKAL_COVERAGE_MIN_DISTANCE_M", "0")
    monkeypatch.setenv("JACKAL_COVERAGE_MAX_DISTANCE_M", "0")
    monkeypatch.setenv("JACKAL_MAX_COVERAGE_WAYPOINTS", "400")
    monkeypatch.setenv("JACKAL_COVERAGE_MIN_Y_M", "-1.0")
    monkeypatch.setenv("JACKAL_COVERAGE_MAX_Y_M", "1.0")
    width = 18
    height = 18
    data = [0] * (width * height)
    message = SimpleNamespace(
        data=data,
        info=SimpleNamespace(
            width=width,
            height=height,
            resolution=0.5,
            origin=SimpleNamespace(position=SimpleNamespace(x=-4.5, y=-4.5)),
        ),
    )

    waypoints = _coverage_waypoints_from_occupancy_grid(message, Pose(x=0.0, y=0.0))

    assert waypoints
    assert all(-1.0 <= frontier.pose_map.y <= 1.0 for frontier in waypoints)


def test_coverage_waypoints_can_prefer_local_expansion_ring(monkeypatch):
    monkeypatch.setenv("JACKAL_COVERAGE_STRIDE_M", "0.5")
    monkeypatch.setenv("JACKAL_COVERAGE_MIN_DISTANCE_M", "0")
    monkeypatch.setenv("JACKAL_COVERAGE_MAX_DISTANCE_M", "0")
    monkeypatch.setenv("JACKAL_COVERAGE_IDEAL_DISTANCE_M", "4.0")
    width = 32
    height = 32
    data = [0] * (width * height)
    message = SimpleNamespace(
        data=data,
        info=SimpleNamespace(
            width=width,
            height=height,
            resolution=0.5,
            origin=SimpleNamespace(position=SimpleNamespace(x=-8.0, y=-8.0)),
        ),
    )

    waypoints = _coverage_waypoints_from_occupancy_grid(message, Pose(x=0.0, y=0.0))

    assert waypoints
    assert abs(waypoints[0].path_cost - 4.0) <= 0.5


def test_coverage_waypoints_encode_northwest_sweep_priority(monkeypatch):
    monkeypatch.setenv("JACKAL_COVERAGE_STRIDE_M", "1.0")
    monkeypatch.setenv("JACKAL_COVERAGE_MIN_DISTANCE_M", "0")
    monkeypatch.setenv("JACKAL_COVERAGE_MAX_DISTANCE_M", "0")
    monkeypatch.setenv("JACKAL_COVERAGE_IDEAL_DISTANCE_M", "0")
    monkeypatch.setenv("JACKAL_COVERAGE_PREFER_FAR", "0")
    monkeypatch.setenv("JACKAL_COVERAGE_REGION_SIZE_M", "2.0")
    monkeypatch.setenv("JACKAL_MAX_COVERAGE_WAYPOINTS", "400")
    width = 24
    height = 24
    data = [0] * (width * height)
    message = SimpleNamespace(
        data=data,
        info=SimpleNamespace(
            width=width,
            height=height,
            resolution=0.5,
            origin=SimpleNamespace(position=SimpleNamespace(x=-6.0, y=-6.0)),
        ),
    )

    waypoints = _coverage_waypoints_from_occupancy_grid(message, Pose(x=0.0, y=0.0))
    northwest = max(waypoints, key=lambda item: item.metadata["coverage_sweep_priority"])
    south_end = min(waypoints, key=lambda item: item.metadata["coverage_sweep_priority"])

    assert northwest.pose_map.y > south_end.pose_map.y
    assert northwest.metadata["coverage_sweep_rank"] < south_end.metadata["coverage_sweep_rank"]


def test_scan_viewpoints_from_lidar_create_local_mapless_goals(monkeypatch):
    monkeypatch.setenv("JACKAL_MAPLESS_MAX_VIEWPOINTS", "3")
    scan_points = [
        [3.2, 0.0],
        [2.4, 1.0],
        [1.0, -2.6],
        [-2.0, 0.0],
    ]

    frontiers = _scan_viewpoints_from_lidar(scan_points, Pose(x=1.0, y=2.0, yaw=0.5))

    assert len(frontiers) == 3
    assert frontiers[0].id.startswith("scan_viewpoint_")
    assert frontiers[0].frontier_type == "lidar_viewpoint"
    assert frontiers[0].path_cost is not None
    assert frontiers[0].pose_map.distance_xy(Pose(x=1.0, y=2.0)) > 0.7
    assert all(
        frontier.place_id and frontier.place_id.startswith("scan_viewpoint_")
        for frontier in frontiers
    )


def test_shorten_recovery_frontiers_limits_local_control_step(monkeypatch):
    monkeypatch.setenv("JACKAL_SENSOR_RECOVERY_STEP_M", "0.75")
    robot_pose = Pose(x=1.0, y=2.0, yaw=0.0)
    frontiers = _scan_viewpoints_from_lidar([[3.2, 0.0]], robot_pose)

    shortened = _shorten_recovery_frontiers(frontiers, robot_pose)

    assert abs(shortened[0].pose_map.distance_xy(robot_pose) - 0.75) < 1e-6
    assert shortened[0].path_cost == 0.75
    assert shortened[0].metadata["recovery_original_distance_m"] > 0.75


def test_combine_frontiers_preserves_costmap_priority(monkeypatch):
    monkeypatch.setenv("JACKAL_MAPLESS_COMBINED_MAX_FRONTIERS", "2")
    left = [
        Frontier(
            id="costmap_0",
            pose_map=Pose(x=1.0, y=0.0),
            information_gain=1.0,
            frontier_type="costmap_frontier",
        )
    ]
    right = _scan_viewpoints_from_lidar([[3.0, 0.0], [2.5, 1.0]], Pose(x=0.0, y=0.0))

    combined = _combine_frontiers(left, right)

    assert len(combined) == 2
    assert combined[0].frontier_type == "costmap_frontier"


def test_ros2_slam_frontiers_include_lidar_recovery_goals(monkeypatch):
    monkeypatch.setenv("JACKAL_SLAM_COMBINE_LIDAR_FRONTIERS", "1")
    width = 8
    height = 8
    data = [-1] * (width * height)
    for y in range(1, 6):
        for x in range(1, 5):
            data[y * width + x] = 0
    message = SimpleNamespace(
        data=data,
        info=SimpleNamespace(
            width=width,
            height=height,
            resolution=0.5,
            origin=SimpleNamespace(position=SimpleNamespace(x=-1.0, y=-2.0)),
        ),
    )
    adapter = object.__new__(Ros2GazeboRobotAdapter)
    adapter._scenario_frontiers = []
    adapter.mapless_planning = False
    adapter._latest_map = message
    adapter._latest_scan_points = [[3.2, 0.0], [2.8, 0.8]]
    adapter._state = RobotState(robot_id="j100_kg", pose=Pose(x=0.0, y=0.0))
    adapter._runtime_frontier_status = {}

    frontiers = adapter.frontiers()

    frontier_types = {frontier.frontier_type for frontier in frontiers}
    assert "occupancy_grid_frontier" in frontier_types
    assert "lidar_viewpoint" in frontier_types


def test_ros2_runtime_frontier_status_skips_failed_sensor_recovery_goal():
    adapter = object.__new__(Ros2GazeboRobotAdapter)
    adapter._scenario_frontiers = []
    adapter._runtime_frontier_status = {}

    frontiers = [
        Frontier(id="scan_viewpoint_00", pose_map=Pose(x=1.0, y=0.0), information_gain=1.0),
        Frontier(id="scan_viewpoint_01", pose_map=Pose(x=0.0, y=1.0), information_gain=1.0),
    ]

    adapter.mark_frontier_status("sensor_recovery_scan_viewpoint_00", FrontierStatus.UNREACHABLE)
    filtered = adapter._apply_runtime_frontier_status(frontiers)

    assert [frontier.id for frontier in filtered] == ["scan_viewpoint_01"]


def test_ros2_prepare_for_episode_reset_preserves_visual_cache_by_default():
    adapter = object.__new__(Ros2GazeboRobotAdapter)
    adapter._cancel_navigation = False
    adapter._current_nav2_goal = object()
    adapter._state = RobotState(robot_id="j100_kg", pose=Pose(x=9.0, y=9.0), active_goal="old")
    adapter._scenario_frontiers = [
        Frontier(id="old_frontier", pose_map=Pose(x=1.0, y=0.0), information_gain=1.0)
    ]
    adapter._runtime_frontier_status = {"scan_viewpoint_00": (FrontierStatus.UNREACHABLE, 1.0)}
    adapter._latest_map = object()
    adapter._latest_global_costmap = object()
    adapter._latest_local_costmap = object()
    adapter._latest_point_cloud = {"points": [[1, 2, 3]]}
    adapter._latest_point_clouds = {"topic": {"points": [[1, 2, 3]]}}
    adapter._received_odom_event = threading.Event()
    adapter._received_map_event = threading.Event()
    adapter._received_odom_event.set()
    adapter._received_map_event.set()
    target_pose = Pose(x=2.0, y=-7.0, yaw=0.5)
    adapter.set_pose = lambda pose: setattr(
        adapter, "_state", RobotState(robot_id="j100_kg", pose=pose)
    )

    adapter.prepare_for_episode_reset(target_pose)

    assert adapter._cancel_navigation is True
    assert adapter._current_nav2_goal is None
    assert adapter._state.active_goal is None
    assert adapter._state.pose == target_pose
    assert adapter._scenario_frontiers == []
    assert adapter._runtime_frontier_status == {}
    assert adapter._latest_map is not None
    assert adapter._latest_global_costmap is None
    assert adapter._latest_local_costmap is None
    assert adapter._latest_point_cloud is not None
    assert adapter._latest_point_clouds != {}
    assert not adapter._received_odom_event.is_set()
    assert not adapter._received_map_event.is_set()


def test_ros2_prepare_for_episode_reset_can_clear_visual_cache(monkeypatch):
    monkeypatch.setenv("JACKAL_CLEAR_VISUAL_CACHE_ON_RESET", "1")
    adapter = object.__new__(Ros2GazeboRobotAdapter)
    adapter._cancel_navigation = False
    adapter._current_nav2_goal = object()
    adapter._state = RobotState(robot_id="j100_kg", pose=Pose(x=9.0, y=9.0), active_goal="old")
    adapter._scenario_frontiers = []
    adapter._runtime_frontier_status = {}
    adapter._latest_map = object()
    adapter._latest_global_costmap = object()
    adapter._latest_local_costmap = object()
    adapter._latest_point_cloud = {"points": [[1, 2, 3]]}
    adapter._latest_point_clouds = {"topic": {"points": [[1, 2, 3]]}}
    adapter._received_odom_event = threading.Event()
    adapter._received_map_event = threading.Event()
    adapter.set_pose = lambda pose: setattr(
        adapter, "_state", RobotState(robot_id="j100_kg", pose=pose)
    )

    adapter.prepare_for_episode_reset(Pose(x=2.0, y=-7.0, yaw=0.5))

    assert adapter._latest_map is None
    assert adapter._latest_point_cloud is None
    assert adapter._latest_point_clouds == {}


def test_ros2_latest_point_cloud_prefers_world_cloud():
    adapter = object.__new__(Ros2GazeboRobotAdapter)
    adapter.point_cloud_topics = [
        "/j100_kg/sensors/camera_0/points",
        "/j100_kg/rtabmap/cloud_map",
    ]
    camera_cloud = {
        "frame_id": "camera_0_link",
        "sampled_count": 3,
        "points": [[0.1, 0.0, 0.2]],
    }
    world_cloud = {
        "frame_id": "map",
        "sampled_count": 3,
        "points": [[1.0, 2.0, 0.2]],
    }
    adapter._latest_point_cloud = camera_cloud
    adapter._latest_point_clouds = {
        "/j100_kg/sensors/camera_0/points": camera_cloud,
        "/j100_kg/rtabmap/cloud_map": world_cloud,
    }

    assert adapter.latest_point_cloud() is world_cloud


def test_primary_odom_topic_prefers_filtered_pose_source():
    assert (
        _select_primary_odom_topic(
            ["/j100_kg/platform/odom", "/j100_kg/platform/odom/filtered", "/odom"]
        )
        == "/j100_kg/platform/odom/filtered"
    )
    assert _select_primary_odom_topic(["/odom", "/wheel_odom"]) == "/odom"


def test_point_cloud_json_filters_unusable_height_outliers():
    message = SimpleNamespace(
        header=SimpleNamespace(stamp=SimpleNamespace(sec=1, nanosec=2), frame_id="map"),
        width=5,
        height=1,
    )

    class Reader:
        @staticmethod
        def read_points_numpy(message, field_names, skip_nans):
            _ = (message, field_names, skip_nans)
            return np.array(
                [
                    [0.0, 0.0, -0.3],
                    [1.0, 0.0, 0.2],
                    [2.0, 0.0, 1.4],
                    [3.0, 0.0, 2.7],
                    [4.0, 0.0, 0.8],
                ],
                dtype=np.float32,
            )

    cloud = _point_cloud2_to_json(
        message,
        Reader,
        source_topic="/j100_kg/rtabmap/cloud_map",
        max_points=10,
        voxel_size=0.0,
        max_range_m=10.0,
        min_z_m=-0.1,
        max_z_m=2.4,
    )

    assert cloud["frame_id"] == "map"
    assert cloud["sampled_count"] == 3
    assert np.allclose(cloud["points"], [[1.0, 0.0, 0.2], [2.0, 0.0, 1.4], [4.0, 0.0, 0.8]])
