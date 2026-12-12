from __future__ import annotations

import asyncio
import atexit
import math
import os
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from jackal_kg_agent.events import EventBus
from jackal_kg_agent.models import (
    Frontier,
    FrontierStatus,
    JoystickCommand,
    Pose,
    RobotMode,
    RobotState,
)
from jackal_kg_agent.simulation import SimulatedWorld


@dataclass
class _StaticPosition:
    x: float
    y: float


@dataclass
class _StaticOrigin:
    position: _StaticPosition


@dataclass
class _StaticGridInfo:
    width: int
    height: int
    resolution: float
    origin: _StaticOrigin


class _StaticOccupancyGrid:
    def __init__(
        self,
        *,
        width: int,
        height: int,
        resolution: float,
        origin_x: float,
        origin_y: float,
        data: list[int],
    ) -> None:
        self.info = _StaticGridInfo(
            width=width,
            height=height,
            resolution=resolution,
            origin=_StaticOrigin(position=_StaticPosition(x=origin_x, y=origin_y)),
        )
        self.data = data


class RobotAdapter(Protocol):
    def state(self) -> RobotState: ...
    def frontiers(self) -> list[Frontier]: ...
    async def estimate_frontier_costs(self, frontiers: list[Frontier]) -> list[Frontier]: ...
    def latest_camera_jpeg(self) -> bytes | None: ...
    def latest_occupancy_grid(self) -> dict[str, Any] | None: ...
    def latest_point_cloud(self) -> dict[str, Any] | None: ...
    async def navigate_to_pose(self, pose: Pose, goal_id: str) -> bool: ...
    async def active_scan(self, degrees: int = 360) -> None: ...
    async def cancel_navigation(self) -> None: ...
    async def publish_zero_velocity(self) -> None: ...
    async def joystick(self, command: JoystickCommand) -> RobotState: ...
    def prepare_for_episode_reset(
        self, pose: Pose, *, clear_visual_cache: bool | None = None
    ) -> None: ...
    def wait_for_navigation_ready(self, timeout_s: float = 30.0) -> bool: ...
    def wait_for_reset_streams(self, timeout_s: float = 15.0) -> dict[str, Any]: ...


class SimulatedRobotAdapter:
    def __init__(
        self,
        world: SimulatedWorld,
        *,
        event_bus: EventBus | None = None,
        step_delay_s: float = 0.02,
    ) -> None:
        self.world = world
        self.event_bus = event_bus
        self._state = RobotState(
            robot_id=world.robot_id,
            pose=world.start_pose,
            mode=RobotMode.MANUAL,
            battery=1.0,
        )
        self._cancel_navigation = False
        self._navigation_lock = asyncio.Lock()
        self.step_delay_s = step_delay_s

    def state(self) -> RobotState:
        return self._state.model_copy(deep=True)

    def frontiers(self) -> list[Frontier]:
        return [frontier.model_copy(deep=True) for frontier in self.world.frontiers]

    async def estimate_frontier_costs(self, frontiers: list[Frontier]) -> list[Frontier]:
        robot_pose = self.state().pose
        estimated = []
        for frontier in frontiers:
            copy = frontier.model_copy(deep=True)
            copy.path_cost = round(robot_pose.distance_xy(copy.pose_map), 4)
            copy.nav2_reachable = True
            copy.safety_risk = max(0.0, copy.safety_risk)
            copy.metadata = {
                **copy.metadata,
                "path_cost_source": "simulation_euclidean",
                "safety_risk_source": "simulation",
            }
            estimated.append(copy)
        return estimated

    def latest_camera_jpeg(self) -> bytes | None:
        return None

    def latest_occupancy_grid(self) -> dict[str, Any] | None:
        return None

    def latest_point_cloud(self) -> dict[str, Any] | None:
        return None

    def set_pose(self, pose: Pose) -> None:
        self._state.pose = pose

    def prepare_for_episode_reset(
        self, pose: Pose, *, clear_visual_cache: bool | None = None
    ) -> None:
        _ = clear_visual_cache
        self._state.pose = pose
        self._cancel_navigation = True
        self._state.active_goal = None

    def wait_for_navigation_ready(self, timeout_s: float = 30.0) -> bool:
        _ = timeout_s
        return True

    def mark_frontier_status(self, frontier_id: str, status: FrontierStatus) -> None:
        for frontier in self.world.frontiers:
            if frontier.id == frontier_id:
                frontier.status = status
                return

    async def navigate_to_pose(self, pose: Pose, goal_id: str) -> bool:
        async with self._navigation_lock:
            if self._state.estop_active:
                return False
            self._cancel_navigation = False
            self._state.mode = RobotMode.AUTONOMOUS
            self._state.active_goal = goal_id
            start = self._state.pose
            distance = max(start.distance_xy(pose), 0.1)
            steps = max(4, min(60, int(distance / 0.15)))
            for index in range(1, steps + 1):
                if self._cancel_navigation or self._state.estop_active:
                    await self.publish_zero_velocity()
                    return False
                fraction = index / steps
                self._state.pose = Pose(
                    x=start.x + (pose.x - start.x) * fraction,
                    y=start.y + (pose.y - start.y) * fraction,
                    z=start.z + (pose.z - start.z) * fraction,
                    yaw=math.atan2(pose.y - start.y, pose.x - start.x)
                    if distance > 0
                    else pose.yaw,
                )
                await self._publish_state()
                await asyncio.sleep(self.step_delay_s)
            self._state.pose = pose
            self._state.active_goal = None
            await self._publish_state()
            return True

    async def active_scan(self, degrees: int = 360) -> None:
        if self._state.estop_active:
            return
        turns = max(4, degrees // 45)
        start_yaw = self._state.pose.yaw
        for step in range(1, turns + 1):
            if self._cancel_navigation or self._state.estop_active:
                break
            self._state.pose.yaw = start_yaw + (math.radians(degrees) * step / turns)
            await self._publish_state()
            await asyncio.sleep(self.step_delay_s)

    async def cancel_navigation(self) -> None:
        self._cancel_navigation = True
        self._state.active_goal = None
        await self.publish_zero_velocity()

    async def publish_zero_velocity(self) -> None:
        if self._state.mode != RobotMode.ESTOP:
            self._state.mode = RobotMode.MANUAL
        await self._publish_state()

    async def joystick(self, command: JoystickCommand) -> RobotState:
        if self._state.estop_active:
            self._state.mode = RobotMode.ESTOP
            return self.state()
        self._state.mode = RobotMode.MANUAL
        if not command.deadman:
            await self.publish_zero_velocity()
            return self.state()
        max_linear = float(os.getenv("JACKAL_MAX_LINEAR_VELOCITY_MPS", "2.0"))
        max_angular = float(os.getenv("JACKAL_MAX_ANGULAR_VELOCITY_RADPS", "2.0"))
        linear = max(-max_linear, min(max_linear, command.linear_x))
        angular = max(-max_angular, min(max_angular, command.angular_z))
        dt = 0.1
        yaw = self._state.pose.yaw + angular * dt
        self._state.pose = Pose(
            x=self._state.pose.x + math.cos(yaw) * linear * dt,
            y=self._state.pose.y + math.sin(yaw) * linear * dt,
            z=self._state.pose.z,
            yaw=yaw,
        )
        await self._publish_state()
        return self.state()

    async def estop(self, active: bool) -> RobotState:
        self._state.estop_active = active
        self._state.mode = RobotMode.ESTOP if active else RobotMode.MANUAL
        if active:
            self._cancel_navigation = True
            self._state.active_goal = None
        await self._publish_state()
        return self.state()

    async def _publish_state(self) -> None:
        if self.event_bus:
            await self.event_bus.publish(
                {"type": "robot_state", **self._state.model_dump(mode="json")}
            )


class Ros2GazeboRobotAdapter:
    """ROS 2 adapter for Gazebo Sim bridge topics.

    Joystick commands publish to `/cmd_vel`, odometry updates robot state, and
    autonomous navigation uses Nav2 `NavigateToPose` when available. A bounded
    proportional controller remains as a fallback for bringup diagnostics.
    """

    def __init__(
        self,
        *,
        robot_id: str = "jackal_01",
        cmd_vel_topic: str = "/cmd_vel",
        odom_topics: Sequence[str] | None = None,
        camera_compressed_topic: str | None = None,
        scan_topic: str | None = None,
        point_cloud_topic: str | None = None,
        event_bus: EventBus | None = None,
    ) -> None:
        try:
            import rclpy
            import sensor_msgs_py.point_cloud2 as point_cloud2
            from action_msgs.msg import GoalStatus
            from geometry_msgs.msg import PoseWithCovarianceStamped, TransformStamped, Twist
            from nav2_msgs.action import ComputePathToPose, NavigateToPose
            from nav2_msgs.srv import SetInitialPose
            from nav_msgs.msg import OccupancyGrid, Odometry
            from rclpy.action import ActionClient
            from rclpy.executors import SingleThreadedExecutor
            from rclpy.parameter import Parameter
            from rclpy.qos import QoSDurabilityPolicy, QoSProfile, QoSReliabilityPolicy
            from sensor_msgs.msg import CompressedImage, Image, LaserScan, PointCloud2
            from tf2_msgs.msg import TFMessage
        except ImportError as exc:  # pragma: no cover - requires sourced ROS env
            raise RuntimeError(
                "ROS 2 Python packages are required. Source /opt/ros/humble/setup.bash "
                "and install project dependencies before using JACKAL_AGENT_PROFILE=gazebo."
            ) from exc

        self._rclpy = rclpy
        self._parameter_type = Parameter
        self._action_client_type = ActionClient
        self._executor_type = SingleThreadedExecutor
        self._compute_path_to_pose_type = ComputePathToPose
        self._navigate_to_pose_type = NavigateToPose
        self._set_initial_pose_type = SetInitialPose
        self._goal_status_type = GoalStatus
        self._twist_type = Twist
        self._transform_stamped_type = TransformStamped
        self._initial_pose_type = PoseWithCovarianceStamped
        self._compressed_image_type = CompressedImage
        self._image_type = Image
        self._laser_scan_type = LaserScan
        self._point_cloud2_type = PointCloud2
        self._point_cloud2_reader = point_cloud2
        self._occupancy_grid_type = OccupancyGrid
        self._tf_message_type = TFMessage
        self._map_qos_profile = QoSProfile(
            depth=1,
            reliability=QoSReliabilityPolicy.RELIABLE,
            durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
        )
        self._point_cloud_qos_profile = QoSProfile(
            depth=1,
            reliability=QoSReliabilityPolicy.BEST_EFFORT,
        )
        self._camera_qos_profile = QoSProfile(
            depth=2,
            reliability=QoSReliabilityPolicy.BEST_EFFORT,
        )
        self.event_bus = event_bus
        # Use an adapter-owned ROS context instead of the process-global
        # default.  Benchmark runs create and close runtimes repeatedly; using
        # the global context lets one closed adapter invalidate publishers and
        # action clients that are still in use by another runtime.
        self._context = rclpy.Context()
        rclpy.init(args=None, context=self._context)
        self.node = rclpy.create_node(
            "jackal_kg_agent_gazebo_adapter",
            context=self._context,
        )
        self._executor = SingleThreadedExecutor(context=self._context)
        self._executor.add_node(self.node)
        self.use_sim_time = _env_flag("JACKAL_USE_SIM_TIME", default=True)
        if self.use_sim_time:
            self.node.set_parameters([Parameter("use_sim_time", Parameter.Type.BOOL, True)])
        self._cmd_qos_profile = QoSProfile(
            depth=10,
            reliability=QoSReliabilityPolicy.RELIABLE,
        )
        self.cmd_pub = self.node.create_publisher(Twist, cmd_vel_topic, self._cmd_qos_profile)
        self.initial_pose_topic = os.getenv("JACKAL_INITIALPOSE_TOPIC", "/j100_kg/initialpose")
        self._initial_pose_qos_profile = QoSProfile(
            depth=3,
            reliability=QoSReliabilityPolicy.RELIABLE,
        )
        self.initial_pose_pub = self.node.create_publisher(
            PoseWithCovarianceStamped,
            self.initial_pose_topic,
            self._initial_pose_qos_profile,
        )
        self.initial_pose_service = os.getenv(
            "JACKAL_SET_INITIAL_POSE_SERVICE",
            "/j100_kg/set_initial_pose",
        )
        self.cmd_vel_topic = cmd_vel_topic
        self.odom_topics = list(odom_topics or ["/odom"])
        self.camera_compressed_topic = camera_compressed_topic
        self.camera_raw_topic = os.getenv(
            "JACKAL_CAMERA_RAW_TOPIC",
            "/j100_kg/sensors/camera_0/color/image",
        )
        self.scan_topic = scan_topic
        self.point_cloud_topics = [
            topic.strip() for topic in str(point_cloud_topic or "").split(",") if topic.strip()
        ]
        self.map_topic = os.getenv("JACKAL_MAP_TOPIC", "/j100_kg/map")
        self.global_costmap_topic = os.getenv(
            "JACKAL_GLOBAL_COSTMAP_TOPIC",
            "/j100_kg/global_costmap/costmap",
        )
        self.local_costmap_topic = os.getenv(
            "JACKAL_LOCAL_COSTMAP_TOPIC",
            "/j100_kg/local_costmap/costmap",
        )
        self.tf_topic = os.getenv("JACKAL_TF_TOPIC", "/j100_kg/tf")
        self.map_frame = os.getenv("JACKAL_MAP_FRAME", "map")
        self.odom_frame = os.getenv("JACKAL_ODOM_FRAME", "odom")
        self.base_frame = os.getenv("JACKAL_BASE_FRAME", "base_link")
        self.mapless_planning = _env_flag("JACKAL_MAPLESS_PLANNING", default=False)
        self.use_nav2 = _env_flag("JACKAL_USE_NAV2", default=True)
        self.publish_map_to_odom = _env_flag(
            "JACKAL_PUBLISH_MAP_TO_ODOM", default=not self.use_nav2
        )
        self.nav2_action_name = os.getenv("JACKAL_NAV2_ACTION", "/j100_kg/navigate_to_pose")
        self.nav2_compute_path_action = os.getenv(
            "JACKAL_NAV2_COMPUTE_PATH_ACTION",
            "/j100_kg/compute_path_to_pose",
        )
        self.nav2_path_estimation_enabled = _env_flag(
            "JACKAL_NAV2_PATH_ESTIMATION_ENABLED",
            default=True,
        )
        self.nav2_path_estimation_timeout_s = float(
            os.getenv("JACKAL_NAV2_PATH_ESTIMATION_TIMEOUT_S", "0.8")
        )
        self.nav2_path_estimation_limit = int(os.getenv("JACKAL_NAV2_PATH_ESTIMATION_LIMIT", "6"))
        self.nav2_goal_timeout_s = float(os.getenv("JACKAL_NAV2_GOAL_TIMEOUT_S", "90.0"))
        self.nav2_near_goal_tolerance_m = float(
            os.getenv("JACKAL_NAV2_NEAR_GOAL_TOLERANCE_M", "0.65")
        )
        self.max_linear_velocity_mps = float(os.getenv("JACKAL_MAX_LINEAR_VELOCITY_MPS", "2.0"))
        self.max_angular_velocity_radps = float(
            os.getenv("JACKAL_MAX_ANGULAR_VELOCITY_RADPS", "2.0")
        )
        self.state_publish_interval_s = float(os.getenv("JACKAL_STATE_PUBLISH_INTERVAL_S", "0.10"))
        self.local_control_linear_gain = float(os.getenv("JACKAL_LOCAL_CONTROL_LINEAR_GAIN", "0.8"))
        self.local_control_angular_gain = float(
            os.getenv("JACKAL_LOCAL_CONTROL_ANGULAR_GAIN", "1.8")
        )
        self._latest_camera_jpeg: bytes | None = None
        self._last_camera_encode_s = 0.0
        self._last_camera_error_s = 0.0
        self._latest_scan_points: list[list[float]] = []
        self._latest_point_cloud: dict[str, Any] | None = None
        self._latest_point_clouds: dict[str, dict[str, Any]] = {}
        self._last_point_cloud_parse_s: dict[str, float] = {}
        self._latest_map = None
        self._latest_global_costmap = None
        self._latest_local_costmap = None
        self._map_file_grid = None
        self._map_file_grid_path: str | None = None
        self._received_odom_event = threading.Event()
        self._received_camera_event = threading.Event()
        self._received_scan_event = threading.Event()
        self._received_point_cloud_event = threading.Event()
        self._received_map_event = threading.Event()
        self._received_map_odom_tf_event = threading.Event()
        self._received_odom_base_tf_event = threading.Event()
        self._last_state_publish_s = 0.0
        self._last_joystick_command_s = 0.0
        self._manual_command_active = False
        self._current_nav2_goal = None
        self._adapter_started_s = time.monotonic()
        self.primary_odom_topic = os.getenv(
            "JACKAL_PRIMARY_ODOM_TOPIC",
            _select_primary_odom_topic(self.odom_topics) or "",
        )
        self.odom_fallback_after_s = float(os.getenv("JACKAL_ODOM_FALLBACK_AFTER_S", "1.5"))
        self._last_primary_odom_s = 0.0
        self._last_accepted_odom_topic = ""
        self._authoritative_pose_source = "initial"
        self._pose_override_until_s = 0.0
        self._scenario_frontiers: list[Frontier] = []
        self._runtime_frontier_status: dict[str, tuple[FrontierStatus, float, Pose | None]] = {}
        self._tf_map_odom: Pose | None = Pose(x=0.0, y=0.0, yaw=0.0)
        self._tf_odom_base: Pose | None = None
        self._map_to_odom_override = Pose(x=0.0, y=0.0, yaw=0.0)
        self._last_map_odom_publish_s = 0.0
        self._last_odom_stamp = None
        self._last_odom_stamp_s: float | None = None
        self._last_odom_stamp_by_topic_s: dict[str, float] = {}
        self._last_tf_stamp_s: float | None = None
        self._last_tf_stamp_by_edge_s: dict[tuple[str, str], float] = {}
        self._last_time_jump_s = 0.0
        self._last_time_jump_reason = ""
        self._last_tf_pose_s = 0.0
        for odom_topic in self.odom_topics:
            self.node.create_subscription(
                Odometry,
                odom_topic,
                lambda message, source_topic=odom_topic: self._on_odom(message, source_topic),
                10,
            )
        if self.tf_topic:
            self.node.create_subscription(TFMessage, self.tf_topic, self._on_tf, 50)
            self.tf_pub = self.node.create_publisher(TFMessage, self.tf_topic, 10)
        else:
            self.tf_pub = None
        if camera_compressed_topic:
            self.node.create_subscription(
                CompressedImage,
                camera_compressed_topic,
                self._on_compressed_image,
                self._camera_qos_profile,
            )
        if self.camera_raw_topic:
            self.node.create_subscription(
                Image,
                self.camera_raw_topic,
                self._on_raw_image,
                self._camera_qos_profile,
            )
        if scan_topic:
            self.node.create_subscription(LaserScan, scan_topic, self._on_scan, 10)
        for topic in self.point_cloud_topics:
            qos_profile = (
                self._map_qos_profile
                if topic.endswith("cloud_map")
                else self._point_cloud_qos_profile
            )
            self.node.create_subscription(
                PointCloud2,
                topic,
                lambda message, source_topic=topic: self._on_point_cloud(message, source_topic),
                qos_profile,
            )
        if self.map_topic:
            self.node.create_subscription(
                OccupancyGrid,
                self.map_topic,
                self._on_map,
                self._map_qos_profile,
            )
        if self.global_costmap_topic:
            self.node.create_subscription(
                OccupancyGrid,
                self.global_costmap_topic,
                self._on_global_costmap,
                5,
            )
        if self.local_costmap_topic:
            self.node.create_subscription(
                OccupancyGrid,
                self.local_costmap_topic,
                self._on_local_costmap,
                5,
            )
        self.nav2_client = (
            ActionClient(self.node, NavigateToPose, self.nav2_action_name)
            if self.use_nav2
            else None
        )
        self.compute_path_client = (
            ActionClient(self.node, ComputePathToPose, self.nav2_compute_path_action)
            if self.use_nav2 and self.nav2_path_estimation_enabled
            else None
        )
        self.initial_pose_client = (
            self.node.create_client(SetInitialPose, self.initial_pose_service)
            if self.use_nav2 and self.initial_pose_service
            else None
        )
        self._state = RobotState(robot_id=robot_id, pose=Pose(x=0.0, y=0.0), mode=RobotMode.MANUAL)
        self._cancel_navigation = False
        self._navigation_lock = asyncio.Lock()
        self._stop_event = threading.Event()
        self._spin_thread = threading.Thread(target=self._spin, daemon=True)
        self._watchdog_thread = threading.Thread(target=self._watchdog, daemon=True)
        self._spin_thread.start()
        self._watchdog_thread.start()
        atexit.register(self.close)

    def state(self) -> RobotState:
        self._refresh_tf_pose()
        return self._state.model_copy(deep=True)

    def frontiers(self) -> list[Frontier]:
        if self._scenario_frontiers:
            return self._apply_runtime_frontier_status(self._scenario_frontiers)
        if self.mapless_planning:
            costmap_frontiers: list[Frontier] = []
            if _env_flag("JACKAL_MAPLESS_USE_COSTMAP_FRONTIERS", default=True):
                costmap_frontiers = self._costmap_frontiers()
            scan_frontiers = _scan_viewpoints_from_lidar(self._latest_scan_points, self._state.pose)
            if costmap_frontiers:
                if _env_flag("JACKAL_MAPLESS_COMBINE_LIDAR_FRONTIERS", default=True):
                    return self._apply_runtime_frontier_status(
                        _combine_frontiers(costmap_frontiers, scan_frontiers)
                    )
                return self._apply_runtime_frontier_status(costmap_frontiers)
            if scan_frontiers:
                return self._apply_runtime_frontier_status(scan_frontiers)
            return self._apply_runtime_frontier_status(_local_spoke_viewpoints(self._state.pose))
        if _env_flag("JACKAL_WAREHOUSE_ROUTE_WAYPOINTS_PRIORITY", default=False):
            route_waypoints = _warehouse_route_waypoints(self._state.pose)
            if route_waypoints:
                return self._apply_runtime_frontier_status(route_waypoints)
        if _env_flag("JACKAL_MAP_FILE_COVERAGE_PRIORITY", default=False):
            map_file_waypoints = self._map_file_coverage_frontiers()
            if map_file_waypoints:
                if _env_flag("JACKAL_WAREHOUSE_ROUTE_WAYPOINTS_ENABLED", default=False):
                    map_file_waypoints = _combine_frontiers(
                        _warehouse_route_waypoints(self._state.pose),
                        map_file_waypoints,
                    )
                if _env_flag("JACKAL_MAP_FILE_COMBINE_LIDAR_FRONTIERS", default=True):
                    return self._apply_runtime_frontier_status(
                        _combine_frontiers(map_file_waypoints, self.recovery_frontiers())
                    )
                return self._apply_runtime_frontier_status(map_file_waypoints)
        if self._latest_map is not None:
            frontiers = _frontiers_from_occupancy_grid(self._latest_map, self._state.pose)
            if frontiers:
                if _env_flag("JACKAL_SLAM_COMBINE_LIDAR_FRONTIERS", default=True):
                    return self._apply_runtime_frontier_status(
                        _combine_frontiers(frontiers, self.recovery_frontiers())
                    )
                return self._apply_runtime_frontier_status(frontiers)
            waypoints = _coverage_waypoints_from_occupancy_grid(self._latest_map, self._state.pose)
            if waypoints:
                if _env_flag("JACKAL_SLAM_COMBINE_LIDAR_FRONTIERS", default=True):
                    return self._apply_runtime_frontier_status(
                        _combine_frontiers(waypoints, self.recovery_frontiers())
                    )
                return self._apply_runtime_frontier_status(waypoints)
        map_file_waypoints = self._map_file_coverage_frontiers()
        if map_file_waypoints:
            if _env_flag("JACKAL_WAREHOUSE_ROUTE_WAYPOINTS_ENABLED", default=False):
                map_file_waypoints = _combine_frontiers(
                    _warehouse_route_waypoints(self._state.pose),
                    map_file_waypoints,
                )
            if _env_flag("JACKAL_MAP_FILE_COMBINE_LIDAR_FRONTIERS", default=True):
                return self._apply_runtime_frontier_status(
                    _combine_frontiers(map_file_waypoints, self.recovery_frontiers())
                )
            return self._apply_runtime_frontier_status(map_file_waypoints)
        sensor_frontiers = self.recovery_frontiers()
        if sensor_frontiers:
            return self._apply_runtime_frontier_status(sensor_frontiers)
        if _env_flag("JACKAL_REQUIRE_LIVE_MAP_FRONTIERS", default=False):
            return []
        return self._apply_runtime_frontier_status(
            [
                Frontier(
                    id="gazebo_frontier_lab_entry",
                    pose_map=Pose(x=3.2, y=0.7, yaw=0.2),
                    information_gain=2.8,
                    place_id="lab_room",
                ),
                Frontier(
                    id="gazebo_frontier_hallway_2",
                    pose_map=Pose(x=2.1, y=-2.3, yaw=-0.4),
                    information_gain=1.6,
                    place_id="hallway_2",
                ),
            ]
        )

    def recovery_frontiers(self) -> list[Frontier]:
        """Short, robot-local exploration goals derived from onboard sensors.

        These goals are intentionally independent from Gazebo object truth. They
        give the mission loop a safe fallback when SLAM frontier centroids are
        outside the current Nav2 reachable space after a reset or partial map.
        """
        scan_frontiers = _scan_viewpoints_from_lidar(self._latest_scan_points, self._state.pose)
        if scan_frontiers:
            return _shorten_recovery_frontiers(scan_frontiers, self._state.pose)
        return _shorten_recovery_frontiers(
            _local_spoke_viewpoints(self._state.pose), self._state.pose
        )

    def _costmap_frontiers(self) -> list[Frontier]:
        for message, source, prefix in (
            (self._latest_global_costmap, "nav2_global_costmap", "global_costmap_frontier"),
            (self._latest_local_costmap, "nav2_local_costmap", "local_costmap_frontier"),
        ):
            if message is None:
                continue
            frontiers = _frontiers_from_occupancy_grid(
                message,
                self._state.pose,
                id_prefix=prefix,
                source=source,
                frontier_type="costmap_frontier",
                semantic_novelty=0.3,
            )
            if frontiers:
                return frontiers
        return []

    def _map_file_coverage_frontiers(self) -> list[Frontier]:
        if not _env_flag("JACKAL_MAP_FILE_COVERAGE_ENABLED", default=False):
            return []
        map_yaml = Path(
            os.getenv(
                "JACKAL_NAV2_MAP",
                "/opt/ros/humble/share/clearpath_nav2_demos/maps/warehouse.yaml",
            )
        )
        if not map_yaml.exists():
            return []
        grid = self._load_map_file_grid(map_yaml)
        if grid is None:
            return []
        waypoints = _coverage_waypoints_from_occupancy_grid(
            grid,
            self._state.pose,
            id_prefix="map_file_search_waypoint",
            source="nav2_map_file_coverage",
        )
        for waypoint in waypoints:
            waypoint.frontier_type = "map_file_coverage_waypoint"
            waypoint.metadata = {
                **waypoint.metadata,
                "map_yaml": str(map_yaml),
            }
        return waypoints

    def _load_map_file_grid(self, map_yaml: Path):
        cache_key = str(map_yaml)
        if self._map_file_grid is not None and self._map_file_grid_path == cache_key:
            return self._map_file_grid
        try:
            import yaml
            from PIL import Image
        except ImportError:
            return None
        try:
            metadata = yaml.safe_load(map_yaml.read_text(encoding="utf-8")) or {}
            image_path = Path(str(metadata.get("image", "")))
            if not image_path.is_absolute():
                image_path = map_yaml.parent / image_path
            image = Image.open(image_path).convert("L")
        except Exception:
            return None
        array = np.asarray(image)
        negate = int(metadata.get("negate", 0))
        occupied_thresh = float(metadata.get("occupied_thresh", 0.65))
        free_thresh = float(metadata.get("free_thresh", 0.196))
        normalized = array.astype(np.float32) / 255.0
        occupancy_probability = normalized if negate else 1.0 - normalized
        data = np.full(array.shape, -1, dtype=np.int16)
        data[occupancy_probability > occupied_thresh] = 100
        data[occupancy_probability < free_thresh] = 0
        resolution = float(metadata.get("resolution", 0.05))
        origin = metadata.get("origin") or [0.0, 0.0, 0.0]
        grid = _StaticOccupancyGrid(
            width=int(array.shape[1]),
            height=int(array.shape[0]),
            resolution=resolution,
            origin_x=float(origin[0]),
            origin_y=float(origin[1]),
            data=data.reshape(-1).tolist(),
        )
        self._map_file_grid = grid
        self._map_file_grid_path = cache_key
        return grid

    async def estimate_frontier_costs(self, frontiers: list[Frontier]) -> list[Frontier]:
        robot_pose = self.state().pose
        path_check_ids = {
            id(frontier)
            for frontier in sorted(
                frontiers,
                key=lambda item: robot_pose.distance_xy(item.pose_map),
            )[: self.nav2_path_estimation_limit]
        }
        estimated = []
        for frontier in frontiers:
            copy = frontier.model_copy(deep=True)
            fallback_cost = robot_pose.distance_xy(copy.pose_map)
            copy.path_cost = round(float(copy.path_cost or fallback_cost), 4)
            copy.safety_risk = max(
                copy.safety_risk,
                _costmap_risk_at_pose(self._latest_global_costmap, copy.pose_map),
                _costmap_risk_at_pose(self._latest_local_costmap, copy.pose_map),
            )
            if id(frontier) in path_check_ids:
                nav2_cost = await self._estimate_path_cost_nav2(copy.pose_map)
                if nav2_cost is None:
                    if copy.nav2_reachable is None and self.compute_path_client is None:
                        copy.nav2_reachable = True
                    elif copy.nav2_reachable is None and _env_flag(
                        "JACKAL_COMPUTE_PATH_FAILURE_MARKS_UNREACHABLE",
                        default=False,
                    ):
                        copy.nav2_reachable = False
                else:
                    copy.nav2_reachable = True
                    copy.path_cost = round(nav2_cost, 4)
            copy.metadata = {
                **copy.metadata,
                "path_cost_source": (
                    "nav2_compute_path_to_pose"
                    if copy.nav2_reachable
                    else "euclidean_or_unavailable"
                ),
                "safety_risk_source": (
                    "nav2_costmaps"
                    if self._latest_global_costmap is not None
                    or self._latest_local_costmap is not None
                    else "none"
                ),
            }
            estimated.append(copy)
        return estimated

    def latest_camera_jpeg(self) -> bytes | None:
        return self._latest_camera_jpeg

    def latest_occupancy_grid(self) -> dict[str, Any] | None:
        message = self._latest_map
        if message is None:
            return None
        stamp = getattr(getattr(message, "header", None), "stamp", None)
        timestamp = None
        if stamp is not None:
            timestamp = {"sec": int(stamp.sec), "nanosec": int(stamp.nanosec)}
        origin = message.info.origin
        return {
            "frame_id": str(getattr(message.header, "frame_id", self.map_frame)),
            "stamp": timestamp,
            "resolution": float(message.info.resolution),
            "width": int(message.info.width),
            "height": int(message.info.height),
            "origin": [
                float(origin.position.x),
                float(origin.position.y),
                _yaw_from_quaternion(
                    float(origin.orientation.x),
                    float(origin.orientation.y),
                    float(origin.orientation.z),
                    float(origin.orientation.w),
                ),
            ],
            "data": [int(value) for value in message.data],
        }

    def latest_point_cloud(self) -> dict[str, Any] | None:
        # Prefer global map/odom clouds for the chase view and semantic map. The
        # raw camera cloud is useful as a fallback, but it is camera-frame data
        # and should not replace a real accumulated 3D map after reset.
        for topic in self.point_cloud_topics:
            cloud = self._latest_point_clouds.get(topic)
            if cloud and cloud.get("sampled_count", 0) > 0 and _is_world_cloud(cloud):
                return cloud
        for topic in self.point_cloud_topics:
            cloud = self._latest_point_clouds.get(topic)
            if cloud and cloud.get("sampled_count", 0) > 0 and _is_map_cloud_topic(topic):
                return cloud
        return self._latest_point_cloud

    def wait_until_ready(self, timeout_s: float = 5.0, *, require_camera: bool = True) -> bool:
        deadline = time.monotonic() + timeout_s
        if not self._received_odom_event.wait(timeout=max(0.0, deadline - time.monotonic())):
            self._publish_readiness_event(
                "wait_until_ready",
                False,
                timeout_s=timeout_s,
                failed_check="odom",
                require_camera=require_camera,
            )
            return False
        if require_camera and (self.camera_compressed_topic or self.camera_raw_topic):
            if not self._received_camera_event.wait(timeout=max(0.0, deadline - time.monotonic())):
                self._publish_readiness_event(
                    "wait_until_ready",
                    False,
                    timeout_s=timeout_s,
                    failed_check="camera",
                    require_camera=require_camera,
                )
                return False
        if self.map_topic and not self.mapless_planning:
            ready = self._received_map_event.wait(timeout=max(0.0, deadline - time.monotonic()))
            self._publish_readiness_event(
                "wait_until_ready",
                ready,
                timeout_s=timeout_s,
                failed_check=None if ready else "map",
                require_camera=require_camera,
            )
            return ready
        self._publish_readiness_event(
            "wait_until_ready",
            True,
            timeout_s=timeout_s,
            failed_check=None,
            require_camera=require_camera,
        )
        return True

    def set_pose(self, pose: Pose) -> None:
        self._state.pose = pose
        self._pose_override_until_s = time.monotonic() + float(
            os.getenv("JACKAL_POSE_OVERRIDE_HOLD_S", "3.0")
        )
        message = self._initial_pose_type()
        message.header.frame_id = os.getenv("JACKAL_MAP_FRAME", "map")
        if _env_flag("JACKAL_INITIALPOSE_USE_LATEST_STAMP", default=True):
            message.header.stamp.sec = 0
            message.header.stamp.nanosec = 0
        else:
            message.header.stamp = self.node.get_clock().now().to_msg()
        message.pose.pose.position.x = float(pose.x)
        message.pose.pose.position.y = float(pose.y)
        message.pose.pose.position.z = float(pose.z)
        qx, qy, qz, qw = _quaternion_from_yaw(pose.yaw)
        message.pose.pose.orientation.x = qx
        message.pose.pose.orientation.y = qy
        message.pose.pose.orientation.z = qz
        message.pose.pose.orientation.w = qw
        message.pose.covariance[0] = 0.25
        message.pose.covariance[7] = 0.25
        message.pose.covariance[35] = 0.0685
        self.initial_pose_pub.publish(message)
        self._call_set_initial_pose_service(message)
        self._set_map_to_odom_for_desired_base(pose)
        self._publish_map_to_odom_tf()

    def _call_set_initial_pose_service(self, message) -> None:
        if not _env_flag("JACKAL_SET_INITIAL_POSE_SERVICE_ENABLED", default=True):
            return
        client = getattr(self, "initial_pose_client", None)
        if client is None:
            return
        try:
            wait_s = max(0.0, float(os.getenv("JACKAL_SET_INITIAL_POSE_SERVICE_WAIT_S", "0.5")))
            if not client.wait_for_service(timeout_sec=wait_s):
                return
            request = self._set_initial_pose_type.Request()
            request.pose = message
            client.call_async(request)
        except Exception as exc:
            if self.node:
                now = time.monotonic()
                last_warn = float(getattr(self, "_last_initial_pose_service_warn_s", 0.0))
                if now - last_warn > 5.0:
                    self._last_initial_pose_service_warn_s = now
                    self.node.get_logger().warn(f"SetInitialPose service call failed: {exc}")

    def prepare_for_episode_reset(
        self, pose: Pose, *, clear_visual_cache: bool | None = None
    ) -> None:
        self._cancel_navigation = True
        self._current_nav2_goal = None
        self._state.active_goal = None
        self._scenario_frontiers = []
        self._runtime_frontier_status.clear()
        keep_static_map = _env_flag("JACKAL_KEEP_MAP_ON_RESET", default=False) or (
            os.getenv("JACKAL_MAP_SOURCE", "").strip().lower() == "prebuilt_map"
        )
        clear_cache = (
            _env_flag("JACKAL_CLEAR_VISUAL_CACHE_ON_RESET", default=False)
            if clear_visual_cache is None
            else bool(clear_visual_cache)
        )
        if clear_cache and not keep_static_map:
            self._latest_map = None
        self._latest_global_costmap = None
        self._latest_local_costmap = None
        if clear_cache:
            self._latest_point_cloud = None
            self._latest_point_clouds.clear()
        for event_name in (
            "_received_odom_event",
            "_received_camera_event",
            "_received_scan_event",
            "_received_point_cloud_event",
            "_received_map_event",
        ):
            event = getattr(self, event_name, None)
            if event is not None:
                event.clear()
        if hasattr(self, "_received_map_odom_tf_event"):
            self._received_map_odom_tf_event.clear()
        if hasattr(self, "_received_odom_base_tf_event"):
            self._received_odom_base_tf_event.clear()
        self.set_pose(pose)

    def wait_for_navigation_ready(self, timeout_s: float = 30.0) -> bool:
        deadline = time.monotonic() + timeout_s
        if not self.wait_until_ready(
            timeout_s=timeout_s,
            require_camera=_env_flag("JACKAL_NAV2_READY_REQUIRE_CAMERA", default=False),
        ):
            self._publish_readiness_event(
                "wait_for_navigation_ready",
                False,
                timeout_s=timeout_s,
                failed_check="streams",
            )
            return False
        action_wait_cap_s = float(os.getenv("JACKAL_NAV2_READY_ACTION_WAIT_S", "30.0"))
        remaining = max(0.0, deadline - time.monotonic())
        if self.nav2_client is not None and not self.nav2_client.wait_for_server(
            timeout_sec=min(remaining, action_wait_cap_s)
        ):
            self._publish_readiness_event(
                "wait_for_navigation_ready",
                False,
                timeout_s=timeout_s,
                failed_check="navigate_to_pose_action",
            )
            return False
        remaining = max(0.0, deadline - time.monotonic())
        if self.compute_path_client is not None and not self.compute_path_client.wait_for_server(
            timeout_sec=min(remaining, action_wait_cap_s)
        ):
            self._publish_readiness_event(
                "wait_for_navigation_ready",
                False,
                timeout_s=timeout_s,
                failed_check="compute_path_to_pose_action",
            )
            return False
        ready = self._wait_for_stable_tf_chain(deadline)
        self._publish_readiness_event(
            "wait_for_navigation_ready",
            ready,
            timeout_s=timeout_s,
            failed_check=None if ready else "stable_tf_chain",
        )
        return ready

    def readiness_snapshot(self) -> dict[str, Any]:
        return {
            "odom": self._received_odom_event.is_set(),
            "camera": self._received_camera_event.is_set(),
            "scan": self._received_scan_event.is_set(),
            "point_cloud": self._received_point_cloud_event.is_set(),
            "map": self._received_map_event.is_set(),
            "map_odom_tf": self._received_map_odom_tf_event.is_set(),
            "odom_base_tf": self._received_odom_base_tf_event.is_set(),
            "nav2_action_client": self.nav2_client is not None,
            "compute_path_action_client": self.compute_path_client is not None,
            "latest_camera": self._latest_camera_jpeg is not None,
            "scan_points": len(self._latest_scan_points),
            "has_map": self._latest_map is not None,
            "pose_source": self._authoritative_pose_source,
            "last_time_jump_reason": self._last_time_jump_reason,
        }

    def _publish_readiness_event(
        self,
        check: str,
        ready: bool,
        *,
        timeout_s: float,
        failed_check: str | None,
        require_camera: bool | None = None,
    ) -> None:
        if self.event_bus is None:
            return
        self.event_bus.publish_from_thread(
            {
                "type": "robot_readiness",
                "check": check,
                "ready": ready,
                "failed_check": failed_check,
                "timeout_s": timeout_s,
                "require_camera": require_camera,
                "snapshot": self.readiness_snapshot(),
            }
        )

    def wait_for_reset_streams(self, timeout_s: float = 15.0) -> dict[str, Any]:
        deadline = time.monotonic() + timeout_s
        checks: dict[str, bool] = {}

        def wait_event(name: str, event: threading.Event, *, enabled: bool = True) -> None:
            if not enabled:
                checks[name] = True
                return
            checks[name] = event.wait(timeout=max(0.0, deadline - time.monotonic()))

        wait_event("odom", self._received_odom_event)
        wait_event(
            "camera",
            self._received_camera_event,
            enabled=bool(self.camera_compressed_topic or self.camera_raw_topic),
        )
        wait_event("scan", self._received_scan_event, enabled=bool(self.scan_topic))
        wait_event(
            "map",
            self._received_map_event,
            enabled=bool(self.map_topic and not self.mapless_planning),
        )
        wait_event(
            "point_cloud",
            self._received_point_cloud_event,
            enabled=bool(self.point_cloud_topics)
            and _env_flag("JACKAL_RESET_WAIT_FOR_POINT_CLOUD", default=True),
        )
        return {
            "ready": all(checks.values()),
            "checks": checks,
            "timeout_s": timeout_s,
            "scan_points": len(self._latest_scan_points),
            "has_map": self._latest_map is not None,
            "has_point_cloud": self.latest_point_cloud() is not None,
        }

    def set_scenario_frontiers(self, scenario: dict) -> None:
        if not _env_flag("JACKAL_ALLOW_SCENARIO_TRUTH_FRONTIERS", default=False):
            self._scenario_frontiers = []
            return
        frontiers: list[Frontier] = []
        scenario_id = str(scenario.get("scenario_id", "reset"))
        target_aisle = str(scenario.get("target_aisle_id", "target_aisle"))
        robot_pose = (scenario.get("robot_spawn", {}) or {}).get("pose", {}) or {}
        robot_x = float(robot_pose.get("x", self._state.pose.x))
        robot_y = float(robot_pose.get("y", self._state.pose.y))
        target_pose: dict | None = None
        for item in scenario.get("objects", []):
            if item.get("role") != "target":
                continue
            target_pose = item.get("pose", {})
            break
        if target_pose:
            target_x = float(target_pose.get("x", 0.0))
            target_y = float(target_pose.get("y", 0.0))
            for index, route_pose in enumerate(
                _scenario_route_points(target_aisle, robot_x=robot_x, robot_y=robot_y),
                start=1,
            ):
                route = Pose(
                    x=float(route_pose["x"]),
                    y=float(route_pose["y"]),
                    yaw=math.atan2(
                        target_y - float(route_pose["y"]), target_x - float(route_pose["x"])
                    ),
                )
                if math.hypot(route.x - robot_x, route.y - robot_y) < 1.0:
                    continue
                frontiers.append(
                    Frontier(
                        id=f"scenario_{scenario_id}_approach_{index}",
                        pose_map=route,
                        information_gain=2.8 + index * 0.25,
                        place_id=f"{target_aisle}_approach_{index}",
                    )
                )

            yaw = float(target_pose.get("yaw", 0.0))
            dx = robot_x - target_x
            dy = robot_y - target_y
            distance = max(math.hypot(dx, dy), 0.001)
            goal = Pose(
                x=target_x + (dx / distance) * 1.8,
                y=target_y + (dy / distance) * 1.8,
                z=0.0,
                yaw=yaw,
            )
            frontiers.append(
                Frontier(
                    id=f"scenario_{scenario_id}_target_aisle",
                    pose_map=goal,
                    information_gain=5.0,
                    place_id=target_aisle,
                )
            )
        self._scenario_frontiers = frontiers

    def clear_scenario_frontiers(self) -> None:
        self._scenario_frontiers = []
        self._runtime_frontier_status.clear()

    def mark_frontier_status(self, frontier_id: str, status: FrontierStatus) -> None:
        for frontier in self._scenario_frontiers:
            if frontier.id == frontier_id:
                frontier.status = status
                return
        now = time.monotonic()
        state = getattr(self, "_state", None)
        status_pose = getattr(state, "pose", None) if status != FrontierStatus.OPEN else None
        self._runtime_frontier_status[frontier_id] = (status, now, status_pose)
        if frontier_id.startswith("sensor_recovery_"):
            self._runtime_frontier_status[frontier_id.removeprefix("sensor_recovery_")] = (
                status,
                now,
                status_pose,
            )

    def _apply_runtime_frontier_status(self, frontiers: list[Frontier]) -> list[Frontier]:
        ttl_s = float(os.getenv("JACKAL_RUNTIME_FRONTIER_STATUS_TTL_S", "45.0"))
        coverage_visited_radius_m = float(os.getenv("JACKAL_COVERAGE_VISITED_RADIUS_M", "0.0"))
        now = time.monotonic()
        closed_coverage_poses: list[Pose] = []
        for frontier_id, status_entry in list(self._runtime_frontier_status.items()):
            status, updated_at, pose = _runtime_status_parts(status_entry)
            if ttl_s > 0 and now - updated_at > ttl_s:
                self._runtime_frontier_status.pop(frontier_id, None)
                continue
            if (
                pose is not None
                and coverage_visited_radius_m > 0
                and status
                in {FrontierStatus.VISITED, FrontierStatus.UNREACHABLE, FrontierStatus.REJECTED}
                and _is_map_file_coverage_goal_id(frontier_id)
            ):
                closed_coverage_poses.append(pose)
        output: list[Frontier] = []
        for frontier in frontiers:
            copy = frontier.model_copy(deep=True)
            status_entry = self._runtime_frontier_status.get(copy.id)
            if status_entry is not None:
                status, updated_at, _pose = _runtime_status_parts(status_entry)
                if ttl_s <= 0 or now - updated_at <= ttl_s:
                    copy.status = status
                else:
                    self._runtime_frontier_status.pop(copy.id, None)
            elif (
                coverage_visited_radius_m > 0
                and _is_map_file_coverage_goal_id(copy.id)
                and any(
                    copy.pose_map.distance_xy(closed_pose) <= coverage_visited_radius_m
                    for closed_pose in closed_coverage_poses
                )
            ):
                copy.status = FrontierStatus.VISITED
            if copy.status == FrontierStatus.OPEN:
                output.append(copy)
        return output

    async def navigate_to_pose(self, pose: Pose, goal_id: str) -> bool:
        async with self._navigation_lock:
            if _local_control_recovery_allowed(goal_id, self._state.pose, pose):
                return await self._navigate_to_pose_proportional(pose, goal_id)
            if self.nav2_client is not None:
                nav2_result = await self._navigate_to_pose_nav2(pose, goal_id)
                if nav2_result is not None:
                    return nav2_result
            return await self._navigate_to_pose_proportional(pose, goal_id)

    async def _navigate_to_pose_nav2(self, pose: Pose, goal_id: str) -> bool | None:
        if not self.nav2_client.wait_for_server(timeout_sec=2.0):
            return None
        self._cancel_navigation = False
        self._state.mode = RobotMode.AUTONOMOUS
        self._state.active_goal = goal_id
        goal = self._navigate_to_pose_type.Goal()
        goal.pose.header.frame_id = os.getenv("JACKAL_MAP_FRAME", "map")
        # Nav2 keeps using this PoseStamped timestamp while replanning.  In
        # long simulations or after resets, a concrete stamp ages out of the TF
        # buffer and Nav2 stops with "extrapolation into the past".  A zero
        # stamp asks TF2 for the latest transform and keeps goals valid.
        goal.pose.header.stamp.sec = 0
        goal.pose.header.stamp.nanosec = 0
        goal.pose.pose.position.x = float(pose.x)
        goal.pose.pose.position.y = float(pose.y)
        goal.pose.pose.position.z = float(pose.z)
        qx, qy, qz, qw = _quaternion_from_yaw(pose.yaw)
        goal.pose.pose.orientation.x = qx
        goal.pose.pose.orientation.y = qy
        goal.pose.pose.orientation.z = qz
        goal.pose.pose.orientation.w = qw

        send_future = self.nav2_client.send_goal_async(goal)
        deadline = time.monotonic() + self.nav2_goal_timeout_s
        while (
            not send_future.done() and time.monotonic() < deadline and not self._cancel_navigation
        ):
            await asyncio.sleep(0.05)
        if self._cancel_navigation:
            await self.publish_zero_velocity()
            self._state.active_goal = None
            return False
        if not send_future.done():
            await self.publish_zero_velocity()
            self._state.active_goal = None
            return False
        goal_handle = send_future.result()
        if not goal_handle.accepted:
            self._state.active_goal = None
            return False
        self._current_nav2_goal = goal_handle
        result_future = goal_handle.get_result_async()
        progress_timeout_s = float(os.getenv("JACKAL_NAV2_STUCK_TIMEOUT_S", "20.0"))
        progress_min_m = float(os.getenv("JACKAL_NAV2_PROGRESS_MIN_M", "0.25"))
        progress_pose = self.state().pose
        progress_time_s = time.monotonic()
        while (
            not result_future.done() and time.monotonic() < deadline and not self._cancel_navigation
        ):
            if self._is_near_pose(pose):
                try:
                    cancel_future = goal_handle.cancel_goal_async()
                    cancel_deadline = time.monotonic() + 1.0
                    while not cancel_future.done() and time.monotonic() < cancel_deadline:
                        await asyncio.sleep(0.05)
                except Exception:
                    pass
                await self.publish_zero_velocity()
                self._state.pose = Pose(
                    x=self._state.pose.x,
                    y=self._state.pose.y,
                    z=self._state.pose.z,
                    yaw=pose.yaw,
                )
                self._state.active_goal = None
                self._current_nav2_goal = None
                return True
            current_pose = self.state().pose
            if current_pose.distance_xy(progress_pose) >= progress_min_m:
                progress_pose = current_pose
                progress_time_s = time.monotonic()
            elif (
                progress_timeout_s > 0 and time.monotonic() - progress_time_s >= progress_timeout_s
            ):
                try:
                    cancel_future = goal_handle.cancel_goal_async()
                    cancel_deadline = time.monotonic() + 1.0
                    while not cancel_future.done() and time.monotonic() < cancel_deadline:
                        await asyncio.sleep(0.05)
                except Exception:
                    pass
                await self.publish_zero_velocity()
                self._state.active_goal = None
                self._current_nav2_goal = None
                return False
            await asyncio.sleep(0.1)
        if self._cancel_navigation:
            cancel_future = goal_handle.cancel_goal_async()
            while not cancel_future.done():
                await asyncio.sleep(0.05)
            await self.publish_zero_velocity()
            self._state.active_goal = None
            self._current_nav2_goal = None
            return False
        await self.publish_zero_velocity()
        self._state.active_goal = None
        self._current_nav2_goal = None
        if not result_future.done():
            return self._is_near_pose(pose)
        status = result_future.result().status
        return status == self._goal_status_type.STATUS_SUCCEEDED or self._is_near_pose(pose)

    async def _estimate_path_cost_nav2(self, pose: Pose) -> float | None:
        if self.compute_path_client is None:
            return None
        if not self.compute_path_client.wait_for_server(timeout_sec=0.05):
            return None
        goal = self._compute_path_to_pose_type.Goal()
        goal.goal.header.frame_id = os.getenv("JACKAL_MAP_FRAME", "map")
        goal.goal.header.stamp.sec = 0
        goal.goal.header.stamp.nanosec = 0
        goal.goal.pose.position.x = float(pose.x)
        goal.goal.pose.position.y = float(pose.y)
        goal.goal.pose.position.z = float(pose.z)
        qx, qy, qz, qw = _quaternion_from_yaw(pose.yaw)
        goal.goal.pose.orientation.x = qx
        goal.goal.pose.orientation.y = qy
        goal.goal.pose.orientation.z = qz
        goal.goal.pose.orientation.w = qw
        goal.use_start = False
        goal.planner_id = os.getenv("JACKAL_NAV2_PLANNER_ID", "")
        try:
            send_future = self.compute_path_client.send_goal_async(goal)
            deadline = time.monotonic() + self.nav2_path_estimation_timeout_s
            while not send_future.done() and time.monotonic() < deadline:
                await asyncio.sleep(0.02)
            if not send_future.done():
                return None
            goal_handle = send_future.result()
            if not goal_handle.accepted:
                return None
            result_future = goal_handle.get_result_async()
            while not result_future.done() and time.monotonic() < deadline:
                await asyncio.sleep(0.02)
            if not result_future.done():
                try:
                    goal_handle.cancel_goal_async()
                except Exception:
                    pass
                return None
            result = result_future.result()
            if result.status != self._goal_status_type.STATUS_SUCCEEDED:
                return None
            return _path_length(result.result.path.poses)
        except Exception:
            return None

    def _is_near_pose(self, pose: Pose) -> bool:
        self._refresh_tf_pose()
        return self._state.pose.distance_xy(pose) <= self.nav2_near_goal_tolerance_m

    async def _navigate_to_pose_proportional(self, pose: Pose, goal_id: str) -> bool:
        self._cancel_navigation = False
        self._state.mode = RobotMode.AUTONOMOUS
        self._state.active_goal = goal_id
        deadline = time.monotonic() + 30.0
        max_linear_velocity = self.max_linear_velocity_mps
        max_angular_velocity = self.max_angular_velocity_radps
        if _is_local_control_recovery_goal_id(goal_id):
            max_linear_velocity = min(
                max_linear_velocity,
                float(os.getenv("JACKAL_LOCAL_RECOVERY_MAX_LINEAR_MPS", "0.32")),
            )
            max_angular_velocity = min(
                max_angular_velocity,
                float(os.getenv("JACKAL_LOCAL_RECOVERY_MAX_ANGULAR_RADPS", "0.65")),
            )
        progress_pose = self._state.pose
        progress_time_s = time.monotonic()
        progress_min_m = float(os.getenv("JACKAL_LOCAL_CONTROL_PROGRESS_MIN_M", "0.12"))
        progress_timeout_s = float(os.getenv("JACKAL_LOCAL_CONTROL_STUCK_TIMEOUT_S", "8.0"))
        while time.monotonic() < deadline and not self._cancel_navigation:
            current = self._state.pose
            distance = current.distance_xy(pose)
            if distance < 0.2:
                await self.publish_zero_velocity()
                self._state.pose = Pose(x=current.x, y=current.y, z=current.z, yaw=pose.yaw)
                self._state.active_goal = None
                return True
            if current.distance_xy(progress_pose) >= progress_min_m:
                progress_pose = current
                progress_time_s = time.monotonic()
            elif (
                progress_timeout_s > 0 and time.monotonic() - progress_time_s >= progress_timeout_s
            ):
                await self.publish_zero_velocity()
                self._state.active_goal = None
                return False
            heading = math.atan2(pose.y - current.y, pose.x - current.x)
            heading_error = _wrap_angle(heading - current.yaw)
            linear = max(
                -max_linear_velocity,
                min(max_linear_velocity, distance * self.local_control_linear_gain),
            )
            angular = max(
                -max_angular_velocity,
                min(max_angular_velocity, heading_error * self.local_control_angular_gain),
            )
            if abs(heading_error) > 0.7:
                linear = 0.0
            self._publish_twist(linear, angular)
            await asyncio.sleep(0.1)
        await self.publish_zero_velocity()
        self._state.active_goal = None
        return False

    async def active_scan(self, degrees: int = 360) -> None:
        configured_degrees = float(os.getenv("JACKAL_ACTIVE_SCAN_DEGREES", str(degrees)))
        angular_speed = abs(float(os.getenv("JACKAL_ACTIVE_SCAN_ANGULAR_SPEED_RAD_S", "0.35")))
        angular_speed = max(0.05, min(0.6, angular_speed))
        direction = 1.0 if configured_degrees >= 0 else -1.0
        duration = max(1.0, math.radians(abs(configured_degrees)) / angular_speed)
        deadline = time.monotonic() + duration
        self._state.mode = RobotMode.AUTONOMOUS
        while time.monotonic() < deadline and not self._cancel_navigation:
            self._publish_twist(0.0, direction * angular_speed)
            await asyncio.sleep(0.1)
        await self.publish_zero_velocity()

    async def cancel_navigation(self) -> None:
        self._cancel_navigation = True
        if self._current_nav2_goal is not None:
            try:
                self._current_nav2_goal.cancel_goal_async()
            except Exception:
                pass
        self._state.active_goal = None
        await self.publish_zero_velocity()

    async def publish_zero_velocity(self) -> None:
        self._publish_twist(0.0, 0.0)
        self._manual_command_active = False
        if self._state.mode != RobotMode.ESTOP:
            self._state.mode = RobotMode.MANUAL
        if self.event_bus:
            await self.event_bus.publish(self._state_event())

    async def joystick(self, command: JoystickCommand) -> RobotState:
        if self._state.estop_active or not command.deadman:
            self._manual_command_active = False
            await self.publish_zero_velocity()
            return self.state()
        if self._state.active_goal or self._current_nav2_goal is not None:
            self._cancel_navigation = True
            if self._current_nav2_goal is not None:
                try:
                    self._current_nav2_goal.cancel_goal_async()
                except Exception:
                    pass
            self._current_nav2_goal = None
            self._state.active_goal = None
        self._state.mode = RobotMode.MANUAL
        self._last_joystick_command_s = time.monotonic()
        self._manual_command_active = True
        self._publish_twist(
            max(-self.max_linear_velocity_mps, min(self.max_linear_velocity_mps, command.linear_x)),
            max(
                -self.max_angular_velocity_radps,
                min(self.max_angular_velocity_radps, command.angular_z),
            ),
        )
        return self.state()

    async def estop(self, active: bool) -> RobotState:
        self._state.estop_active = active
        self._state.mode = RobotMode.ESTOP if active else RobotMode.MANUAL
        self._cancel_navigation = active
        if active:
            if self._current_nav2_goal is not None:
                try:
                    self._current_nav2_goal.cancel_goal_async()
                except Exception:
                    pass
            self._current_nav2_goal = None
            self._state.active_goal = None
        await self.publish_zero_velocity()
        return self.state()

    def _publish_twist(self, linear_x: float, angular_z: float) -> None:
        message = self._twist_type()
        message.linear.x = float(linear_x)
        message.angular.z = float(angular_z)
        self.cmd_pub.publish(message)

    def _on_odom(self, message, source_topic: str) -> None:
        now = time.monotonic()
        if not self._accept_odom_source(source_topic, now):
            return
        position = message.pose.pose.position
        orientation = message.pose.pose.orientation
        self._last_odom_stamp = message.header.stamp
        stamp_s = _stamp_seconds(message.header.stamp)
        previous_stamp_s = self._last_odom_stamp_by_topic_s.get(source_topic)
        if (
            previous_stamp_s is not None
            and stamp_s is not None
            and stamp_s + 0.001 < previous_stamp_s
        ):
            self._last_time_jump_s = now
            self._last_time_jump_reason = f"odom stamp moved backward on {source_topic}"
        if stamp_s is not None:
            self._last_odom_stamp_s = stamp_s
            self._last_odom_stamp_by_topic_s[source_topic] = stamp_s
        self._last_accepted_odom_topic = source_topic
        if source_topic == self.primary_odom_topic:
            self._last_primary_odom_s = now
        odom_base = Pose(
            x=float(position.x),
            y=float(position.y),
            z=float(position.z),
            yaw=_yaw_from_quaternion(orientation.x, orientation.y, orientation.z, orientation.w),
        )
        self._tf_odom_base = odom_base
        if now < self._pose_override_until_s:
            self._refresh_tf_pose()
            self._received_odom_event.set()
            if self.event_bus and now - self._last_state_publish_s >= self.state_publish_interval_s:
                self._last_state_publish_s = now
                self.event_bus.publish_from_thread(self._state_event())
            return
        if self.mapless_planning or _frame_matches(self.map_frame, self.odom_frame):
            self._state.pose = Pose(
                x=odom_base.x,
                y=odom_base.y,
                z=odom_base.z,
                yaw=odom_base.yaw,
            )
            self._authoritative_pose_source = f"odom:{source_topic}"
        else:
            self._refresh_tf_pose()
        self._received_odom_event.set()
        if self.event_bus and now - self._last_state_publish_s >= self.state_publish_interval_s:
            self._last_state_publish_s = now
            self.event_bus.publish_from_thread(self._state_event())

    def _on_tf(self, message) -> None:
        updated = False
        now = time.monotonic()
        pose_override_active = now < self._pose_override_until_s
        internal_map_odom_override = _env_flag("JACKAL_INTERNAL_MAP_ODOM_OVERRIDE", default=False)
        for transform in message.transforms:
            parent = str(transform.header.frame_id)
            child = str(transform.child_frame_id)
            stamp_s = _stamp_seconds(transform.header.stamp)
            tf_edge = (parent, child)
            previous_stamp_s = self._last_tf_stamp_by_edge_s.get(tf_edge)
            if (
                previous_stamp_s is not None
                and stamp_s is not None
                and stamp_s + 0.001 < previous_stamp_s
            ):
                self._last_time_jump_s = time.monotonic()
                self._last_time_jump_reason = f"TF stamp moved backward on {parent}->{child}"
            if stamp_s is not None:
                self._last_tf_stamp_s = stamp_s
                self._last_tf_stamp_by_edge_s[tf_edge] = stamp_s
            pose = _pose_from_transform(transform.transform)
            if _frame_matches(parent, self.map_frame) and _frame_matches(child, self.base_frame):
                if not pose_override_active and not internal_map_odom_override:
                    self._state.pose = pose
                    self._last_tf_pose_s = now
                    self._authoritative_pose_source = f"tf:{parent}->{child}"
                updated = True
            elif _frame_matches(parent, self.map_frame) and _frame_matches(child, self.odom_frame):
                self._received_map_odom_tf_event.set()
                if not pose_override_active and not internal_map_odom_override:
                    self._tf_map_odom = pose
                updated = True
            elif _frame_matches(parent, self.odom_frame) and _frame_matches(child, self.base_frame):
                self._received_odom_base_tf_event.set()
                self._received_odom_event.set()
                use_tf_odom_base = _env_flag("JACKAL_USE_TF_ODOM_BASE_FOR_POSE", default=False)
                primary_is_stale = (
                    self._last_primary_odom_s == 0.0
                    or now - self._last_primary_odom_s > self.odom_fallback_after_s
                )
                if use_tf_odom_base or primary_is_stale:
                    self._tf_odom_base = pose
                    self._last_odom_stamp = transform.header.stamp
                    self._authoritative_pose_source = f"tf:{parent}->{child}"
                updated = True
        if updated:
            self._refresh_tf_pose()

    def _wait_for_stable_tf_chain(self, deadline: float) -> bool:
        stable_samples = int(os.getenv("JACKAL_NAV2_READY_STABLE_SAMPLES", "5"))
        stable_samples = max(1, stable_samples)
        stable_period_s = float(os.getenv("JACKAL_NAV2_READY_TIME_STABLE_S", "2.0"))
        required_map_odom = self.use_nav2 and not self.mapless_planning
        ignore_time_jumps = _env_flag("JACKAL_NAV2_READY_IGNORE_TIME_JUMPS", default=False)
        samples = 0
        while time.monotonic() < deadline:
            self._refresh_tf_pose()
            if required_map_odom and not self._received_map_odom_tf_event.is_set():
                samples = 0
            elif not self._received_odom_base_tf_event.is_set():
                samples = 0
            elif (
                not ignore_time_jumps
                and self._last_time_jump_s
                and time.monotonic() - self._last_time_jump_s < stable_period_s
            ):
                samples = 0
            elif not _pose_is_finite(self._state.pose):
                samples = 0
            else:
                samples += 1
                if samples >= stable_samples:
                    return True
            time.sleep(0.2)
        if self.node:
            reason = self._navigation_not_ready_reason(required_map_odom=required_map_odom)
            self.node.get_logger().warn(f"Navigation readiness timed out: {reason}")
        return False

    def _navigation_not_ready_reason(self, *, required_map_odom: bool) -> str:
        reasons: list[str] = []
        if required_map_odom and not self._received_map_odom_tf_event.is_set():
            reasons.append(f"no {self.map_frame}->{self.odom_frame} TF observed")
        if not self._received_odom_base_tf_event.is_set():
            reasons.append(f"no {self.odom_frame}->{self.base_frame} TF observed")
        if self._last_time_jump_s and time.monotonic() - self._last_time_jump_s < float(
            os.getenv("JACKAL_NAV2_READY_TIME_STABLE_S", "2.0")
        ):
            reasons.append(f"recent simulated-time jump: {self._last_time_jump_reason}")
        if not _pose_is_finite(self._state.pose):
            reasons.append("robot pose is not finite")
        return "; ".join(reasons) if reasons else "unknown readiness failure"

    def _refresh_tf_pose(self) -> None:
        pose_override_until_s = float(getattr(self, "_pose_override_until_s", 0.0))
        map_to_odom_override = getattr(self, "_map_to_odom_override", None)
        map_odom = (
            map_to_odom_override
            if (
                map_to_odom_override is not None
                and (
                    time.monotonic() < pose_override_until_s
                    or _env_flag("JACKAL_INTERNAL_MAP_ODOM_OVERRIDE", default=False)
                )
            )
            else self._tf_map_odom
        )
        if not map_odom or not self._tf_odom_base:
            return
        self._state.pose = _compose_planar(map_odom, self._tf_odom_base)
        self._last_tf_pose_s = time.monotonic()
        source = self._last_accepted_odom_topic or "tf"
        self._authoritative_pose_source = f"{self.map_frame}->{self.odom_frame}+{source}"

    def _set_map_to_odom_for_desired_base(self, desired_base_map: Pose) -> None:
        odom_base = self._tf_odom_base
        if odom_base is None:
            self._map_to_odom_override = Pose(
                x=desired_base_map.x,
                y=desired_base_map.y,
                z=desired_base_map.z,
                yaw=desired_base_map.yaw,
            )
            self._tf_map_odom = self._map_to_odom_override
            self._state.pose = desired_base_map
            return
        yaw = _wrap_angle(desired_base_map.yaw - odom_base.yaw)
        cos_yaw = math.cos(yaw)
        sin_yaw = math.sin(yaw)
        self._map_to_odom_override = Pose(
            x=desired_base_map.x - (cos_yaw * odom_base.x - sin_yaw * odom_base.y),
            y=desired_base_map.y - (sin_yaw * odom_base.x + cos_yaw * odom_base.y),
            z=desired_base_map.z - odom_base.z,
            yaw=yaw,
        )
        self._tf_map_odom = self._map_to_odom_override
        self._state.pose = desired_base_map

    def _publish_map_to_odom_tf(self) -> None:
        if self.tf_pub is None:
            return
        internal_override = _env_flag("JACKAL_INTERNAL_MAP_ODOM_OVERRIDE", default=False)
        if not (self.publish_map_to_odom or internal_override):
            return
        if self._map_to_odom_override is None:
            return
        if self.use_sim_time and self._last_odom_stamp is None and not internal_override:
            return
        transform = self._transform_stamped_type()
        transform.header.frame_id = self.map_frame
        if _env_flag("JACKAL_MAP_ODOM_TF_USE_CURRENT_STAMP", default=True):
            transform.header.stamp = self.node.get_clock().now().to_msg()
        else:
            transform.header.stamp = self._last_odom_stamp or self.node.get_clock().now().to_msg()
        transform.child_frame_id = self.odom_frame
        transform.transform.translation.x = float(self._map_to_odom_override.x)
        transform.transform.translation.y = float(self._map_to_odom_override.y)
        transform.transform.translation.z = float(self._map_to_odom_override.z)
        qx, qy, qz, qw = _quaternion_from_yaw(self._map_to_odom_override.yaw)
        transform.transform.rotation.x = qx
        transform.transform.rotation.y = qy
        transform.transform.rotation.z = qz
        transform.transform.rotation.w = qw
        message = self._tf_message_type()
        message.transforms.append(transform)
        self.tf_pub.publish(message)
        self._received_map_odom_tf_event.set()

    def _on_compressed_image(self, message) -> None:
        data = bytes(message.data)
        format_text = str(message.format).lower()
        if "jpeg" in format_text or "jpg" in format_text or data.startswith(b"\xff\xd8"):
            self._latest_camera_jpeg = data
            self._received_camera_event.set()

    def _on_raw_image(self, message) -> None:
        max_fps = float(os.getenv("JACKAL_CAMERA_JPEG_MAX_FPS", "8"))
        now = time.monotonic()
        if max_fps > 0 and now - self._last_camera_encode_s < 1.0 / max_fps:
            return
        self._last_camera_encode_s = now
        try:
            self._latest_camera_jpeg = _raw_image_to_jpeg(message)
            self._received_camera_event.set()
        except Exception as exc:  # pragma: no cover - runtime image encoding guard
            if now - self._last_camera_error_s > 5.0:
                self._last_camera_error_s = now
                self.node.get_logger().warn(f"Failed to encode raw camera image: {exc}")

    def _on_scan(self, message) -> None:
        ranges = list(message.ranges)
        if not ranges:
            self._latest_scan_points = []
            self._received_scan_event.set()
            return
        step = max(1, len(ranges) // 180)
        points: list[list[float]] = []
        for index in range(0, len(ranges), step):
            distance = float(ranges[index])
            if not math.isfinite(distance):
                continue
            if distance < message.range_min or distance > message.range_max:
                continue
            angle = float(message.angle_min + index * message.angle_increment)
            points.append([distance * math.cos(angle), distance * math.sin(angle)])
            if len(points) >= 180:
                break
        self._latest_scan_points = points
        self._received_scan_event.set()

    def _on_point_cloud(self, message, source_topic: str) -> None:
        try:
            now = time.monotonic()
            min_interval = float(os.getenv("JACKAL_POINT_CLOUD_MIN_INTERVAL_S", "1.0"))
            if now - self._last_point_cloud_parse_s.get(source_topic, 0.0) < min_interval:
                return
            self._last_point_cloud_parse_s[source_topic] = now
            cloud = _point_cloud2_to_json(
                message,
                self._point_cloud2_reader,
                source_topic=source_topic,
                max_points=int(os.getenv("JACKAL_POINT_CLOUD_MAX_POINTS", "4000")),
                voxel_size=float(os.getenv("JACKAL_POINT_CLOUD_VOXEL_SIZE_M", "0.05")),
                max_range_m=float(os.getenv("JACKAL_POINT_CLOUD_MAX_RANGE_M", "35.0")),
                min_z_m=float(os.getenv("JACKAL_POINT_CLOUD_MIN_Z_M", "-0.10")),
                max_z_m=float(os.getenv("JACKAL_POINT_CLOUD_MAX_Z_M", "2.40")),
            )
            self._latest_point_clouds[source_topic] = cloud
            self._latest_point_cloud = cloud
            if cloud.get("sampled_count", 0) > 0:
                self._received_point_cloud_event.set()
        except Exception as exc:
            self.node.get_logger().warning(
                f"Failed to parse point cloud from {source_topic}: {exc}"
            )

    def _on_map(self, message) -> None:
        self._latest_map = message
        self._received_map_event.set()

    def _on_global_costmap(self, message) -> None:
        self._latest_global_costmap = message

    def _on_local_costmap(self, message) -> None:
        self._latest_local_costmap = message

    def _spin(self) -> None:
        while not self._stop_event.is_set() and self._ros_context_ok():
            try:
                self._executor.spin_once(timeout_sec=0.05)
            except Exception as exc:
                if not self._stop_event.is_set():
                    self.node.get_logger().warning(f"ROS spin callback failed: {exc}")
                time.sleep(0.05)

    def _watchdog(self) -> None:
        try:
            while not self._stop_event.is_set():
                if (
                    self._manual_command_active
                    and time.monotonic() - self._last_joystick_command_s > 0.35
                ):
                    self._manual_command_active = False
                    self._publish_twist(0.0, 0.0)
                    if self.event_bus:
                        self.event_bus.publish_from_thread(self._state_event())
                now = time.monotonic()
                if now - self._last_map_odom_publish_s >= 0.1:
                    self._last_map_odom_publish_s = now
                    self._publish_map_to_odom_tf()
                time.sleep(0.05)
        except Exception:
            if not self._stop_event.is_set():
                raise

    def _state_event(self) -> dict:
        event = {"type": "robot_state", **self.state().model_dump(mode="json")}
        event["pose_source"] = self._authoritative_pose_source
        if self._last_accepted_odom_topic:
            event["odom_topic"] = self._last_accepted_odom_topic
        if self._latest_scan_points:
            event["scan_points"] = self._latest_scan_points
        return event

    def _accept_odom_source(self, source_topic: str, now: float) -> bool:
        if not self.primary_odom_topic or source_topic == self.primary_odom_topic:
            return True
        if _env_flag("JACKAL_ACCEPT_SECONDARY_ODOM", default=False):
            return True
        if self._last_primary_odom_s <= 0.0:
            return now - getattr(self, "_adapter_started_s", now) > self.odom_fallback_after_s
        return now - self._last_primary_odom_s > self.odom_fallback_after_s

    def _ros_context_ok(self) -> bool:
        try:
            return bool(self._context.ok())
        except Exception:
            return False

    def close(self) -> None:
        self._stop_event.set()
        if self._spin_thread.is_alive():
            self._spin_thread.join(timeout=1.0)
        if self._watchdog_thread.is_alive():
            self._watchdog_thread.join(timeout=1.0)
        try:
            self._executor.remove_node(self.node)
        except Exception:
            pass
        try:
            self.node.destroy_node()
        except Exception:
            pass
        try:
            self._executor.shutdown()
        except Exception:
            pass
        try:
            if self._context.ok():
                self._context.shutdown()
        except Exception:
            pass


def _yaw_from_quaternion(x: float, y: float, z: float, w: float) -> float:
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    return math.atan2(siny_cosp, cosy_cosp)


def _quaternion_from_yaw(yaw: float) -> tuple[float, float, float, float]:
    half = yaw * 0.5
    return 0.0, 0.0, math.sin(half), math.cos(half)


def _pose_from_transform(transform) -> Pose:
    translation = transform.translation
    rotation = transform.rotation
    return Pose(
        x=float(translation.x),
        y=float(translation.y),
        z=float(translation.z),
        yaw=_yaw_from_quaternion(rotation.x, rotation.y, rotation.z, rotation.w),
    )


def _point_cloud2_to_json(
    message,
    point_cloud2_reader,
    *,
    source_topic: str,
    max_points: int,
    voxel_size: float,
    max_range_m: float,
    min_z_m: float = -math.inf,
    max_z_m: float = math.inf,
) -> dict[str, Any]:
    stamp = getattr(getattr(message, "header", None), "stamp", None)
    timestamp = None
    if stamp is not None:
        timestamp = {"sec": int(stamp.sec), "nanosec": int(stamp.nanosec)}
    frame_id = str(getattr(getattr(message, "header", None), "frame_id", ""))
    try:
        raw_points = point_cloud2_reader.read_points_numpy(
            message,
            field_names=["x", "y", "z"],
            skip_nans=True,
        )
    except Exception:
        return {
            "frame_id": frame_id,
            "stamp": timestamp,
            "source_topic": source_topic,
            "point_count": int(getattr(message, "width", 0) * getattr(message, "height", 0)),
            "sampled_count": 0,
            "points": [],
        }

    points = _xyz_array(raw_points)
    if points.size == 0:
        sampled = points
    else:
        finite_mask = np.isfinite(points).all(axis=1)
        sampled = points[finite_mask]
        if max_range_m > 0:
            distance = np.linalg.norm(sampled, axis=1)
            sampled = sampled[distance <= max_range_m]
        if min_z_m > -math.inf:
            sampled = sampled[sampled[:, 2] >= min_z_m]
        if max_z_m < math.inf:
            sampled = sampled[sampled[:, 2] <= max_z_m]
        if voxel_size > 0 and len(sampled) > max_points:
            voxel_keys = np.floor(sampled / voxel_size).astype(np.int32)
            _, unique_indices = np.unique(voxel_keys, axis=0, return_index=True)
            sampled = sampled[np.sort(unique_indices)]
        if max_points > 0 and len(sampled) > max_points:
            indices = np.linspace(0, len(sampled) - 1, max_points, dtype=np.int32)
            sampled = sampled[indices]

    rounded = np.round(sampled.astype(np.float32), 3)
    return {
        "frame_id": frame_id,
        "stamp": timestamp,
        "source_topic": source_topic,
        "point_count": int(getattr(message, "width", 0) * getattr(message, "height", 0)),
        "sampled_count": int(len(rounded)),
        "points": rounded.tolist(),
    }


def _xyz_array(raw_points) -> np.ndarray:
    array = np.asarray(raw_points)
    if array.size == 0:
        return np.empty((0, 3), dtype=np.float32)
    if array.dtype.fields:
        return np.column_stack(
            [
                array["x"].astype(np.float32),
                array["y"].astype(np.float32),
                array["z"].astype(np.float32),
            ]
        )
    array = array.astype(np.float32, copy=False)
    if array.ndim == 1:
        if len(array) < 3:
            return np.empty((0, 3), dtype=np.float32)
        return array.reshape((-1, 3))
    return array[:, :3]


def _compose_planar(parent_child: Pose, child_base: Pose) -> Pose:
    cos_yaw = math.cos(parent_child.yaw)
    sin_yaw = math.sin(parent_child.yaw)
    return Pose(
        x=parent_child.x + cos_yaw * child_base.x - sin_yaw * child_base.y,
        y=parent_child.y + sin_yaw * child_base.x + cos_yaw * child_base.y,
        z=parent_child.z + child_base.z,
        yaw=_wrap_angle(parent_child.yaw + child_base.yaw),
    )


def _frame_matches(frame: str, expected: str) -> bool:
    normalized = frame.lstrip("/")
    expected_normalized = expected.lstrip("/")
    return (
        normalized == expected_normalized
        or normalized.split("/")[-1] == expected_normalized.split("/")[-1]
    )


def _select_primary_odom_topic(odom_topics: Sequence[str]) -> str | None:
    topics = [topic.strip() for topic in odom_topics if topic and topic.strip()]
    for topic in topics:
        if "filtered" in topic.lower():
            return topic
    return topics[0] if topics else None


def _scenario_route_points(
    target_aisle: str, *, robot_x: float, robot_y: float
) -> list[dict[str, float]]:
    if target_aisle == "east_pick_aisle":
        return [{"x": 6.4, "y": 0.8}, {"x": 10.6, "y": -2.2}]
    if target_aisle == "northwest_pick_aisle":
        return [{"x": -1.0, "y": 4.2}, {"x": -5.6, "y": 10.8}]
    if target_aisle == "center_warehouse_aisle":
        if robot_x > 8.0:
            return [{"x": 9.0, "y": -1.2}, {"x": 4.0, "y": 0.4}]
        if robot_y > 5.0:
            return [{"x": -2.0, "y": 5.0}, {"x": 2.8, "y": 2.6}]
        return [{"x": 6.0, "y": 0.5}, {"x": 3.2, "y": -1.6}]
    return []


def _warehouse_route_waypoints(robot_pose: Pose) -> list[Frontier]:
    max_distance_m = float(os.getenv("JACKAL_WAREHOUSE_ROUTE_MAX_DISTANCE_M", "0.0"))
    route_points = [
        ("east_lower", 14.1, -3.2),
        ("east_mid", 11.2, -1.7),
        ("east_cross", 8.2, 1.3),
        ("east_north", 8.2, 5.8),
        ("center_lower", 5.2, -3.2),
        ("center_mid", 5.2, 1.3),
        ("center_north", 5.2, 4.3),
        ("west_mid", 2.2, 3.0),
        ("northwest_approach", -1.0, 4.2),
        ("northwest_gate", -5.6, 10.8),
        ("northwest_lower", -7.2, 9.5),
        ("northwest_upper", -7.2, 11.2),
    ]
    output: list[Frontier] = []
    for index, (name, x, y) in enumerate(route_points, start=1):
        pose = Pose(
            x=x,
            y=y,
            yaw=math.atan2(y - robot_pose.y, x - robot_pose.x),
        )
        distance = robot_pose.distance_xy(pose)
        if max_distance_m > 0 and distance > max_distance_m:
            continue
        route_progress = index / max(1, len(route_points))
        output.append(
            Frontier(
                id=f"warehouse_route_{index:02d}_{name}",
                pose_map=pose,
                information_gain=1.0 + route_progress,
                place_id=f"warehouse_route_{name}",
                frontier_type="warehouse_route_waypoint",
                path_cost=round(distance, 4),
                semantic_novelty=0.25,
                viewpoint_quality=round(_viewpoint_quality(robot_pose, pose), 4),
                metadata={
                    "source": "warehouse_topological_route",
                    "route_index": index,
                    "route_name": name,
                    "route_progress": round(route_progress, 4),
                    "distance_from_robot_m": round(distance, 4),
                },
            )
        )
    return output


def _wrap_angle(angle: float) -> float:
    while angle > math.pi:
        angle -= 2.0 * math.pi
    while angle < -math.pi:
        angle += 2.0 * math.pi
    return angle


def _scan_viewpoints_from_lidar(scan_points: list[list[float]], robot_pose: Pose) -> list[Frontier]:
    if not scan_points:
        return []
    sector_width_rad = math.radians(float(os.getenv("JACKAL_MAPLESS_SECTOR_DEGREES", "18")))
    min_clearance_m = float(os.getenv("JACKAL_MAPLESS_MIN_CLEARANCE_M", "0.85"))
    min_step_m = float(os.getenv("JACKAL_MAPLESS_MIN_STEP_M", "0.75"))
    max_step_m = float(os.getenv("JACKAL_MAPLESS_MAX_STEP_M", "2.4"))
    max_abs_angle_rad = math.radians(
        float(os.getenv("JACKAL_MAPLESS_MAX_ABS_ANGLE_DEGREES", "125"))
    )
    sectors: dict[int, tuple[float, float]] = {}
    for point in scan_points:
        if len(point) < 2:
            continue
        x = float(point[0])
        y = float(point[1])
        distance = math.hypot(x, y)
        if distance <= min_clearance_m:
            continue
        angle = math.atan2(y, x)
        if abs(angle) > max_abs_angle_rad:
            continue
        sector = int(round(angle / sector_width_rad))
        previous = sectors.get(sector)
        if previous is None or distance > previous[0]:
            sectors[sector] = (distance, angle)
    if not sectors:
        return []

    frontiers: list[Frontier] = []
    for index, (distance, local_angle) in enumerate(
        sorted(sectors.values(), key=lambda item: item[0], reverse=True)
    ):
        step = max(min_step_m, min(max_step_m, distance - min_clearance_m))
        heading = _wrap_angle(robot_pose.yaw + local_angle)
        x = robot_pose.x + math.cos(heading) * step
        y = robot_pose.y + math.sin(heading) * step
        frontness = max(0.0, 1.0 - abs(local_angle) / max_abs_angle_rad)
        information_gain = 0.5 + min(2.0, distance / 5.0) + 0.35 * frontness
        frontiers.append(
            Frontier(
                id=f"scan_viewpoint_{index:02d}",
                pose_map=Pose(x=x, y=y, yaw=heading),
                information_gain=round(information_gain, 4),
                place_id=f"scan_viewpoint_{index:02d}",
                frontier_type="lidar_viewpoint",
                path_cost=round(step, 4),
                semantic_novelty=round(0.15 + 0.35 * frontness, 4),
                viewpoint_quality=round(frontness, 4),
                safety_risk=round(
                    max(0.0, 1.0 - distance / max(min_clearance_m * 3.0, 0.001)),
                    4,
                ),
                metadata={
                    "source": "lidar_scan",
                    "clearance_m": round(distance, 4),
                    "local_angle_rad": round(local_angle, 4),
                },
            )
        )
    max_frontiers = int(os.getenv("JACKAL_MAPLESS_MAX_VIEWPOINTS", "12"))
    return frontiers[:max_frontiers]


def _local_spoke_viewpoints(robot_pose: Pose) -> list[Frontier]:
    distances = [1.2, 1.8]
    angles = [0.0, math.radians(35), math.radians(-35), math.radians(70), math.radians(-70)]
    frontiers: list[Frontier] = []
    for distance in distances:
        for local_angle in angles:
            heading = _wrap_angle(robot_pose.yaw + local_angle)
            frontiers.append(
                Frontier(
                    id=f"local_spoke_{len(frontiers):02d}",
                    pose_map=Pose(
                        x=robot_pose.x + math.cos(heading) * distance,
                        y=robot_pose.y + math.sin(heading) * distance,
                        yaw=heading,
                    ),
                    information_gain=round(0.8 + distance / 3.0, 4),
                    place_id=f"local_spoke_{len(frontiers):02d}",
                    frontier_type="fallback_local_spoke",
                    path_cost=round(distance, 4),
                    semantic_novelty=0.05,
                    viewpoint_quality=round(
                        max(0.0, 1.0 - abs(local_angle) / math.radians(90)),
                        4,
                    ),
                    metadata={"source": "fallback_local_viewpoint"},
                )
            )
    return frontiers


def _shorten_recovery_frontiers(frontiers: list[Frontier], robot_pose: Pose) -> list[Frontier]:
    if not _env_flag("JACKAL_SENSOR_RECOVERY_SHORT_GOALS", default=True):
        return frontiers
    max_step_m = float(os.getenv("JACKAL_SENSOR_RECOVERY_STEP_M", "0.75"))
    shortened: list[Frontier] = []
    for frontier in frontiers:
        distance = robot_pose.distance_xy(frontier.pose_map)
        if distance <= max_step_m or distance <= 1e-6:
            shortened.append(frontier)
            continue
        heading = math.atan2(frontier.pose_map.y - robot_pose.y, frontier.pose_map.x - robot_pose.x)
        copy = frontier.model_copy(deep=True)
        copy.pose_map = Pose(
            x=robot_pose.x + math.cos(heading) * max_step_m,
            y=robot_pose.y + math.sin(heading) * max_step_m,
            z=frontier.pose_map.z,
            yaw=frontier.pose_map.yaw,
        )
        copy.path_cost = round(max_step_m, 4)
        copy.metadata = {
            **copy.metadata,
            "recovery_shortened_from": frontier.pose_map.model_dump(mode="json"),
            "recovery_original_distance_m": round(distance, 4),
            "recovery_step_m": round(max_step_m, 4),
        }
        shortened.append(copy)
    return shortened


def _frontiers_from_occupancy_grid(
    message,
    robot_pose: Pose,
    *,
    id_prefix: str = "map_frontier",
    source: str = "slam_occupancy_grid",
    frontier_type: str = "occupancy_grid_frontier",
    semantic_novelty: float = 0.2,
) -> list[Frontier]:
    width = int(message.info.width)
    height = int(message.info.height)
    if width < 3 or height < 3:
        return []
    resolution = float(message.info.resolution)
    origin = message.info.origin.position
    data = np.asarray(message.data, dtype=np.int16).reshape((height, width))
    free = (data >= 0) & (data < 50)
    unknown = data < 0
    if not free.any() or not unknown.any():
        return []
    adjacent_unknown = np.zeros_like(free, dtype=bool)
    adjacent_unknown[1:-1, 1:-1] = (
        unknown[:-2, 1:-1] | unknown[2:, 1:-1] | unknown[1:-1, :-2] | unknown[1:-1, 2:]
    )
    frontier_mask = free & adjacent_unknown
    frontier_mask[[0, -1], :] = False
    frontier_mask[:, [0, -1]] = False
    visited = np.zeros_like(frontier_mask, dtype=bool)
    clusters: list[list[tuple[int, int]]] = []
    ys, xs = np.where(frontier_mask)
    for y, x in zip(ys.tolist(), xs.tolist(), strict=False):
        if visited[y, x] or not frontier_mask[y, x]:
            continue
        cluster = _flood_frontier(frontier_mask, visited, x, y)
        if len(cluster) >= int(os.getenv("JACKAL_MIN_FRONTIER_CELLS", "12")):
            clusters.append(cluster)
    clusters.sort(key=len, reverse=True)
    frontiers: list[Frontier] = []
    max_frontiers = int(os.getenv("JACKAL_MAX_FRONTIERS", "12"))
    for index, cluster in enumerate(clusters[:max_frontiers]):
        mean_x = sum(cell[0] for cell in cluster) / len(cluster)
        mean_y = sum(cell[1] for cell in cluster) / len(cluster)
        map_x = float(origin.x) + (mean_x + 0.5) * resolution
        map_y = float(origin.y) + (mean_y + 0.5) * resolution
        yaw = math.atan2(map_y - robot_pose.y, map_x - robot_pose.x)
        pose = Pose(x=map_x, y=map_y, yaw=yaw)
        unknown_gain = _unknown_area_near_cluster(unknown, cluster, resolution)
        info_gain = max(len(cluster) * resolution * resolution, unknown_gain)
        frontiers.append(
            Frontier(
                id=f"{id_prefix}_{index:02d}",
                pose_map=pose,
                information_gain=round(info_gain, 4),
                place_id=f"{id_prefix}_{index:02d}",
                frontier_type=frontier_type,
                cluster_size_cells=len(cluster),
                path_cost=round(robot_pose.distance_xy(pose), 4),
                semantic_novelty=semantic_novelty,
                viewpoint_quality=round(_viewpoint_quality(robot_pose, pose), 4),
                metadata={
                    "source": source,
                    "unknown_area_m2": round(unknown_gain, 4),
                },
            )
        )
    return frontiers


def _coverage_waypoints_from_occupancy_grid(
    message,
    robot_pose: Pose,
    *,
    id_prefix: str = "map_search_waypoint",
    source: str = "known_map_coverage",
) -> list[Frontier]:
    width = int(message.info.width)
    height = int(message.info.height)
    if width < 3 or height < 3:
        return []
    resolution = float(message.info.resolution)
    origin = message.info.origin.position
    data = np.asarray(message.data, dtype=np.int16).reshape((height, width))
    free = (data >= 0) & (data < 35)
    stride_m = float(os.getenv("JACKAL_COVERAGE_STRIDE_M", "3.0"))
    step = max(1, int(stride_m / max(resolution, 1e-6)))
    candidates: list[tuple[float, Frontier]] = []
    clearance_m = float(os.getenv("JACKAL_COVERAGE_CLEARANCE_M", "0.35"))
    margin = max(2, int(clearance_m / max(resolution, 1e-6)))
    region_size_m = float(os.getenv("JACKAL_COVERAGE_REGION_SIZE_M", "6.0"))
    region_step = max(1, int(region_size_m / max(resolution, 1e-6)))
    region_cols = max(1, math.ceil(width / region_step))
    region_rows = max(1, math.ceil(height / region_step))
    max_sweep_rank = max(1, region_cols * region_rows - 1)
    sweep_origin = os.getenv("JACKAL_COVERAGE_SWEEP_ORIGIN", "northwest").strip().lower()
    for y in range(margin, height - margin, step):
        for x in range(margin, width - margin, step):
            if not free[y, x]:
                continue
            local = free[y - margin : y + margin + 1, x - margin : x + margin + 1]
            if local.mean() < 0.85:
                continue
            map_x = float(origin.x) + (x + 0.5) * resolution
            map_y = float(origin.y) + (y + 0.5) * resolution
            if not _coverage_pose_in_roi(map_x, map_y):
                continue
            pose = Pose(
                x=map_x,
                y=map_y,
                yaw=math.atan2(map_y - robot_pose.y, map_x - robot_pose.x),
            )
            distance = robot_pose.distance_xy(pose)
            min_distance_m = float(os.getenv("JACKAL_COVERAGE_MIN_DISTANCE_M", "0.8"))
            max_distance_m = float(os.getenv("JACKAL_COVERAGE_MAX_DISTANCE_M", "0.0"))
            if distance < min_distance_m:
                continue
            if max_distance_m > 0 and distance > max_distance_m:
                continue
            waypoint_id = f"{id_prefix}_{x:04d}_{y:04d}"
            region_x = int(x // region_step)
            region_y = int(y // region_step)
            sweep_rank = _coverage_sweep_rank(
                region_x=region_x,
                region_y=region_y,
                region_cols=region_cols,
                region_rows=region_rows,
                origin=sweep_origin,
            )
            sweep_priority = 1.0 - min(1.0, max(0.0, sweep_rank / max_sweep_rank))
            sector_degrees = float(os.getenv("JACKAL_COVERAGE_SECTOR_DEGREES", "45"))
            sector = int(
                math.floor(
                    ((_wrap_angle(pose.yaw) + math.pi) / math.radians(max(1.0, sector_degrees)))
                )
            )
            information_gain = 0.25 + min(1.5, distance / 10.0)
            candidates.append(
                (
                    distance,
                    Frontier(
                        id=waypoint_id,
                        pose_map=pose,
                        information_gain=round(information_gain, 4),
                        place_id=waypoint_id,
                        frontier_type="coverage_waypoint",
                        path_cost=round(distance, 4),
                        semantic_novelty=0.1,
                        viewpoint_quality=round(_viewpoint_quality(robot_pose, pose), 4),
                        metadata={
                            "source": source,
                            "coverage_grid_cell": [int(x), int(y)],
                            "coverage_region": f"{source}:r{region_x}_{region_y}",
                            "coverage_region_xy": [region_x, region_y],
                            "coverage_sweep_rank": int(sweep_rank),
                            "coverage_sweep_priority": round(sweep_priority, 4),
                            "coverage_sector": sector,
                            "distance_from_robot_m": round(distance, 4),
                        },
                    ),
                )
            )
    prefer_far = os.getenv("JACKAL_COVERAGE_PREFER_FAR", "1").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }
    ideal_distance_m = float(os.getenv("JACKAL_COVERAGE_IDEAL_DISTANCE_M", "0.0"))
    if ideal_distance_m > 0:
        candidates.sort(
            key=lambda item: (
                abs(item[0] - ideal_distance_m),
                -item[0] if prefer_far else item[0],
            )
        )
    else:
        candidates.sort(key=lambda item: item[0], reverse=prefer_far)
    max_frontiers = int(os.getenv("JACKAL_MAX_COVERAGE_WAYPOINTS", "24"))
    return [frontier for _, frontier in candidates[:max_frontiers]]


def _coverage_pose_in_roi(map_x: float, map_y: float) -> bool:
    min_x = _optional_env_float("JACKAL_COVERAGE_MIN_X_M")
    max_x = _optional_env_float("JACKAL_COVERAGE_MAX_X_M")
    min_y = _optional_env_float("JACKAL_COVERAGE_MIN_Y_M")
    max_y = _optional_env_float("JACKAL_COVERAGE_MAX_Y_M")
    if min_x is not None and map_x < min_x:
        return False
    if max_x is not None and map_x > max_x:
        return False
    if min_y is not None and map_y < min_y:
        return False
    if max_y is not None and map_y > max_y:
        return False
    return True


def _optional_env_float(name: str) -> float | None:
    value = os.getenv(name)
    if value is None or not value.strip():
        return None
    try:
        return float(value)
    except ValueError:
        return None


def _coverage_sweep_rank(
    *,
    region_x: int,
    region_y: int,
    region_cols: int,
    region_rows: int,
    origin: str,
) -> int:
    north_first = "north" in origin
    west_first = "west" in origin
    row = (region_rows - 1 - region_y) if north_first else region_y
    base_col = region_x if west_first else (region_cols - 1 - region_x)
    if row % 2:
        col = region_cols - 1 - base_col
    else:
        col = base_col
    return max(0, min(region_cols * region_rows - 1, row * region_cols + col))


def _combine_frontiers(left: list[Frontier], right: list[Frontier]) -> list[Frontier]:
    max_frontiers = int(os.getenv("JACKAL_MAPLESS_COMBINED_MAX_FRONTIERS", "24"))
    seen: set[str] = set()
    combined: list[Frontier] = []
    for frontier in left + right:
        if frontier.id in seen:
            continue
        seen.add(frontier.id)
        combined.append(frontier)
        if len(combined) >= max_frontiers:
            break
    return combined


def _flood_frontier(
    mask: np.ndarray,
    visited: np.ndarray,
    start_x: int,
    start_y: int,
) -> list[tuple[int, int]]:
    height, width = mask.shape
    stack = [(start_x, start_y)]
    visited[start_y, start_x] = True
    cluster: list[tuple[int, int]] = []
    while stack:
        x, y = stack.pop()
        cluster.append((x, y))
        for nx, ny in ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)):
            if nx <= 0 or ny <= 0 or nx >= width - 1 or ny >= height - 1:
                continue
            if visited[ny, nx] or not mask[ny, nx]:
                continue
            visited[ny, nx] = True
            stack.append((nx, ny))
    return cluster


def _unknown_area_near_cluster(
    unknown: np.ndarray,
    cluster: list[tuple[int, int]],
    resolution: float,
) -> float:
    height, width = unknown.shape
    radius_cells = max(
        2,
        int(float(os.getenv("JACKAL_FRONTIER_GAIN_RADIUS_M", "1.25")) / max(resolution, 1e-6)),
    )
    cells: set[tuple[int, int]] = set()
    for x, y in cluster:
        x0 = max(0, x - radius_cells)
        x1 = min(width - 1, x + radius_cells)
        y0 = max(0, y - radius_cells)
        y1 = min(height - 1, y + radius_cells)
        ys, xs = np.where(unknown[y0 : y1 + 1, x0 : x1 + 1])
        for local_y, local_x in zip(ys.tolist(), xs.tolist(), strict=False):
            cells.add((x0 + local_x, y0 + local_y))
    return len(cells) * resolution * resolution


def _viewpoint_quality(robot_pose: Pose, target_pose: Pose) -> float:
    distance = robot_pose.distance_xy(target_pose)
    heading = math.atan2(target_pose.y - robot_pose.y, target_pose.x - robot_pose.x)
    heading_error = abs(_wrap_angle(heading - robot_pose.yaw))
    distance_score = max(0.0, 1.0 - abs(distance - 2.0) / 8.0)
    heading_score = max(0.0, 1.0 - heading_error / math.pi)
    return max(0.0, min(1.0, 0.6 * distance_score + 0.4 * heading_score))


def _costmap_risk_at_pose(message, pose: Pose) -> float:
    if message is None:
        return 0.0
    width = int(message.info.width)
    height = int(message.info.height)
    if width <= 0 or height <= 0:
        return 0.0
    resolution = float(message.info.resolution)
    if resolution <= 0:
        return 0.0
    origin = message.info.origin.position
    x = int((pose.x - float(origin.x)) / resolution)
    y = int((pose.y - float(origin.y)) / resolution)
    if x < 0 or y < 0 or x >= width or y >= height:
        return 0.3
    data = np.asarray(message.data, dtype=np.int16).reshape((height, width))
    radius = max(1, int(float(os.getenv("JACKAL_COSTMAP_RISK_RADIUS_M", "0.45")) / resolution))
    local = data[
        max(0, y - radius) : min(height, y + radius + 1),
        max(0, x - radius) : min(width, x + radius + 1),
    ]
    if local.size == 0:
        return 0.0
    known = local[local >= 0]
    if known.size == 0:
        return 0.25
    max_cost = float(np.max(known))
    mean_cost = float(np.mean(known))
    return round(max(0.0, min(1.0, 0.75 * max_cost / 100.0 + 0.25 * mean_cost / 100.0)), 4)


def _path_length(poses: Sequence) -> float:
    if len(poses) < 2:
        return 0.0
    total = 0.0
    previous = poses[0].pose.position
    for item in poses[1:]:
        position = item.pose.position
        total += math.hypot(
            float(position.x) - float(previous.x), float(position.y) - float(previous.y)
        )
        previous = position
    return total


def _local_control_recovery_allowed(goal_id: str, current_pose: Pose, goal_pose: Pose) -> bool:
    if not _env_flag("JACKAL_NAV2_FALLBACK_TO_LOCAL_CONTROL", default=True):
        return False
    if _is_map_file_coverage_goal_id(goal_id):
        if not _env_flag("JACKAL_MAP_FILE_LOCAL_CONTROL_ENABLED", default=False):
            return False
        max_distance_m = float(os.getenv("JACKAL_MAP_FILE_LOCAL_CONTROL_MAX_M", "4.5"))
        return current_pose.distance_xy(goal_pose) <= max_distance_m
    if _is_local_control_recovery_goal_id(goal_id):
        max_distance_m = float(os.getenv("JACKAL_SENSOR_RECOVERY_MAX_LOCAL_CONTROL_M", "2.0"))
        return current_pose.distance_xy(goal_pose) <= max_distance_m
    return False


def _runtime_status_parts(
    status_entry: tuple[FrontierStatus, float] | tuple[FrontierStatus, float, Pose | None],
) -> tuple[FrontierStatus, float, Pose | None]:
    if len(status_entry) == 2:
        status, updated_at = status_entry
        return status, updated_at, None
    status, updated_at, pose = status_entry
    return status, updated_at, pose


def _is_map_file_coverage_goal_id(goal_id: str) -> bool:
    return "map_file_search_waypoint_" in goal_id.lower()


def _is_local_control_recovery_goal_id(goal_id: str) -> bool:
    normalized_goal_id = goal_id.lower()
    return any(
        token in normalized_goal_id
        for token in (
            "sensor_recovery_",
            "scan_viewpoint_",
            "local_spoke_",
        )
    )


def _stamp_seconds(stamp) -> float | None:
    if stamp is None:
        return None
    try:
        return float(stamp.sec) + float(stamp.nanosec) / 1_000_000_000.0
    except (AttributeError, TypeError, ValueError):
        return None


def _pose_is_finite(pose: Pose) -> bool:
    return all(
        math.isfinite(value)
        for value in (
            pose.x,
            pose.y,
            pose.z,
            pose.yaw,
        )
    )


def _raw_image_to_jpeg(message) -> bytes:
    from io import BytesIO

    from PIL import Image

    encoding = str(getattr(message, "encoding", "")).lower()
    height = int(message.height)
    width = int(message.width)
    step = int(message.step)
    if height <= 0 or width <= 0 or step <= 0:
        raise ValueError("image dimensions are invalid")

    if encoding in {"rgb8", "bgr8", "8uc3"}:
        channels = 3
        rows = np.frombuffer(message.data, dtype=np.uint8).reshape((height, step))
        array = rows[:, : width * channels].reshape((height, width, channels))
        if encoding == "bgr8":
            array = array[:, :, ::-1]
        image = Image.fromarray(array, mode="RGB")
    elif encoding in {"rgba8", "bgra8", "8uc4"}:
        channels = 4
        rows = np.frombuffer(message.data, dtype=np.uint8).reshape((height, step))
        array = rows[:, : width * channels].reshape((height, width, channels))
        if encoding == "bgra8":
            array = array[:, :, [2, 1, 0, 3]]
        image = Image.fromarray(array, mode="RGBA").convert("RGB")
    elif encoding in {"mono8", "8uc1"}:
        rows = np.frombuffer(message.data, dtype=np.uint8).reshape((height, step))
        image = Image.fromarray(rows[:, :width], mode="L").convert("RGB")
    else:
        raise ValueError(f"unsupported raw camera encoding {encoding!r}")

    output = BytesIO()
    quality = int(os.getenv("JACKAL_CAMERA_JPEG_QUALITY", "82"))
    image.save(output, format="JPEG", quality=max(1, min(95, quality)))
    return output.getvalue()


def _env_flag(name: str, *, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _is_world_cloud(cloud: dict[str, Any]) -> bool:
    frame_id = str(cloud.get("frame_id", "")).lstrip("/")
    return frame_id in {"map", "odom"}


def _is_map_cloud_topic(topic: str) -> bool:
    normalized = topic.strip().lower()
    return (
        "rtabmap" in normalized
        or normalized.endswith("cloud_map")
        or normalized.endswith("live_cloud")
    )
