from __future__ import annotations

import asyncio
import threading
import time
from pathlib import Path

from jackal_kg_agent.audio import PiperTTSService
from jackal_kg_agent.events import EventBus
from jackal_kg_agent.kg_memory import InMemoryKnowledgeGraph
from jackal_kg_agent.mission_manager import (
    MissionManager,
    MissionRuntime,
    _canonical_object_id,
    _fast_accept_candidate,
    _frontier_recovery_goals,
    _is_near_frontier,
    _prioritize_coverage_sweep,
    _should_retry_frontier_after_progress,
    _vlm_timeout_candidate,
)
from jackal_kg_agent.models import (
    Frontier,
    FrontierStatus,
    Mission,
    MissionIntent,
    MissionState,
    ObjectCandidate,
    Pose,
    RobotMode,
    RobotState,
)
from jackal_kg_agent.planner import FrontierPlanner
from jackal_kg_agent.robot import Ros2GazeboRobotAdapter


def test_is_near_frontier_uses_configured_distance_tolerance(monkeypatch):
    robot_pose = Pose(x=3.10, y=0.86)
    frontier_pose = Pose(x=3.20, y=0.70)

    monkeypatch.setenv("JACKAL_FRONTIER_REACHED_TOLERANCE_M", "0.35")
    assert _is_near_frontier(robot_pose, frontier_pose)

    monkeypatch.setenv("JACKAL_FRONTIER_REACHED_TOLERANCE_M", "0.05")
    assert not _is_near_frontier(robot_pose, frontier_pose)


def test_frontier_recovery_goals_can_be_limited_for_benchmarks(monkeypatch):
    frontier_pose = Pose(x=1.0, y=2.0, yaw=0.5)

    monkeypatch.setenv("JACKAL_NAV_RECOVERY_RADIUS_M", "0.85")
    monkeypatch.setenv("JACKAL_NAV_RECOVERY_ATTEMPTS", "2")
    goals = _frontier_recovery_goals(frontier_pose)

    assert len(goals) == 2
    assert goals[0] == frontier_pose


def test_frontier_recovery_goals_disable_offsets_when_radius_is_zero(monkeypatch):
    frontier_pose = Pose(x=1.0, y=2.0, yaw=0.5)

    monkeypatch.setenv("JACKAL_NAV_RECOVERY_RADIUS_M", "0")
    monkeypatch.setenv("JACKAL_NAV_RECOVERY_ATTEMPTS", "9")
    goals = _frontier_recovery_goals(frontier_pose)

    assert goals == [frontier_pose]


def test_far_frontier_is_retried_when_navigation_makes_useful_progress(monkeypatch):
    frontier = Frontier(
        id="map_file_search_waypoint_1",
        pose_map=Pose(x=10.0, y=0.0),
        information_gain=1.0,
        frontier_type="map_file_coverage_waypoint",
    )

    monkeypatch.setenv("JACKAL_FRONTIER_RETRY_PROGRESS_M", "0.75")
    monkeypatch.setenv("JACKAL_FRONTIER_RETRY_MIN_REMAINING_M", "2.0")
    assert _should_retry_frontier_after_progress(
        frontier,
        Pose(x=0.0, y=0.0),
        Pose(x=4.0, y=0.0),
    )


def test_far_frontier_is_not_retried_without_progress(monkeypatch):
    frontier = Frontier(
        id="map_file_search_waypoint_1",
        pose_map=Pose(x=10.0, y=0.0),
        information_gain=1.0,
        frontier_type="map_file_coverage_waypoint",
    )

    monkeypatch.setenv("JACKAL_FRONTIER_RETRY_PROGRESS_M", "0.75")
    assert not _should_retry_frontier_after_progress(
        frontier,
        Pose(x=0.0, y=0.0),
        Pose(x=0.1, y=0.0),
    )


def test_coverage_sweep_queue_limits_planner_to_next_unclosed_regions(monkeypatch):
    monkeypatch.setenv("JACKAL_COVERAGE_SWEEP_QUEUE_ENABLED", "1")
    monkeypatch.setenv("JACKAL_COVERAGE_SWEEP_RANK_WINDOW", "1")
    monkeypatch.setenv("JACKAL_COVERAGE_SWEEP_REGION_LIMIT", "2")
    kg = InMemoryKnowledgeGraph()
    closed = Frontier(
        id="closed_a",
        pose_map=Pose(x=0.0, y=0.0),
        information_gain=1.0,
        status=FrontierStatus.UNREACHABLE,
        metadata={"coverage_region": "map:r0_0", "coverage_sweep_rank": 1},
    )
    kg.upsert_frontier(closed)
    frontiers = [
        Frontier(
            id="closed_b",
            pose_map=Pose(x=1.0, y=0.0),
            information_gain=1.0,
            metadata={"coverage_region": "map:r0_0", "coverage_sweep_rank": 1},
        ),
        Frontier(
            id="next_a",
            pose_map=Pose(x=2.0, y=0.0),
            information_gain=1.0,
            metadata={"coverage_region": "map:r0_1", "coverage_sweep_rank": 2},
        ),
        Frontier(
            id="next_b",
            pose_map=Pose(x=3.0, y=0.0),
            information_gain=1.0,
            metadata={"coverage_region": "map:r0_2", "coverage_sweep_rank": 3},
        ),
        Frontier(
            id="later",
            pose_map=Pose(x=4.0, y=0.0),
            information_gain=1.0,
            metadata={"coverage_region": "map:r0_3", "coverage_sweep_rank": 6},
        ),
    ]

    prioritized = _prioritize_coverage_sweep(frontiers, kg, "mission_1")

    assert [frontier.id for frontier in prioritized] == ["next_a", "next_b"]


class StaticRobot:
    def __init__(self) -> None:
        self._state = RobotState(robot_id="test_robot", pose=Pose(x=0.0, y=0.0))

    def state(self) -> RobotState:
        return self._state


class RecoveryFrontierRobot(StaticRobot):
    def recovery_frontiers(self) -> list[Frontier]:
        return [
            Frontier(
                id="scan_viewpoint_00",
                pose_map=Pose(x=1.2, y=0.0),
                information_gain=1.3,
                frontier_type="lidar_viewpoint",
                path_cost=1.2,
            )
        ]

    async def estimate_frontier_costs(self, frontiers: list[Frontier]) -> list[Frontier]:
        for frontier in frontiers:
            frontier.nav2_reachable = True
            frontier.path_cost = frontier.path_cost or 1.2
        return frontiers


class UnreachableRecoveryFrontierRobot(RecoveryFrontierRobot):
    async def estimate_frontier_costs(self, frontiers: list[Frontier]) -> list[Frontier]:
        for frontier in frontiers:
            frontier.nav2_reachable = False
            frontier.path_cost = frontier.path_cost or 1.2
        return frontiers


class SlowPlanningPerception:
    def __init__(self) -> None:
        self.calls = 0
        self.active = 0
        self.max_active = 0
        self._lock = threading.Lock()

    def plan_next_frontier(self, *, query: str, robot_pose: Pose, frontiers: list[Frontier]):
        _ = (query, robot_pose, frontiers)
        with self._lock:
            self.calls += 1
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        try:
            time.sleep(0.12)
            return {
                "status": "ok",
                "frontier_id": "frontier_2",
                "confidence": 0.95,
                "reason": "Isolated VLM planner selected frontier_2.",
                "semantic_novelty": 0.7,
                "kg_relevance": 0.3,
            }
        finally:
            with self._lock:
                self.active -= 1


class NoopPerception:
    def detect(self, target_text: str, robot_pose: Pose):
        _ = (target_text, robot_pose)
        return []


class BlockingNavigationRobot:
    def __init__(self) -> None:
        self._state = RobotState(robot_id="test_robot", pose=Pose(x=0.0, y=0.0))
        self.navigate_calls = 0
        self.cancel_calls = 0
        self.zero_velocity_calls = 0

    def state(self) -> RobotState:
        return self._state

    def frontiers(self) -> list[Frontier]:
        return [
            Frontier(
                id="frontier_blocking",
                pose_map=Pose(x=2.0, y=0.0),
                information_gain=2.0,
            )
        ]

    async def estimate_frontier_costs(self, frontiers: list[Frontier]) -> list[Frontier]:
        for frontier in frontiers:
            frontier.path_cost = 2.0
            frontier.nav2_reachable = True
        return frontiers

    async def navigate_to_pose(self, pose: Pose, goal_id: str) -> bool:
        _ = (pose, goal_id)
        self.navigate_calls += 1
        await asyncio.sleep(10)
        return False

    async def active_scan(self, degrees: int = 360) -> None:
        _ = degrees

    async def cancel_navigation(self) -> None:
        self.cancel_calls += 1

    async def publish_zero_velocity(self) -> None:
        self.zero_velocity_calls += 1


class NavigationViewPerception:
    max_candidates_per_scan = 3

    def __init__(self) -> None:
        self.calls = 0

    def detect(self, target_text: str, robot_pose: Pose):
        _ = (target_text, robot_pose)
        self.calls += 1
        if self.calls < 2:
            return []
        return [
            ObjectCandidate(
                candidate_id="cand_nav_backpack",
                label="red backpack",
                category="backpack",
                confidence=0.91,
                model="test_navigation_view_detector",
                map_pose=Pose(x=2.0, y=0.0),
                attributes={"color": "red"},
            )
        ]

    def verify_candidate(self, target_text: str, candidate: ObjectCandidate):
        _ = target_text
        verified = candidate.model_copy(deep=True)
        verified.verification = {
            "status": "verified",
            "vlm_answer": {
                "is_target": True,
                "confidence": verified.confidence,
                "reason": "test verifier",
                "model": "google/gemma-test",
            },
        }
        return verified


class SlowVerifierPerception:
    max_candidates_per_scan = 3

    def __init__(self) -> None:
        self.calls = 0

    def detect(self, target_text: str, robot_pose: Pose):
        _ = (target_text, robot_pose)
        return []

    def verify_candidate(self, target_text: str, candidate: ObjectCandidate):
        _ = target_text
        self.calls += 1
        time.sleep(0.05)
        verified = candidate.model_copy(deep=True)
        verified.confidence = 0.91
        verified.verification = {
            "status": "verified",
            "vlm_answer": {
                "is_target": True,
                "confidence": 0.91,
                "reason": "slow verifier eventually confirms the target",
                "model": "google/gemma-test",
            },
        }
        return verified


class CountingVerifierPerception:
    max_candidates_per_scan = 3

    def __init__(self) -> None:
        self.calls = 0

    def detect(self, target_text: str, robot_pose: Pose):
        _ = (target_text, robot_pose)
        return []

    def verify_candidate(self, target_text: str, candidate: ObjectCandidate):
        _ = target_text
        self.calls += 1
        verified = candidate.model_copy(deep=True)
        verified.confidence = 0.92
        verified.verification = {
            "status": "verified",
            "vlm_answer": {
                "is_target": True,
                "confidence": 0.92,
                "object_label": "red backpack",
                "attributes": {"color": "red"},
                "reason": "Gemma sees a red bag shape with straps.",
                "model": "google/gemma-4-E2B-it",
            },
        }
        return verified


def test_vlm_verification_timeout_waits_for_resident_result(tmp_path, monkeypatch):
    monkeypatch.setenv("JACKAL_FAST_ACCEPT_LOCAL_CANDIDATES", "0")
    monkeypatch.setenv("JACKAL_VLM_VERIFY_TIMEOUT_S", "0.01")
    monkeypatch.setenv("JACKAL_VLM_VERIFY_WAIT_ON_TIMEOUT", "1")

    async def exercise():
        kg = InMemoryKnowledgeGraph()
        event_bus = EventBus()
        perception = SlowVerifierPerception()
        runtime = MissionRuntime(
            kg=kg,
            robot=StaticRobot(),
            planner=FrontierPlanner(kg),
            perception=perception,
            tts=PiperTTSService(Path(tmp_path) / "tts"),
            event_bus=event_bus,
        )
        manager = MissionManager(runtime)
        mission = kg.create_mission(
            Mission(
                intent="find_object",
                target_text="red backpack",
                started_at="2026-05-21T00:00:00Z",
            )
        )
        candidate = ObjectCandidate(
            candidate_id="cand_slow",
            label="red backpack",
            category="backpack",
            confidence=0.76,
            model="color_blob_cluster_sanity",
            attributes={"color": "red"},
        )
        found = await manager._verify_candidates(mission.id, "red backpack", [candidate])
        return found, perception, event_bus

    found, perception, event_bus = asyncio.run(exercise())

    assert found is not None
    assert found.confirmed
    assert perception.calls == 1
    statuses = [
        event.get("status") for event in event_bus.history if event.get("type") == "vlm_debug"
    ]
    assert "soft_timeout_waiting" in statuses


def test_navigation_time_perception_can_finish_before_nav_timeout(tmp_path, monkeypatch):
    monkeypatch.setenv("JACKAL_VLM_PLANNING_ENABLED", "0")
    monkeypatch.setenv("JACKAL_FAST_ACCEPT_LOCAL_CANDIDATES", "1")
    monkeypatch.setenv("JACKAL_FAST_ACCEPT_MIN_CONFIDENCE", "0.5")
    monkeypatch.setenv("JACKAL_NAVIGATION_PERCEPTION_ENABLED", "1")
    monkeypatch.setenv("JACKAL_NAVIGATION_PERCEPTION_INTERVAL_S", "0.02")
    monkeypatch.setenv("JACKAL_FRONTIER_NAVIGATION_TIMEOUT_S", "5")
    monkeypatch.setenv("JACKAL_MAX_MISSION_DURATION_S", "10")

    async def exercise():
        kg = InMemoryKnowledgeGraph()
        robot = BlockingNavigationRobot()
        runtime = MissionRuntime(
            kg=kg,
            robot=robot,
            planner=FrontierPlanner(kg),
            perception=NavigationViewPerception(),
            tts=PiperTTSService(Path(tmp_path) / "tts"),
            event_bus=EventBus(),
        )
        manager = MissionManager(runtime)
        intent = MissionIntent(intent="find_object", target_text="red backpack")
        mission = await manager.start_find_object(intent, run_background=False)
        return mission, robot, runtime

    mission, robot, runtime = asyncio.run(exercise())

    assert mission.state == MissionState.FOUND
    assert mission.result == "found"
    assert robot.cancel_calls >= 1
    phases = [
        event["phase"]
        for event in runtime.event_bus.history
        if event.get("type") == "candidate_detections"
    ]
    assert any(phase.startswith("navigation_attempt_") for phase in phases)


def test_color_blob_candidate_cannot_fast_accept_without_vlm(monkeypatch):
    monkeypatch.setenv("JACKAL_FAST_ACCEPT_LOCAL_CANDIDATES", "1")
    monkeypatch.setenv("JACKAL_FAST_ACCEPT_MIN_CONFIDENCE", "0.5")
    for model in ["color_blob_sanity", "color_blob_cluster_sanity"]:
        candidate = ObjectCandidate(
            label="red backpack",
            category="backpack",
            confidence=0.95,
            model=model,
            attributes={"color": "red"},
        )

        assert _fast_accept_candidate("red backpack", candidate) is None


def test_canonical_object_id_uses_target_not_open_laptop_label():
    candidate = ObjectCandidate(
        label="open laptop",
        category="laptop",
        confidence=0.95,
        model="color_blob_sanity",
    )

    assert _canonical_object_id("open laptop", candidate) == "object_laptop_001"


def test_canonical_object_id_preserves_descriptive_catalog_targets():
    candidate = ObjectCandidate(
        label="bottle",
        category="bottle",
        confidence=0.95,
        model="yolo:yolov8n.pt",
    )

    assert _canonical_object_id("water bottle", candidate) == "object_water_bottle_001"
    assert _canonical_object_id("yellow hard hat", candidate) == "object_yellow_hard_hat_001"


def test_require_vlm_for_found_bypasses_local_fast_accept(tmp_path, monkeypatch):
    monkeypatch.setenv("JACKAL_FAST_ACCEPT_LOCAL_CANDIDATES", "1")
    monkeypatch.setenv("JACKAL_FAST_ACCEPT_MIN_CONFIDENCE", "0.5")
    monkeypatch.setenv("JACKAL_REQUIRE_VLM_FOR_FOUND", "1")

    async def exercise():
        kg = InMemoryKnowledgeGraph()
        event_bus = EventBus()
        perception = CountingVerifierPerception()
        runtime = MissionRuntime(
            kg=kg,
            robot=StaticRobot(),
            planner=FrontierPlanner(kg),
            perception=perception,
            tts=PiperTTSService(Path(tmp_path) / "tts"),
            event_bus=event_bus,
        )
        manager = MissionManager(runtime)
        mission = kg.create_mission(
            Mission(
                intent="find_object",
                target_text="red backpack",
                started_at="2026-05-24T00:00:00Z",
            )
        )
        candidate = ObjectCandidate(
            candidate_id="cand_yolo_backpack",
            label="backpack",
            category="backpack",
            confidence=0.91,
            model="yolo:yolov8n.pt",
            attributes={},
        )
        found = await manager._verify_candidates(mission.id, "red backpack", [candidate])
        return found, perception, event_bus

    found, perception, event_bus = asyncio.run(exercise())

    assert found is not None
    assert found.confirmed
    assert perception.calls == 1
    verified_events = [
        event for event in event_bus.history if event.get("type") == "candidate_verified"
    ]
    assert verified_events[-1]["candidate"]["verification"]["vlm_answer"]["model"].startswith(
        "google/gemma"
    )


def test_vlm_timeout_does_not_accept_color_blob_by_default(monkeypatch):
    monkeypatch.delenv("JACKAL_ACCEPT_HIGH_CONFIDENCE_ON_VLM_TIMEOUT", raising=False)
    candidate = ObjectCandidate(
        label="red backpack",
        category="backpack",
        confidence=0.95,
        model="color_blob_sanity",
        attributes={"color": "red"},
    )

    verified = _vlm_timeout_candidate("red backpack", candidate, 3.0)

    assert verified.verification["status"] == "timeout"
    assert verified.verification["vlm_answer"]["is_target"] is False


def test_start_find_object_supersedes_previous_running_mission(tmp_path, monkeypatch):
    monkeypatch.setenv("JACKAL_VLM_PLANNING_ENABLED", "0")
    monkeypatch.setenv("JACKAL_MAX_MISSION_DURATION_S", "30")

    async def exercise():
        kg = InMemoryKnowledgeGraph()
        robot = BlockingNavigationRobot()
        runtime = MissionRuntime(
            kg=kg,
            robot=robot,
            planner=FrontierPlanner(kg),
            perception=NoopPerception(),
            tts=PiperTTSService(Path(tmp_path) / "tts"),
            event_bus=EventBus(),
        )
        manager = MissionManager(runtime)
        intent = MissionIntent(intent="find_object", target_text="red backpack")
        first = await manager.start_find_object(intent, run_background=True)
        deadline = time.monotonic() + 1.0
        while robot.navigate_calls == 0 and time.monotonic() < deadline:
            await asyncio.sleep(0.01)

        second = await manager.start_find_object(intent, run_background=True)
        first_after = kg.missions[first.id]
        await manager.cancel(second.id)
        return first_after, robot

    first_after, robot = asyncio.run(exercise())

    assert first_after.state == MissionState.ABORTED
    assert first_after.result == "superseded"
    assert robot.cancel_calls >= 2


def test_vlm_planning_is_single_flight_and_nonblocking(monkeypatch, tmp_path):
    monkeypatch.setenv("JACKAL_VLM_PLANNING_ENABLED", "1")
    monkeypatch.setenv("JACKAL_VLM_PLANNING_TIMEOUT_S", "0.02")
    monkeypatch.setenv("JACKAL_VLM_PLANNING_MAX_FRONTIERS", "3")
    monkeypatch.setenv("JACKAL_VLM_PLANNING_BUSY_NOTICE_INTERVAL_S", "999")

    kg = InMemoryKnowledgeGraph()
    event_bus = EventBus()
    perception = SlowPlanningPerception()
    runtime = MissionRuntime(
        kg=kg,
        robot=StaticRobot(),
        planner=FrontierPlanner(kg),
        perception=perception,
        tts=PiperTTSService(Path(tmp_path) / "tts"),
        event_bus=event_bus,
    )
    manager = MissionManager(runtime)
    frontiers = [
        Frontier(
            id="frontier_1",
            pose_map=Pose(x=1.0, y=0.0),
            information_gain=1.0,
            path_cost=1.0,
            safety_risk=0.1,
        ),
        Frontier(
            id="frontier_2",
            pose_map=Pose(x=2.0, y=0.0),
            information_gain=2.0,
            path_cost=2.0,
            safety_risk=0.1,
        ),
    ]

    async def exercise():
        initial_results = await asyncio.gather(
            *[
                manager._apply_vlm_planning_advice(
                    mission_id="mission_test",
                    target_text="red backpack",
                    frontier=frontiers[0],
                    frontiers=frontiers,
                )
                for _ in range(5)
            ]
        )
        await asyncio.sleep(0.14)
        completed_result = await manager._apply_vlm_planning_advice(
            mission_id="mission_test",
            target_text="red backpack",
            frontier=frontiers[0],
            frontiers=frontiers,
        )
        return initial_results, completed_result

    initial_results, completed_result = asyncio.run(exercise())

    assert [item.id for item in initial_results] == ["frontier_1"] * 5
    assert completed_result.id == "frontier_2"
    assert perception.calls == 1
    assert perception.max_active == 1
    advice_events = [
        event for event in event_bus.history if event.get("type") == "vlm_planner_advice"
    ]
    statuses = [event["advice"]["status"] for event in advice_events]
    assert "in_flight" in statuses
    assert statuses.count("ok") == 1


def test_filter_candidate_frontiers_rejects_far_unreachable_and_unvalidated(monkeypatch, tmp_path):
    monkeypatch.setenv("JACKAL_MAX_FRONTIER_GOAL_DISTANCE_M", "5")
    monkeypatch.setenv("JACKAL_REQUIRE_NAV2_REACHABLE_FRONTIERS", "1")
    monkeypatch.setenv("JACKAL_SKIP_NAV2_UNREACHABLE_FRONTIERS", "1")

    kg = InMemoryKnowledgeGraph()
    runtime = MissionRuntime(
        kg=kg,
        robot=StaticRobot(),
        planner=FrontierPlanner(kg),
        perception=NoopPerception(),
        tts=PiperTTSService(Path(tmp_path) / "tts"),
        event_bus=EventBus(),
    )
    manager = MissionManager(runtime)
    frontiers = [
        Frontier(
            id="good",
            pose_map=Pose(x=3.0, y=0.0),
            information_gain=1.0,
            nav2_reachable=True,
        ),
        Frontier(
            id="far",
            pose_map=Pose(x=8.0, y=0.0),
            information_gain=1.0,
            nav2_reachable=True,
        ),
        Frontier(
            id="unreachable",
            pose_map=Pose(x=2.0, y=0.0),
            information_gain=1.0,
            nav2_reachable=False,
        ),
        Frontier(
            id="unvalidated",
            pose_map=Pose(x=4.0, y=0.0),
            information_gain=1.0,
            nav2_reachable=None,
        ),
    ]

    async def exercise():
        return await manager._filter_candidate_frontiers(
            mission_id="mission_test",
            target_text="red backpack",
            frontiers=frontiers,
            start_pose=Pose(x=0.0, y=0.0),
            max_distance_from_start=100.0,
        )

    filtered = asyncio.run(exercise())

    assert [frontier.id for frontier in filtered] == ["good"]
    events = [event for event in runtime.event_bus.history if event["type"] == "planner_decision"]
    assert {event["action"] for event in events} == {
        "reject_frontier_goal_distance_limit",
        "reject_frontier_nav2_unreachable",
        "reject_frontier_nav2_unvalidated",
    }


def test_filter_candidate_frontiers_uses_sensor_recovery_when_all_nav2_frontiers_fail(
    monkeypatch, tmp_path
):
    monkeypatch.setenv("JACKAL_MAX_FRONTIER_GOAL_DISTANCE_M", "5")
    monkeypatch.setenv("JACKAL_REQUIRE_NAV2_REACHABLE_FRONTIERS", "1")
    monkeypatch.setenv("JACKAL_SKIP_NAV2_UNREACHABLE_FRONTIERS", "1")

    kg = InMemoryKnowledgeGraph()
    runtime = MissionRuntime(
        kg=kg,
        robot=RecoveryFrontierRobot(),
        planner=FrontierPlanner(kg),
        perception=NoopPerception(),
        tts=PiperTTSService(Path(tmp_path) / "tts"),
        event_bus=EventBus(),
    )
    manager = MissionManager(runtime)
    frontiers = [
        Frontier(
            id="bad_map_frontier",
            pose_map=Pose(x=-7.0, y=-1.0),
            information_gain=2.0,
            nav2_reachable=False,
        )
    ]

    async def exercise():
        return await manager._filter_candidate_frontiers(
            mission_id="mission_test",
            target_text="red backpack",
            frontiers=frontiers,
            start_pose=Pose(x=0.0, y=0.0),
            max_distance_from_start=100.0,
        )

    filtered = asyncio.run(exercise())

    assert [frontier.id for frontier in filtered] == ["sensor_recovery_scan_viewpoint_00"]
    assert filtered[0].frontier_type == "sensor_recovery_lidar_viewpoint"
    assert filtered[0].metadata["recovery_reason"] == "all SLAM/costmap frontiers failed filtering"
    assert any(
        event.get("action") == "sensor_recovery_frontiers" for event in runtime.event_bus.history
    )


def test_sensor_recovery_allows_short_lidar_goal_when_nav2_path_check_fails(monkeypatch, tmp_path):
    monkeypatch.setenv("JACKAL_MAX_FRONTIER_GOAL_DISTANCE_M", "5")
    monkeypatch.setenv("JACKAL_REQUIRE_NAV2_REACHABLE_FRONTIERS", "1")
    monkeypatch.setenv("JACKAL_SKIP_NAV2_UNREACHABLE_FRONTIERS", "1")
    monkeypatch.setenv("JACKAL_SENSOR_RECOVERY_ALLOW_LOCAL_CONTROL", "1")
    monkeypatch.setenv("JACKAL_SENSOR_RECOVERY_MAX_LOCAL_CONTROL_M", "2.0")

    kg = InMemoryKnowledgeGraph()
    runtime = MissionRuntime(
        kg=kg,
        robot=UnreachableRecoveryFrontierRobot(),
        planner=FrontierPlanner(kg),
        perception=NoopPerception(),
        tts=PiperTTSService(Path(tmp_path) / "tts"),
        event_bus=EventBus(),
    )
    manager = MissionManager(runtime)

    async def exercise():
        return await manager._filter_candidate_frontiers(
            mission_id="mission_test",
            target_text="red backpack",
            frontiers=[
                Frontier(
                    id="bad_map_frontier",
                    pose_map=Pose(x=-7.0, y=-1.0),
                    information_gain=2.0,
                    nav2_reachable=False,
                )
            ],
            start_pose=Pose(x=0.0, y=0.0),
            max_distance_from_start=100.0,
        )

    filtered = asyncio.run(exercise())

    assert [frontier.id for frontier in filtered] == ["sensor_recovery_scan_viewpoint_00"]
    assert filtered[0].metadata["local_control_allowed"] is True


class FakeTwist:
    def __init__(self) -> None:
        self.linear = type("Vector", (), {"x": 0.0})()
        self.angular = type("Vector", (), {"z": 0.0})()


class FakePublisher:
    def __init__(self) -> None:
        self.messages = []

    def publish(self, message) -> None:
        self.messages.append(message)


class FakeGoalHandle:
    def __init__(self) -> None:
        self.cancelled = False

    def cancel_goal_async(self) -> None:
        self.cancelled = True


def test_ros2_gazebo_estop_clears_active_goal_and_cancels_nav2_handle():
    adapter = object.__new__(Ros2GazeboRobotAdapter)
    publisher = FakePublisher()
    goal_handle = FakeGoalHandle()
    adapter._state = RobotState(
        robot_id="j100_kg",
        pose=Pose(x=1.0, y=2.0),
        mode=RobotMode.AUTONOMOUS,
        active_goal="map_frontier_02_attempt_4",
    )
    adapter._cancel_navigation = False
    adapter._current_nav2_goal = goal_handle
    adapter._manual_command_active = True
    adapter._tf_map_odom = None
    adapter._tf_odom_base = None
    adapter.event_bus = None
    adapter._twist_type = FakeTwist
    adapter.cmd_pub = publisher

    state = asyncio.run(adapter.estop(True))

    assert state.estop_active
    assert state.mode == RobotMode.ESTOP
    assert state.active_goal is None
    assert adapter._current_nav2_goal is None
    assert goal_handle.cancelled
    assert publisher.messages[-1].linear.x == 0.0
    assert publisher.messages[-1].angular.z == 0.0


def test_ros2_gazebo_skips_nav2_for_short_sensor_recovery_goal(
    monkeypatch,
):
    monkeypatch.setenv("JACKAL_NAV2_FALLBACK_TO_LOCAL_CONTROL", "1")
    monkeypatch.setenv("JACKAL_SENSOR_RECOVERY_MAX_LOCAL_CONTROL_M", "2.0")
    adapter = object.__new__(Ros2GazeboRobotAdapter)
    adapter._navigation_lock = asyncio.Lock()
    adapter.nav2_client = object()
    adapter._state = RobotState(robot_id="j100_kg", pose=Pose(x=0.0, y=0.0))
    calls: list[str] = []

    async def fake_nav2(pose: Pose, goal_id: str) -> bool:
        _ = (pose, goal_id)
        calls.append("nav2")
        return False

    async def fake_proportional(pose: Pose, goal_id: str) -> bool:
        _ = (pose, goal_id)
        calls.append("proportional")
        return True

    adapter._navigate_to_pose_nav2 = fake_nav2
    adapter._navigate_to_pose_proportional = fake_proportional

    result = asyncio.run(
        adapter.navigate_to_pose(
            Pose(x=1.2, y=0.0),
            "sensor_recovery_scan_viewpoint_00_attempt_1",
        )
    )

    assert result is True
    assert calls == ["proportional"]


def test_ros2_gazebo_does_not_use_local_control_for_map_frontier_nav2_failure(
    monkeypatch,
):
    monkeypatch.setenv("JACKAL_NAV2_FALLBACK_TO_LOCAL_CONTROL", "1")
    adapter = object.__new__(Ros2GazeboRobotAdapter)
    adapter._navigation_lock = asyncio.Lock()
    adapter.nav2_client = object()
    adapter._state = RobotState(robot_id="j100_kg", pose=Pose(x=0.0, y=0.0))
    calls: list[str] = []

    async def fake_nav2(pose: Pose, goal_id: str) -> bool:
        _ = (pose, goal_id)
        calls.append("nav2")
        return False

    async def fake_proportional(pose: Pose, goal_id: str) -> bool:
        _ = (pose, goal_id)
        calls.append("proportional")
        return True

    adapter._navigate_to_pose_nav2 = fake_nav2
    adapter._navigate_to_pose_proportional = fake_proportional

    result = asyncio.run(adapter.navigate_to_pose(Pose(x=1.2, y=0.0), "map_frontier_00_attempt_1"))

    assert result is False
    assert calls == ["nav2"]
