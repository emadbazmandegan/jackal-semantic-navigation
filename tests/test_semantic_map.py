from __future__ import annotations

import asyncio
import time
from pathlib import Path

from jackal_kg_agent.audio import PiperTTSService
from jackal_kg_agent.events import EventBus
from jackal_kg_agent.kg_memory import InMemoryKnowledgeGraph
from jackal_kg_agent.mission_manager import MissionManager, MissionRuntime
from jackal_kg_agent.models import Frontier, Pose, RobotState
from jackal_kg_agent.perception import LocalHybridPerceptionEngine
from jackal_kg_agent.planner import FrontierPlanner
from jackal_kg_agent.semantic_map import SemanticMapService


class SemanticRobot:
    def __init__(self) -> None:
        self._pose = Pose(x=1.0, y=2.0, yaw=0.25)

    def state(self) -> RobotState:
        return RobotState(robot_id="semantic_test_robot", pose=self._pose)

    def frontiers(self) -> list[Frontier]:
        return [
            Frontier(
                id="frontier_doorway",
                pose_map=Pose(x=2.0, y=2.0),
                information_gain=4.0,
                path_cost=1.0,
                safety_risk=0.1,
            )
        ]

    async def estimate_frontier_costs(self, frontiers: list[Frontier]) -> list[Frontier]:
        return frontiers

    def latest_occupancy_grid(self):
        return {
            "frame_id": "map",
            "resolution": 0.05,
            "width": 2,
            "height": 2,
            "data": [0, 0, 100, -1],
        }

    def latest_point_cloud(self):
        return {
            "frame_id": "map",
            "source_topic": "/rtabmap/cloud_map",
            "point_count": 1200,
            "sampled_count": 800,
            "points": [],
        }


class SemanticPerception:
    def describe_scene(self, *, query, robot_pose, frontiers, map_summary, point_cloud_summary):
        _ = (query, robot_pose, frontiers, map_summary, point_cloud_summary)
        return {
            "status": "ok",
            "confidence": 0.82,
            "model": "fake_scene_vlm",
            "image_ref": "/tmp/frame.jpg",
            "latency_ms": 12.0,
            "scene_ir": {
                "place_type": "aisle",
                "places": ["warehouse aisle"],
                "objects": ["shelf"],
                "landmarks": ["doorway"],
                "hazards": [],
                "openings": ["open aisle"],
                "spatial_relations": ["shelf near doorway"],
                "target_relevance": 0.4,
                "confidence": 0.82,
                "summary": "Warehouse aisle with shelves and a doorway.",
            },
        }


class RecordingSemanticMap:
    enabled = True

    def __init__(self) -> None:
        self.calls = []

    async def run_once(self, **kwargs):
        self.calls.append(kwargs)
        return {"status": "ok", "scene_ir": {"summary": kwargs["reason"]}}


class ColdVerifier:
    loaded = False
    model_id = "cold-gemma"
    available = True
    quantization = None

    def describe_scene(self, **kwargs):  # pragma: no cover - should not be called
        raise AssertionError(f"Cold verifier should not be called: {kwargs}")


def test_semantic_map_service_records_scene_ir_in_kg():
    kg = InMemoryKnowledgeGraph()
    event_bus = EventBus()
    service = SemanticMapService(
        kg=kg,
        robot=SemanticRobot(),
        perception=SemanticPerception(),
        event_bus=event_bus,
        enabled=True,
    )

    result = asyncio.run(service.run_once(force=True, target_text="red backpack"))
    snapshot = service.snapshot()

    assert result["status"] == "ok"
    assert snapshot["observations"]
    observation = snapshot["observations"][0]
    assert "SemanticObservation" in observation["labels"]
    assert observation["scene_ir"]["summary"] == "Warehouse aisle with shelves and a doorway."
    assert observation["pose_map"]["x"] == 1.0
    assert observation["map_summary"]["source"] == "slam_occupancy_grid"
    assert "frontier_doorway" in result["frontier_ids"]
    assert any("ObjectCandidate" in node["labels"] for node in snapshot["nodes"])
    assert any("SpatialRelation" in node["labels"] for node in snapshot["nodes"])
    scene_debug = [
        event
        for event in event_bus.history
        if event.get("type") == "vlm_debug" and event.get("operation") == "scene_ir"
    ]
    assert [event["status"] for event in scene_debug] == ["running", "ok"]
    assert (
        scene_debug[-1]["output"]["scene_ir"]["summary"]
        == "Warehouse aisle with shelves and a doorway."
    )


def test_semantic_map_observations_can_influence_kg_relevance():
    kg = InMemoryKnowledgeGraph()
    kg.record_semantic_observation(
        mission_id="mission_semantic",
        viewpoint_id="vp_shelf",
        robot_pose=Pose(x=4.0, y=0.0),
        labels={
            "places": ["warehouse aisle"],
            "spatial_relations": ["red backpack near shelf"],
        },
        source="test_scene_ir",
        confidence=0.9,
    )
    planner = FrontierPlanner(kg)
    near = Frontier(id="near", pose_map=Pose(x=4.5, y=0.0), information_gain=1.0)
    far = Frontier(id="far", pose_map=Pose(x=20.0, y=0.0), information_gain=1.0)

    near_score = planner.score_frontier(
        "mission_semantic", "red backpack", Pose(x=0.0, y=0.0), near
    )
    far_score = planner.score_frontier("mission_semantic", "red backpack", Pose(x=0.0, y=0.0), far)

    assert near.kg_relevance > far.kg_relevance
    assert near_score > far_score


def test_mission_manager_can_trigger_mission_keyframe_semantic_sample(monkeypatch, tmp_path):
    monkeypatch.setenv("JACKAL_SEMANTIC_MAP_MISSION_TRIGGERED_ASYNC", "0")
    kg = InMemoryKnowledgeGraph()
    semantic_map = RecordingSemanticMap()
    event_bus = EventBus()
    runtime = MissionRuntime(
        kg=kg,
        robot=SemanticRobot(),
        planner=FrontierPlanner(kg),
        perception=SemanticPerception(),
        tts=PiperTTSService(Path(tmp_path) / "tts"),
        event_bus=event_bus,
        semantic_map=semantic_map,
    )
    manager = MissionManager(runtime)

    asyncio.run(
        manager._trigger_semantic_map_sample(
            "mission_scene",
            "red backpack",
            reason="frontier_post_scan:frontier_doorway",
            force=True,
        )
    )

    assert semantic_map.calls == [
        {
            "reason": "frontier_post_scan:frontier_doorway",
            "mission_id": "mission_scene",
            "target_text": "red backpack",
            "force": True,
        }
    ]
    assert any(event.get("type") == "semantic_map_trigger_result" for event in event_bus.history)


def test_scene_ir_skips_cold_vlm_by_default(tmp_path):
    engine = LocalHybridPerceptionEngine(
        data_dir=Path(tmp_path),
        config={
            "engines": {
                "yolo": {"enabled": False},
                "siglip": {"enabled": False},
                "clip": {"enabled": False},
                "gemma4": {"enabled": True},
            }
        },
        frame_provider=lambda: b"not-needed",
        verifier=ColdVerifier(),
    )

    result = engine.describe_scene(
        query="red backpack",
        robot_pose=Pose(x=0.0, y=0.0),
        frontiers=[],
    )

    assert result["status"] == "skipped"
    assert "persistent VLM is warm" in result["reason"]


def test_semantic_map_should_sample_on_viewpoint_rotation():
    robot = SemanticRobot()
    service = SemanticMapService(
        kg=InMemoryKnowledgeGraph(),
        robot=robot,
        perception=SemanticPerception(),
        event_bus=EventBus(),
        enabled=True,
        interval_s=999.0,
        min_distance_m=10.0,
        min_yaw_delta_rad=0.5,
    )
    service._last_update_monotonic = time.monotonic()
    service._last_pose = Pose(x=1.0, y=2.0, yaw=0.0)
    robot._pose = Pose(x=1.0, y=2.0, yaw=0.7)

    assert service._should_sample()
