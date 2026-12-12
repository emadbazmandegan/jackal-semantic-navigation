from __future__ import annotations

import threading
import time

from jackal_kg_agent.external_models import _parse_json_object, _parse_scene_ir
from jackal_kg_agent.models import ObjectCandidate, Pose
from jackal_kg_agent.vlm_service import PersistentVLMService


class FakeGemmaVerifier:
    def __init__(
        self,
        *,
        model: str,
        hf_model_id=None,
        device=None,
        max_new_tokens=192,
        torch_dtype="auto",
        quantization=None,
    ) -> None:
        _ = (hf_model_id, device, max_new_tokens, torch_dtype)
        self.model_alias = model
        self.model_id = f"fake/{model}"
        self.quantization = quantization
        self.available = True
        self.loaded = False
        self.warmups = 0
        self.plans = 0

    def warmup(self, image_ref):
        _ = image_ref
        self.loaded = True
        self.warmups += 1
        return {"status": "ok", "frontier_id": "warmup_frontier"}

    def load(self):
        self.loaded = True

    def verify(self, query, candidate, image_crop_ref=None):
        _ = (query, image_crop_ref)
        candidate.verification = {
            "status": "verified",
            "vlm_answer": {"is_target": True, "confidence": 0.9, "reason": "fake"},
        }
        candidate.confidence = 0.9
        return candidate

    def plan_frontier(self, *, query, robot_pose, frontiers, image_ref):
        _ = (query, robot_pose, image_ref)
        self.loaded = True
        self.plans += 1
        return {
            "status": "ok",
            "frontier_id": frontiers[0]["frontier_id"],
            "confidence": 0.8,
            "reason": "fake plan",
        }

    def describe_scene(
        self,
        *,
        query,
        robot_pose,
        frontiers,
        image_ref,
        map_summary=None,
        point_cloud_summary=None,
    ):
        _ = (query, robot_pose, frontiers, image_ref, map_summary, point_cloud_summary)
        self.loaded = True
        return {
            "status": "ok",
            "confidence": 0.8,
            "scene_ir": {"place_type": "aisle", "summary": "fake scene"},
            "model": self.model_id,
        }


class SlowVerifyFakeGemmaVerifier(FakeGemmaVerifier):
    def verify(self, query, candidate, image_crop_ref=None):
        time.sleep(0.2)
        return super().verify(query, candidate, image_crop_ref)


def test_persistent_vlm_service_warms_multiple_models(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    service = PersistentVLMService(
        data_dir=tmp_path / "vlm",
        gemma_config={"max_new_tokens": 8},
        keep_warm_models=["gemma-4-E2B", "gemma-4-E4B"],
        default_model="gemma-4-E2B",
        planner_model="gemma-4-E2B",
        verifier_factory=FakeGemmaVerifier,
        preload=False,
    )

    status = service.start_warmup(block=True)

    assert status["mode"] == "persistent_gemma"
    assert status["models"]["gemma-4-E2B"]["loaded"]
    assert status["models"]["gemma-4-E4B"]["loaded"]
    assert status["models"]["gemma-4-E2B"]["state"] == "loaded"
    assert status["models"]["gemma-4-E4B"]["state"] == "loaded"
    assert status["hf_home"].endswith("hf")


def test_persistent_vlm_service_routes_planning_and_verification(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    monkeypatch.setenv("JACKAL_VLM_SCENE_PRIORITY", "0")
    service = PersistentVLMService(
        data_dir=tmp_path / "vlm",
        gemma_config={"max_new_tokens": 8},
        keep_warm_models=["gemma-4-E2B"],
        default_model="gemma-4-E2B",
        planner_model="gemma-4-E2B",
        verifier_factory=FakeGemmaVerifier,
        preload=False,
    )
    image_ref = service._warmup_image()

    plan = service.plan_frontier(
        query="red backpack",
        robot_pose=Pose(x=0.0, y=0.0),
        frontiers=[{"frontier_id": "frontier_1"}],
        image_ref=image_ref,
    )
    candidate = ObjectCandidate(label="backpack", category="backpack", confidence=0.5, model="test")
    verified = service.verify("red backpack", candidate, str(image_ref))
    scene = service.describe_scene(
        query="red backpack",
        robot_pose=Pose(x=0.0, y=0.0),
        frontiers=[{"frontier_id": "frontier_1"}],
        image_ref=image_ref,
        map_summary={"available": True},
        point_cloud_summary={"available": False},
    )

    assert plan["frontier_id"] == "frontier_1"
    assert scene["scene_ir"]["place_type"] == "aisle"
    assert verified.confirmed
    assert service.status()["models"]["gemma-4-E2B"]["last_call"] == "describe_scene"


def test_persistent_vlm_service_defers_planning_until_scene_ir(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    monkeypatch.setenv("JACKAL_VLM_SCENE_PRIORITY", "1")
    monkeypatch.setenv("JACKAL_VLM_REQUIRE_INITIAL_SCENE_IR", "1")
    monkeypatch.setenv("JACKAL_VLM_PLANNER_MIN_INTERVAL_S", "0")
    service = PersistentVLMService(
        data_dir=tmp_path / "vlm",
        gemma_config={"max_new_tokens": 8},
        keep_warm_models=["gemma-4-E2B"],
        default_model="gemma-4-E2B",
        planner_model="gemma-4-E2B",
        verifier_factory=FakeGemmaVerifier,
        preload=False,
    )
    image_ref = service._warmup_image()

    deferred = service.plan_frontier(
        query="red backpack",
        robot_pose=Pose(x=0.0, y=0.0),
        frontiers=[{"frontier_id": "frontier_1"}],
        image_ref=image_ref,
    )
    scene = service.describe_scene(
        query="red backpack",
        robot_pose=Pose(x=0.0, y=0.0),
        frontiers=[{"frontier_id": "frontier_1"}],
        image_ref=image_ref,
    )
    plan = service.plan_frontier(
        query="red backpack",
        robot_pose=Pose(x=0.0, y=0.0),
        frontiers=[{"frontier_id": "frontier_1"}],
        image_ref=image_ref,
    )

    assert deferred["status"] == "deferred"
    assert "Initial scene IR" in deferred["reason"]
    assert scene["status"] == "ok"
    assert plan["status"] == "ok"
    assert plan["frontier_id"] == "frontier_1"


def test_persistent_vlm_service_defers_scene_and_planning_for_pending_verification(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    monkeypatch.setenv("JACKAL_VLM_SCENE_PRIORITY", "0")
    monkeypatch.setenv("JACKAL_VLM_PLANNER_MIN_INTERVAL_S", "0")
    service = PersistentVLMService(
        data_dir=tmp_path / "vlm",
        gemma_config={"max_new_tokens": 8},
        keep_warm_models=["gemma-4-E2B"],
        default_model="gemma-4-E2B",
        planner_model="gemma-4-E2B",
        verifier_factory=SlowVerifyFakeGemmaVerifier,
        preload=False,
    )
    image_ref = service._warmup_image()
    candidate = ObjectCandidate(label="backpack", category="backpack", confidence=0.5, model="test")

    thread = threading.Thread(
        target=service.verify,
        args=("red backpack", candidate, str(image_ref)),
    )
    thread.start()
    deadline = time.monotonic() + 1.0
    while (
        time.monotonic() < deadline
        and not service.status()["scene_priority"]["verification_pending"]
    ):
        time.sleep(0.01)

    scene = service.describe_scene(
        query="red backpack",
        robot_pose=Pose(x=0.0, y=0.0),
        frontiers=[{"frontier_id": "frontier_1"}],
        image_ref=image_ref,
    )
    plan = service.plan_frontier(
        query="red backpack",
        robot_pose=Pose(x=0.0, y=0.0),
        frontiers=[{"frontier_id": "frontier_1"}],
        image_ref=image_ref,
    )
    thread.join(timeout=1.0)

    assert scene["status"] == "deferred"
    assert "verification is pending" in scene["scene_ir"]["summary"]
    assert plan["status"] == "deferred"
    assert "verification is pending" in plan["reason"]


def test_parse_json_object_recovers_truncated_gemma_verifier_answer():
    answer = _parse_json_object(
        '```json\n{"is_target": true, "confidence": 0.95, '
        '"object_label": "red backpack", "attributes": {"color": "red"}, '
        '"reason": "The image clearly shows a large,'
    )

    assert answer["is_target"] is True
    assert answer["confidence"] == 0.95
    assert answer["object_label"] == "red backpack"
    assert answer["attributes"] == {"color": "red"}


def test_parse_scene_ir_recovers_truncated_gemma_scene_answer():
    scene = _parse_scene_ir(
        '```json\n{\n  "place_type": "corridor",\n'
        '  "places": ["floor", "wall"],\n'
        '  "objects": ["chair"],\n'
        '  "landmarks": ["doorway"],\n'
        '  "hazards": ['
    )

    assert scene["place_type"] == "corridor"
    assert scene["places"] == ["floor", "wall"]
    assert scene["objects"] == ["chair"]
    assert scene["landmarks"] == ["doorway"]
    assert scene["confidence"] > 0
    assert "chair" in scene["summary"]
