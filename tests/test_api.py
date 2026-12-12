from fastapi.testclient import TestClient

from jackal_kg_agent.api import create_app
from jackal_kg_agent.gazebo import GazeboSimInspector


def test_api_health_and_demo():
    client = TestClient(create_app())

    root = client.get("/")
    assert root.status_code == 200
    assert "Jackal KG Agent" in root.text

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["ok"] is True

    perception_status = client.get("/perception/status")
    assert perception_status.status_code == 200
    assert perception_status.json()["mode"] == "simulation"

    audio_status = client.get("/audio/status")
    assert audio_status.status_code == 200
    assert audio_status.json()["asr"]["provider"] == "parakeet"

    demo = client.post("/demo/run_find_object")
    assert demo.status_code == 200
    body = demo.json()
    assert body["mission"]["result"] == "found"
    assert body["mission"]["found_object_id"] == "object_red_backpack_001"


def test_api_local_perception_status_reports_missing_models(monkeypatch):
    monkeypatch.setenv("JACKAL_PERCEPTION_MODE", "local")
    client = TestClient(create_app())

    status = client.get("/perception/status")

    assert status.status_code == 200
    assert status.json()["mode"] == "local_hybrid"
    assert "yolo" in status.json()


def test_api_persistent_vlm_status_can_be_enabled_without_preload(monkeypatch):
    monkeypatch.setenv("JACKAL_PERCEPTION_MODE", "local")
    monkeypatch.setenv("JACKAL_VLM_PERSISTENT", "1")
    monkeypatch.setenv("JACKAL_VLM_PRELOAD", "0")
    monkeypatch.setenv("JACKAL_VLM_KEEP_WARM_MODELS", "gemma-4-E2B,gemma-4-E4B")
    monkeypatch.setenv("HF_HOME", "/tmp/jackal-test-hf")
    client = TestClient(create_app())

    status = client.get("/vlm/status")

    assert status.status_code == 200
    body = status.json()
    assert body["enabled"] is True
    assert body["mode"] == "persistent_gemma"
    assert body["keep_warm_models"] == ["gemma-4-E2B", "gemma-4-E4B"]


def test_api_semantic_map_endpoints_available():
    client = TestClient(create_app())

    status = client.get("/semantic-map/status")
    snapshot = client.get("/semantic-map")

    assert status.status_code == 200
    assert status.json()["enabled"] is False
    assert snapshot.status_code == 200
    assert "observations" in snapshot.json()


def test_api_scenario_reset_uses_cross_aisle_rule(monkeypatch):
    monkeypatch.setattr(GazeboSimInspector, "status", lambda self: {"available": False})
    client = TestClient(create_app())

    response = client.post("/sim/scenario/reset?target_text=stop%20sign&seed=1")

    assert response.status_code == 200
    body = response.json()
    assert body["robot_spawn"]["aisle_id"] != body["target_aisle_id"]
    assert body["constraints"]["actual_robot_target_distance_m"] >= 6.0
    assert body["constraints"]["robot_start_count"] == 3
    assert body["constraints"]["object_count"] == 10
    assert body["constraints"]["truth_used_by_robot"] is False
    assert body["navigation_reset"]["enabled"] is False
