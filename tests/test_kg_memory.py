from jackal_kg_agent.kg_memory import InMemoryKnowledgeGraph
from jackal_kg_agent.models import Frontier, ObjectCandidate, ObjectObservationEvent, Pose
from jackal_kg_agent.time_utils import utc_now


def test_kg_ingests_object_observation_and_answers_last_seen():
    kg = InMemoryKnowledgeGraph()
    event = ObjectObservationEvent(
        timestamp=utc_now(),
        mission_id="mission_1",
        robot_id="jackal_01",
        place_id="lab_room",
        viewpoint_id="vp_1",
        sensor_id="camera_0",
        robot_pose_map=Pose(x=1, y=2),
        object={
            "object_id": "object_red_backpack_001",
            "label": "red backpack",
            "category": "backpack",
            "confidence": 0.91,
            "pose_map": {"x": 3.4, "y": 5.2, "z": 0.4},
            "pose_quality": "depth_projected",
            "attributes": {"color": "red"},
        },
        evidence={
            "candidate_id": "cand_001",
            "detector": "hybrid",
            "image_ref": "/tmp/crop.jpg",
            "vlm_reason": "match",
        },
    )

    kg.ingest_object_observation(event)

    results = kg.last_seen("red backpack")
    assert len(results) == 1
    assert results[0]["id"] == "object_red_backpack_001"
    assert any(edge["type"] == "LAST_SEEN_AT" for edge in kg.edges)


def test_kg_records_candidate_and_verification():
    kg = InMemoryKnowledgeGraph()
    candidate = ObjectCandidate(
        candidate_id="cand_1",
        label="backpack",
        category="backpack",
        confidence=0.74,
        model="yolo:test",
    )

    kg.record_candidate(
        mission_id="mission_1",
        target_text="red backpack",
        candidate=candidate,
        place_id="lab_room",
    )
    candidate.verification = {"status": "rejected", "vlm_answer": {"reason": "wrong color"}}
    kg.record_candidate_verification(mission_id="mission_1", candidate=candidate)

    assert kg.nodes["cand_1"]["verification_status"] == "rejected"
    assert any(edge["type"] == "REJECTED_CANDIDATE" for edge in kg.edges)


def test_kg_records_frontier_decisions_and_semantic_observations():
    kg = InMemoryKnowledgeGraph()
    frontier = Frontier(
        id="frontier_1",
        pose_map=Pose(x=1.0, y=2.0),
        information_gain=1.2,
        path_cost=3.4,
        safety_risk=0.2,
        semantic_novelty=0.5,
        kg_relevance=0.6,
        place_id="aisle_1",
    )

    kg.record_frontier_decision(
        mission_id="mission_1",
        frontier=frontier,
        action="selected",
        target_text="red backpack",
        robot_pose=Pose(x=0.0, y=0.0),
        reason="semantic aisle candidate",
    )
    kg.record_semantic_observation(
        mission_id="mission_1",
        viewpoint_id="vp_1",
        robot_pose=Pose(x=0.0, y=0.0),
        labels={
            "places": ["aisle"],
            "objects": ["box"],
            "landmarks": ["door"],
            "hazards": ["clutter"],
        },
        source="test_vlm",
        confidence=0.7,
    )

    assert kg.nodes["frontier_1"]["path_cost"] == 3.4
    assert any(edge["type"] == "SELECTED_FRONTIER" for edge in kg.edges)
    assert any("SemanticObservation" in node.get("labels", []) for node in kg.nodes.values())
    assert any(edge["type"] == "MENTIONS_LANDMARK" for edge in kg.edges)
