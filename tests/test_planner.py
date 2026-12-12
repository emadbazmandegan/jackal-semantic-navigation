from jackal_kg_agent.kg_memory import InMemoryKnowledgeGraph
from jackal_kg_agent.models import Frontier, FrontierStatus, Pose
from jackal_kg_agent.planner import ExplorationWeights, FrontierPlanner, load_object_priors


def test_frontier_planner_prefers_high_information_gain_and_target_prior():
    kg = InMemoryKnowledgeGraph()
    planner = FrontierPlanner(kg)
    low = Frontier(
        id="frontier_low", pose_map=Pose(x=0.5, y=0.0), information_gain=0.2, place_id="hallway"
    )
    lab = Frontier(
        id="frontier_lab", pose_map=Pose(x=2.0, y=0.0), information_gain=2.0, place_id="lab_room"
    )

    selected = planner.choose_frontier(
        mission_id="mission_1",
        target_text="red backpack",
        robot_pose=Pose(x=0.0, y=0.0),
        frontiers=[low, lab],
    )

    assert selected is not None
    assert selected.id == "frontier_lab"
    assert "information_gain" in selected.score_breakdown
    assert selected.score_breakdown["target_prior"] > 0
    assert any(edge["type"] == "CONSIDERED_FRONTIER" for edge in kg.edges)
    assert any(edge["type"] == "SELECTED_FRONTIER" for edge in kg.edges)


def test_frontier_planner_scores_semantic_kg_and_safety_terms():
    kg = InMemoryKnowledgeGraph()
    planner = FrontierPlanner(kg)
    risky = Frontier(
        id="frontier_risky",
        pose_map=Pose(x=1.0, y=0.0),
        information_gain=1.0,
        path_cost=1.0,
        safety_risk=0.9,
        place_id="plain_hallway",
    )
    semantic = Frontier(
        id="frontier_semantic",
        pose_map=Pose(x=2.0, y=0.0),
        information_gain=1.0,
        path_cost=2.0,
        semantic_novelty=0.8,
        kg_relevance=0.9,
        place_id="lab_room",
    )

    selected = planner.choose_frontier(
        mission_id="mission_1",
        target_text="red backpack",
        robot_pose=Pose(x=0.0, y=0.0),
        frontiers=[risky, semantic],
    )

    assert selected is not None
    assert selected.id == "frontier_semantic"
    assert "semantic_novelty" in selected.score_breakdown
    assert "kg_relevance" in selected.score_breakdown
    assert "target_prior" in selected.score_breakdown
    assert selected.decision_reason


def test_target_prior_and_kg_relevance_are_distinct_score_terms():
    kg = InMemoryKnowledgeGraph()
    planner = FrontierPlanner(
        kg,
        weights=ExplorationWeights(
            information_gain_weight=0.0,
            target_prior_weight=1.0,
            kg_relevance_weight=1.0,
            viewpoint_quality_weight=0.0,
            travel_cost_weight=0.0,
            revisit_penalty_weight=0.0,
            risk_weight=0.0,
            semantic_novelty_weight=0.0,
        ),
    )
    prior_only = Frontier(
        id="prior_only",
        pose_map=Pose(x=1.0, y=0.0),
        information_gain=0.0,
        place_id="lab_room",
    )
    kg_only = Frontier(
        id="kg_only",
        pose_map=Pose(x=2.0, y=0.0),
        information_gain=0.0,
        kg_relevance=0.8,
        place_id="storage",
    )

    prior_score = planner.score_frontier(
        "mission_1", "red backpack", Pose(x=0.0, y=0.0), prior_only
    )
    kg_score = planner.score_frontier("mission_1", "red backpack", Pose(x=0.0, y=0.0), kg_only)

    assert prior_only.target_prior == 1.0
    assert prior_only.kg_relevance == 0.0
    assert prior_only.score_breakdown["target_prior"] == 1.0
    assert prior_only.score_breakdown["kg_relevance"] == 0.0
    assert prior_score == 1.0
    assert kg_only.target_prior == 0.0
    assert kg_only.kg_relevance == 0.8
    assert kg_only.score_breakdown["target_prior"] == 0.0
    assert kg_only.score_breakdown["kg_relevance"] == 0.8
    assert kg_score == 0.8


def test_topological_coverage_prefers_unsearched_sweep_region():
    kg = InMemoryKnowledgeGraph()
    planner = FrontierPlanner(
        kg,
        weights=ExplorationWeights(
            information_gain_weight=0.0,
            target_prior_weight=0.0,
            kg_relevance_weight=0.0,
            topology_novelty_weight=2.0,
            coverage_sweep_weight=3.0,
            viewpoint_quality_weight=0.0,
            travel_cost_weight=0.0,
            revisit_penalty_weight=1.0,
            risk_weight=0.0,
            semantic_novelty_weight=0.0,
        ),
    )
    searched = Frontier(
        id="map_file_search_waypoint_0001_0001",
        pose_map=Pose(x=0.0, y=0.0),
        information_gain=0.0,
        place_id="map_file_search_waypoint_0001_0001",
        status=FrontierStatus.VISITED,
        metadata={
            "coverage_region": "map:r0_0",
            "coverage_region_xy": [0, 0],
            "coverage_sweep_priority": 0.2,
        },
    )
    kg.upsert_frontier(searched)
    kg.mark_place_searched("mission_1", searched.place_id)
    repeated = Frontier(
        id="map_file_search_waypoint_0002_0001",
        pose_map=Pose(x=1.0, y=0.0),
        information_gain=0.0,
        place_id="map_file_search_waypoint_0002_0001",
        metadata={
            "coverage_region": "map:r0_0",
            "coverage_region_xy": [0, 0],
            "coverage_sweep_priority": 1.0,
        },
    )
    adjacent = Frontier(
        id="map_file_search_waypoint_0003_0001",
        pose_map=Pose(x=2.0, y=0.0),
        information_gain=0.0,
        place_id="map_file_search_waypoint_0003_0001",
        metadata={
            "coverage_region": "map:r1_0",
            "coverage_region_xy": [1, 0],
            "coverage_sweep_priority": 0.6,
        },
    )

    selected = planner.choose_frontier(
        mission_id="mission_1",
        target_text="red backpack",
        robot_pose=Pose(x=0.0, y=0.0),
        frontiers=[repeated, adjacent],
    )

    assert selected is not None
    assert selected.id == adjacent.id
    assert selected.score_breakdown["topology_novelty"] > 0
    assert selected.score_breakdown["coverage_sweep"] > 0


def test_load_object_priors_from_yaml(tmp_path):
    path = tmp_path / "object_priors.yaml"
    path.write_text(
        "object_priors:\n  helmet:\n    likely_places: [workshop]\n",
        encoding="utf-8",
    )

    priors = load_object_priors(path)

    assert priors["helmet"] == ["workshop"]
