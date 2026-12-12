from __future__ import annotations

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1] / "experiments" / "object_find"))

from validate_reports import assess_run  # noqa: E402


def test_validate_reports_warns_when_frontier_evidence_is_missing():
    assessment = assess_run(
        {
            "task_id": "cross_aisle",
            "stack_id": "hybrid_gemma_e2b_kg",
            "runtime_profile": "gazebo",
            "repeat_index": 0,
            "expected_result": "found",
            "result": "timeout",
            "success": False,
            "false_negative": True,
            "frontiers_considered": 1,
            "frontier_candidate_count_total": 0,
            "selected_frontier_metrics": {"mean_path_cost": None},
            "frontier_evidence": {
                "selected_count": 1,
                "path_cost_source_counts": {},
            },
            "environment": {"JACKAL_USE_NAV2": "1"},
            "kg": {"mission_count": 1, "edge_type_counts": {}},
            "perception_status": {},
            "perception_artifacts": {},
        }
    )

    assert "positive_task_not_found" in assessment["issues"]
    assert "no_logged_frontier_candidates" in assessment["warnings"]
    assert "selected_frontier_missing_path_cost" in assessment["warnings"]
    assert "no_kg_frontier_decision_edges" in assessment["warnings"]
    assert "no_nav2_path_cost_evidence" in assessment["warnings"]


def test_validate_reports_accepts_frontier_and_kg_evidence():
    assessment = assess_run(
        {
            "task_id": "cross_aisle",
            "stack_id": "hybrid_gemma_e2b_kg",
            "runtime_profile": "gazebo",
            "repeat_index": 0,
            "expected_result": "not_found",
            "result": "not_found",
            "success": True,
            "frontiers_considered": 2,
            "frontier_candidate_count_total": 8,
            "selected_frontier_metrics": {"mean_path_cost": 2.1},
            "frontier_evidence": {
                "selected_count": 2,
                "path_cost_source_counts": {"nav2_compute_path_to_pose": 4},
            },
            "environment": {"JACKAL_USE_NAV2": "1"},
            "kg": {
                "mission_count": 1,
                "edge_type_counts": {
                    "CONSIDERED_FRONTIER": 8,
                    "SELECTED_FRONTIER": 2,
                },
            },
            "perception_status": {},
            "perception_artifacts": {},
        }
    )

    assert "negative_control" in assessment["valid_for"]
    assert "no_nav2_path_cost_evidence" not in assessment["warnings"]
    assert "no_kg_frontier_decision_edges" not in assessment["warnings"]


def test_validate_reports_warns_when_slam_stack_lacks_geometry_frontiers():
    assessment = assess_run(
        {
            "task_id": "negative",
            "stack_id": "yolo_gemma_e2b_kg_slam",
            "runtime_profile": "gazebo",
            "repeat_index": 0,
            "expected_result": "not_found",
            "result": "not_found",
            "success": True,
            "frontiers_considered": 1,
            "frontier_candidate_count_total": 2,
            "selected_frontier_metrics": {"mean_path_cost": 2.1},
            "frontier_evidence": {
                "selected_count": 1,
                "candidate_type_counts": {"lidar_viewpoint": 2},
                "path_cost_source_counts": {"nav2_compute_path_to_pose": 2},
            },
            "environment": {
                "JACKAL_USE_NAV2": "1",
                "JACKAL_MAP_SOURCE": "slam_toolbox",
                "JACKAL_REQUIRE_GEOMETRIC_FRONTIER_EVIDENCE": "1",
            },
            "kg": {
                "mission_count": 1,
                "edge_type_counts": {"CONSIDERED_FRONTIER": 2, "SELECTED_FRONTIER": 1},
            },
            "perception_status": {},
            "perception_artifacts": {"frame_count": 1, "crop_count": 0},
        }
    )

    assert "no_live_geometry_frontier_evidence" in assessment["warnings"]
    assert assessment["trust_level"] == "warning"


def test_validate_reports_accepts_slam_geometry_frontiers():
    assessment = assess_run(
        {
            "task_id": "negative",
            "stack_id": "frontier_slam",
            "runtime_profile": "gazebo",
            "repeat_index": 0,
            "expected_result": "not_found",
            "result": "not_found",
            "success": True,
            "frontiers_considered": 1,
            "frontier_candidate_count_total": 2,
            "selected_frontier_metrics": {"mean_path_cost": 2.1},
            "frontier_evidence": {
                "selected_count": 1,
                "candidate_type_counts": {"occupancy_grid_frontier": 2},
                "path_cost_source_counts": {"nav2_compute_path_to_pose": 2},
            },
            "environment": {
                "JACKAL_USE_NAV2": "1",
                "JACKAL_MAP_SOURCE": "slam_toolbox",
            },
            "kg": {
                "mission_count": 1,
                "edge_type_counts": {"CONSIDERED_FRONTIER": 2, "SELECTED_FRONTIER": 1},
            },
            "perception_status": {},
            "perception_artifacts": {},
        }
    )

    assert "no_live_geometry_frontier_evidence" not in assessment["warnings"]
    assert "planner_negative_baseline" not in assessment["valid_for"]


def test_validate_reports_rejects_scenario_truth_frontier_leakage():
    assessment = assess_run(
        {
            "task_id": "cross_aisle",
            "stack_id": "hybrid_gemma_e2b_kg",
            "runtime_profile": "gazebo",
            "repeat_index": 0,
            "expected_result": "not_found",
            "result": "not_found",
            "success": True,
            "frontiers_considered": 1,
            "frontier_candidate_count_total": 1,
            "frontier_evidence": {
                "path_cost_source_counts": {"nav2_compute_path_to_pose": 1},
            },
            "environment": {
                "JACKAL_USE_NAV2": "1",
                "JACKAL_ALLOW_SCENARIO_TRUTH_FRONTIERS": "1",
            },
            "kg": {
                "mission_count": 1,
                "edge_type_counts": {"CONSIDERED_FRONTIER": 1},
            },
            "perception_status": {},
            "perception_artifacts": {},
        }
    )

    assert "scenario_truth_frontiers_enabled" in assessment["issues"]
    assert assessment["trust_level"] == "invalid"


def test_validate_reports_warns_when_vlm_planner_times_out():
    assessment = assess_run(
        {
            "task_id": "negative",
            "stack_id": "yolo_gemma_e2b_kg",
            "runtime_profile": "gazebo",
            "repeat_index": 0,
            "expected_result": "not_found",
            "result": "not_found",
            "success": True,
            "frontiers_considered": 1,
            "frontier_candidate_count_total": 1,
            "frontier_evidence": {
                "path_cost_source_counts": {"nav2_compute_path_to_pose": 1},
            },
            "event_counts": {"vlm_planner_advice": 1},
            "vlm_planner_events": 1,
            "vlm_planner_status_counts": {"timeout": 1},
            "environment": {
                "JACKAL_USE_NAV2": "1",
                "JACKAL_ALLOW_SCENARIO_TRUTH_FRONTIERS": "0",
            },
            "perception_status": {"vlm_planning": {"enabled": True}},
            "kg": {
                "mission_count": 1,
                "edge_type_counts": {"CONSIDERED_FRONTIER": 1},
            },
            "perception_artifacts": {},
        }
    )

    assert "vlm_planner_all_timeout" in assessment["warnings"]
    assert assessment["trust_level"] == "warning"
    assert "model_comparison_candidate" not in assessment["valid_for"]


def test_validate_reports_warns_when_vlm_planner_errors():
    assessment = assess_run(
        {
            "task_id": "negative",
            "stack_id": "yolo_gemma_e2b_kg",
            "runtime_profile": "gazebo",
            "repeat_index": 0,
            "expected_result": "not_found",
            "result": "not_found",
            "success": True,
            "frontiers_considered": 1,
            "frontier_candidate_count_total": 1,
            "frontier_evidence": {
                "path_cost_source_counts": {"nav2_compute_path_to_pose": 1},
            },
            "event_counts": {"vlm_planner_advice": 1},
            "vlm_planner_events": 1,
            "vlm_planner_status_counts": {"error": 1},
            "environment": {
                "JACKAL_USE_NAV2": "1",
                "JACKAL_ALLOW_SCENARIO_TRUTH_FRONTIERS": "0",
            },
            "perception_status": {"vlm_planning": {"enabled": True}},
            "kg": {
                "mission_count": 1,
                "edge_type_counts": {"CONSIDERED_FRONTIER": 1},
            },
            "perception_artifacts": {},
        }
    )

    assert "vlm_planner_all_failed" in assessment["warnings"]
    assert assessment["trust_level"] == "warning"
    assert "model_comparison_candidate" not in assessment["valid_for"]


def test_validate_reports_warns_when_enabled_vlm_planner_has_no_events():
    assessment = assess_run(
        {
            "task_id": "negative",
            "stack_id": "yolo_gemma_e2b_kg",
            "runtime_profile": "gazebo",
            "repeat_index": 0,
            "expected_result": "not_found",
            "result": "not_found",
            "success": True,
            "frontiers_considered": 0,
            "frontier_candidate_count_total": 0,
            "event_counts": {},
            "environment": {"JACKAL_ALLOW_SCENARIO_TRUTH_FRONTIERS": "0"},
            "perception_status": {"vlm_planning": {"enabled": True}},
            "kg": {"mission_count": 1, "edge_type_counts": {}},
            "perception_artifacts": {},
        }
    )

    assert "vlm_planning_enabled_without_advice_events" in assessment["warnings"]
    assert "model_comparison_candidate" not in assessment["valid_for"]


def test_validate_reports_tracks_semantic_map_evidence():
    assessment = assess_run(
        {
            "task_id": "semantic_map",
            "stack_id": "hybrid_gemma_e2b_kg",
            "runtime_profile": "gazebo",
            "repeat_index": 0,
            "expected_result": "not_found",
            "result": "not_found",
            "success": True,
            "frontiers_considered": 1,
            "frontier_candidate_count_total": 1,
            "frontier_evidence": {
                "path_cost_source_counts": {"nav2_compute_path_to_pose": 1},
            },
            "semantic_map_events": 2,
            "semantic_scene_ir_events": 1,
            "semantic_map_status_counts": {"running": 1, "ok": 1},
            "environment": {
                "JACKAL_USE_NAV2": "1",
                "JACKAL_ALLOW_SCENARIO_TRUTH_FRONTIERS": "0",
            },
            "perception_status": {"semantic_map": {"enabled": True}},
            "kg": {
                "mission_count": 1,
                "edge_type_counts": {"CONSIDERED_FRONTIER": 1},
            },
            "perception_artifacts": {},
        }
    )

    assert "semantic_map_evidence" in assessment["valid_for"]
    assert "semantic_map_no_successful_scene_ir" not in assessment["warnings"]


def test_validate_reports_warns_when_semantic_map_never_succeeds():
    assessment = assess_run(
        {
            "task_id": "semantic_map",
            "stack_id": "hybrid_gemma_e2b_kg",
            "runtime_profile": "gazebo",
            "repeat_index": 0,
            "expected_result": "not_found",
            "result": "not_found",
            "success": True,
            "frontiers_considered": 1,
            "frontier_candidate_count_total": 1,
            "frontier_evidence": {
                "path_cost_source_counts": {"nav2_compute_path_to_pose": 1},
            },
            "semantic_map_events": 1,
            "semantic_scene_ir_events": 0,
            "semantic_map_status_counts": {"skipped": 1},
            "environment": {
                "JACKAL_USE_NAV2": "1",
                "JACKAL_ALLOW_SCENARIO_TRUTH_FRONTIERS": "0",
            },
            "perception_status": {"semantic_map": {"enabled": True}},
            "kg": {
                "mission_count": 1,
                "edge_type_counts": {"CONSIDERED_FRONTIER": 1},
            },
            "perception_artifacts": {},
        }
    )

    assert "semantic_map_no_successful_scene_ir" in assessment["warnings"]
    assert "semantic_map_evidence" not in assessment["valid_for"]


def test_validate_reports_does_not_treat_oracle_as_model_comparison():
    assessment = assess_run(
        {
            "task_id": "smoke",
            "stack_id": "simulation_oracle",
            "runtime_profile": "simulation",
            "repeat_index": 0,
            "expected_result": "found",
            "result": "found",
            "success": True,
            "candidate_count_total": 1,
            "kg": {"mission_count": 1, "edge_type_counts": {}},
            "perception_status": {},
            "perception_artifacts": {"frame_count": 0, "crop_count": 0},
        }
    )

    assert "model_comparison_candidate" not in assessment["valid_for"]
