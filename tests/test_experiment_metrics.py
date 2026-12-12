from __future__ import annotations

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1] / "experiments" / "object_find"))

from metrics import render_markdown_report, summarize_mission, summarize_runs  # noqa: E402


def test_summarize_mission_computes_robot_path_distance():
    mission = {
        "id": "mission_1",
        "target_text": "red backpack",
        "result": "found",
        "found_object_id": "object_red_backpack_001",
        "started_at": "2026-05-13T00:00:00Z",
        "ended_at": "2026-05-13T00:00:03Z",
    }
    events = [
        {"type": "robot_state", "pose": {"x": 0.0, "y": 0.0}},
        {"type": "robot_state", "pose": {"x": 3.0, "y": 4.0}},
        {"type": "active_scan", "duration_s": 1.25},
    ]

    summary = summarize_mission(
        mission,
        events,
        task={"id": "task_1", "expected_object_id": "object_red_backpack_001"},
        stack={"id": "stack_1"},
    )

    assert summary["duration_s"] == 3.0
    assert summary["distance_traveled_m"] == 5.0
    assert summary["active_scan_time_s"] == 1.25
    assert summary["success"] is True


def test_summarize_mission_ignores_pre_mission_reset_pose_jumps():
    mission = {
        "id": "mission_1",
        "target_text": "red backpack",
        "result": "found",
        "found_object_id": "object_red_backpack_001",
        "started_at": "2026-05-13T00:00:00Z",
        "ended_at": "2026-05-13T00:00:03Z",
    }
    events = [
        {"type": "robot_state", "pose": {"x": -25.0, "y": 64.0}},
        {"type": "robot_state", "pose": {"x": 2.5, "y": 1.2}},
        {"type": "mission_state", "mission_id": "mission_1", "state": "MISSION_ACCEPTED"},
        {"type": "robot_state", "pose": {"x": 2.5, "y": 1.2}},
        {"type": "robot_state", "pose": {"x": -0.5, "y": 5.2}},
    ]

    summary = summarize_mission(
        mission,
        events,
        task={"id": "task_1", "expected_object_id": "object_red_backpack_001"},
        stack={"id": "stack_1"},
    )

    assert summary["distance_traveled_m"] == 5.0


def test_summarize_mission_counts_frontier_selection_once_per_scan_cycle():
    mission = {
        "id": "mission_1",
        "target_text": "red backpack",
        "result": "not_found",
        "started_at": "2026-05-13T00:00:00Z",
        "ended_at": "2026-05-13T00:00:03Z",
    }
    events = [
        {
            "type": "planner_decision",
            "action": "navigate_to_frontier",
            "frontier_id": "frontier_a",
            "path_cost": 2.5,
            "safety_risk": 0.1,
            "semantic_novelty": 0.4,
            "kg_relevance": 0.7,
            "score_breakdown": {"information_gain": 1.0},
        },
        {"type": "frontier_candidates", "count": 4},
        {
            "type": "frontier_candidates",
            "count": 2,
            "frontiers": [
                {
                    "frontier_type": "occupancy_grid_frontier",
                    "nav2_reachable": True,
                    "metadata": {"path_cost_source": "nav2_compute_path_to_pose"},
                },
                {
                    "frontier_type": "coverage_waypoint",
                    "nav2_reachable": False,
                    "metadata": {"path_cost_source": "euclidean_or_unavailable"},
                },
            ],
        },
        {
            "type": "planner_decision",
            "action": "scan_near_frontier",
            "frontier_id": "frontier_a",
        },
        {
            "type": "planner_decision",
            "action": "navigation_attempt_timeout",
            "frontier_id": "frontier_a",
        },
        {
            "type": "planner_decision",
            "action": "navigate_to_frontier_recovery",
            "frontier_id": "frontier_a",
        },
        {
            "type": "planner_decision",
            "action": "reject_frontier_nav2_unreachable",
            "frontier_id": "frontier_b",
        },
        {
            "type": "kg_update",
            "nodes": [{"id": "obs_1", "labels": ["Observation", "SemanticObservation"]}],
            "edges": [],
        },
        {
            "type": "semantic_map_update",
            "status": "ok",
            "latency_ms": 123.4,
            "scene_ir": {"summary": "Aisle with shelves."},
        },
        {
            "type": "semantic_map_trigger_result",
            "result": {"status": "ok"},
        },
        {
            "type": "vlm_planner_advice",
            "advice": {"status": "timeout", "reason": "Gemma planner exceeded 2.0s."},
        },
        {
            "type": "candidate_detections",
            "frontier_id": "frontier_a",
            "count": 0,
            "candidates": [
                {"model": "nanoowl_trt:google/owlvit-base-patch32+siglip"},
                {"model": "color_blob_sanity"},
            ],
        },
        {"type": "candidate_detections", "frontier_id": "frontier_a", "count": 0},
        {
            "type": "candidate_verified",
            "candidate": {"model": "nanoowl_trt:google/owlvit-base-patch32+siglip"},
        },
    ]

    summary = summarize_mission(
        mission,
        events,
        task={"id": "task_1", "expected_result": "not_found"},
        stack={"id": "stack_1"},
    )

    assert summary["frontiers_considered"] == 1
    assert summary["frontiers_visited"] == 1
    assert summary["frontier_candidate_count_total"] == 6
    assert summary["semantic_observation_events"] == 1
    assert summary["semantic_map_events"] == 1
    assert summary["semantic_scene_ir_events"] == 1
    assert summary["semantic_map_status_counts"] == {"ok": 1}
    assert summary["semantic_map_trigger_status_counts"] == {"ok": 1}
    assert summary["semantic_map_latency_ms"]["mean"] == 123.4
    assert summary["navigation_recovery_events"] == 1
    assert summary["navigation_timeout_events"] == 1
    assert summary["stuck_or_unreachable_events"] == 2
    assert summary["vlm_planner_events"] == 1
    assert summary["vlm_planner_status_counts"] == {"timeout": 1}
    assert summary["candidate_source_counts"] == {"color_blob": 1, "nanoowl": 1}
    assert summary["verified_source_counts"] == {"nanoowl": 1}
    assert summary["selected_frontier_metrics"]["mean_path_cost"] == 2.5
    assert summary["selected_frontier_metrics"]["mean_kg_relevance"] == 0.7
    assert summary["frontier_evidence"]["nav2_reachable_rate"] == 0.5
    assert summary["frontier_evidence"]["path_cost_source_counts"] == {
        "euclidean_or_unavailable": 1,
        "nav2_compute_path_to_pose": 1,
    }


def test_summarize_runs_adds_scientific_comparison_fields():
    runs = [
        {
            "stack_id": "hybrid",
            "success": True,
            "false_positive": False,
            "false_negative": False,
            "duration_s": 4.0,
            "distance_traveled_m": 2.0,
            "frontiers_considered": 2,
            "frontier_candidate_count_total": 5,
            "frontier_evidence": {
                "nav2_reachable_rate": 1.0,
                "path_cost_source_counts": {"nav2_compute_path_to_pose": 5},
                "candidate_type_counts": {"occupancy_grid_frontier": 5},
            },
            "selected_frontier_metrics": {"mean_path_cost": 2.0, "mean_safety_risk": 0.1},
            "semantic_observation_events": 1,
            "semantic_map_events": 2,
            "semantic_scene_ir_events": 1,
            "semantic_map_status_counts": {"ok": 1, "running": 1},
            "semantic_map_trigger_status_counts": {"ok": 1},
            "semantic_map_latency_ms": {"mean": 100.0},
            "navigation_recovery_events": 1,
            "navigation_timeout_events": 0,
            "stuck_or_unreachable_events": 0,
            "vlm_planner_events": 1,
            "vlm_planner_status_counts": {"ok": 1},
            "candidate_source_counts": {"yolo": 2, "color_blob": 1},
            "verified_source_counts": {"yolo": 1},
            "candidate_count_total": 3,
            "perception_latency_ms": {"mean": 120.0},
            "kg": {
                "node_count": 5,
                "edge_count": 7,
                "edge_type_counts": {"CONSIDERED_FRONTIER": 5, "SELECTED_FRONTIER": 1},
            },
        },
        {
            "stack_id": "hybrid",
            "success": True,
            "false_positive": False,
            "false_negative": False,
            "duration_s": 6.0,
            "distance_traveled_m": 3.0,
            "frontiers_considered": 3,
            "frontier_candidate_count_total": 7,
            "frontier_evidence": {
                "nav2_reachable_rate": 0.5,
                "path_cost_source_counts": {"euclidean_or_unavailable": 7},
                "candidate_type_counts": {"coverage_waypoint": 7},
            },
            "selected_frontier_metrics": {"mean_path_cost": 3.0, "mean_safety_risk": 0.2},
            "semantic_observation_events": 0,
            "semantic_map_events": 1,
            "semantic_scene_ir_events": 0,
            "semantic_map_status_counts": {"skipped": 1},
            "semantic_map_trigger_status_counts": {"skipped": 1},
            "semantic_map_latency_ms": {"mean": 10.0},
            "navigation_recovery_events": 3,
            "navigation_timeout_events": 2,
            "stuck_or_unreachable_events": 4,
            "vlm_planner_events": 1,
            "vlm_planner_status_counts": {"timeout": 1},
            "candidate_source_counts": {"nanoowl": 2},
            "verified_source_counts": {"nanoowl": 1},
            "candidate_count_total": 4,
            "perception_latency_ms": {"mean": 180.0},
            "kg": {"node_count": 6, "edge_count": 9, "edge_type_counts": {"VISITED_FRONTIER": 2}},
        },
    ]

    summary = summarize_runs(runs)
    stack_summary = summary["stacks"]["hybrid"]
    markdown = render_markdown_report(summary)

    assert stack_summary["success_rate"] == 1.0
    assert stack_summary["success_rate_ci95"][0] >= 0.0
    assert stack_summary["median_duration_s"] == 5.0
    assert stack_summary["mean_frontier_candidate_count"] == 6.0
    assert stack_summary["mean_frontier_nav2_reachable_rate"] == 0.75
    assert stack_summary["frontier_decision_edge_count"] == 8
    assert stack_summary["mean_selected_frontier_path_cost"] == 2.5
    assert stack_summary["mean_semantic_observation_events"] == 0.5
    assert stack_summary["mean_semantic_map_events"] == 1.5
    assert stack_summary["mean_semantic_scene_ir_events"] == 0.5
    assert stack_summary["semantic_map_status_counts"] == {"ok": 1, "running": 1, "skipped": 1}
    assert stack_summary["semantic_map_trigger_status_counts"] == {"ok": 1, "skipped": 1}
    assert stack_summary["mean_semantic_map_latency_ms"] == 55.0
    assert stack_summary["mean_navigation_recovery_events"] == 2.0
    assert stack_summary["mean_navigation_timeout_events"] == 1.0
    assert stack_summary["mean_stuck_or_unreachable_events"] == 2.0
    assert stack_summary["mean_vlm_planner_events"] == 1.0
    assert stack_summary["vlm_planner_status_counts"] == {"ok": 1, "timeout": 1}
    assert stack_summary["candidate_source_counts"] == {
        "color_blob": 1,
        "nanoowl": 2,
        "yolo": 2,
    }
    assert stack_summary["verified_source_counts"] == {"nanoowl": 1, "yolo": 1}
    assert stack_summary["efficiency_score"] is not None
    assert summary["rankings"]["success_constrained_efficiency"][0]["stack_id"] == "hybrid"
    assert "Object-Find Benchmark Summary" in markdown
    assert "Perception Proposal Sources" in markdown
    assert "Navigation Robustness" in markdown
    assert "Semantic Map Scene IR" in markdown


def test_summarize_mission_supports_absent_object_negative_control():
    mission = {
        "id": "mission_absent",
        "target_text": "red backpack",
        "result": "not_found",
        "found_object_id": None,
        "started_at": "2026-05-13T00:00:00Z",
        "ended_at": "2026-05-13T00:00:02Z",
    }

    summary = summarize_mission(
        mission,
        [],
        task={"id": "negative", "expected_result": "not_found"},
        stack={"id": "frontier_only"},
    )

    assert summary["success"] is True
    assert summary["false_positive"] is False
    assert summary["false_negative"] is False


def test_summarize_runs_excludes_unavailable_model_stack_from_rankings():
    runs = [
        {
            "stack_id": "frontier_only",
            "success": True,
            "false_positive": False,
            "false_negative": False,
            "duration_s": 8.0,
            "distance_traveled_m": 0.1,
            "frontiers_considered": 1,
            "perception_latency_ms": {"mean": 1.0},
            "perception_status": {
                "yolo": {"enabled": False, "available": False},
                "embedding": {"enabled": False, "available": False},
                "gemma4": {"enabled": False, "available": False},
            },
        },
        {
            "stack_id": "yolo_only",
            "success": True,
            "false_positive": False,
            "false_negative": False,
            "duration_s": 4.0,
            "distance_traveled_m": 0.0,
            "frontiers_considered": 1,
            "perception_latency_ms": {"mean": None},
            "perception_status": {
                "yolo": {"enabled": True, "available": False},
                "embedding": {"enabled": False, "available": False},
                "gemma4": {"enabled": False, "available": False},
            },
        },
    ]

    summary = summarize_runs(runs)

    assert summary["stacks"]["yolo_only"]["model_runtime_ready"] is False
    assert summary["stacks"]["frontier_only"]["model_runtime_ready"] is True
    assert [item["stack_id"] for item in summary["rankings"]["success_constrained_efficiency"]] == [
        "frontier_only"
    ]
