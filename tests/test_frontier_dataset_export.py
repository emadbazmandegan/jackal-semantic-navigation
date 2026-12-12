from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1] / "experiments" / "object_find"))

from export_frontier_dataset import export_run_frontiers, summarize_rows  # noqa: E402


def test_export_run_frontiers_labels_selected_and_visited(tmp_path):
    events_path = tmp_path / "events.jsonl"
    events = [
        {
            "type": "frontier_candidates",
            "frontiers": [
                {
                    "id": "frontier_a",
                    "frontier_type": "costmap_frontier",
                    "information_gain": 1.2,
                    "path_cost": 2.5,
                    "nav2_reachable": True,
                    "safety_risk": 0.1,
                    "semantic_novelty": 0.3,
                    "kg_relevance": 0.4,
                    "viewpoint_quality": 0.5,
                    "metadata": {
                        "path_cost_source": "nav2_compute_path_to_pose",
                        "safety_risk_source": "nav2_costmaps",
                        "source": "nav2_local_costmap",
                    },
                },
                {
                    "id": "frontier_b",
                    "frontier_type": "lidar_viewpoint",
                    "information_gain": 0.8,
                    "path_cost": 1.5,
                    "nav2_reachable": True,
                    "metadata": {"path_cost_source": "euclidean_or_unavailable"},
                },
            ],
        },
        {
            "type": "planner_decision",
            "action": "navigate_to_frontier",
            "frontier_id": "frontier_a",
            "score_breakdown": {"information_gain": 1.2},
        },
        {"type": "candidate_detections", "frontier_id": "frontier_a", "count": 0},
    ]
    events_path.write_text(
        "\n".join(json.dumps(event) for event in events) + "\n", encoding="utf-8"
    )
    run = {
        "task_id": "task",
        "stack_id": "stack",
        "runtime_profile": "gazebo",
        "mission_id": "mission_1",
        "target_text": "stop sign",
        "result": "found",
        "success": True,
        "duration_s": 12.0,
        "distance_traveled_m": 3.0,
        "artifacts": {"events": str(events_path)},
    }

    rows = export_run_frontiers(run)
    summary = summarize_rows(rows)

    assert len(rows) == 2
    selected = next(row for row in rows if row["frontier_id"] == "frontier_a")
    rejected = next(row for row in rows if row["frontier_id"] == "frontier_b")
    assert selected["selected"] is True
    assert selected["visited"] is True
    assert selected["selected_in_successful_run"] is True
    assert selected["path_cost_source"] == "nav2_compute_path_to_pose"
    assert rejected["selected"] is False
    assert summary["row_count"] == 2
    assert summary["selected_count"] == 1
    assert summary["frontier_type_counts"]["costmap_frontier"] == 1
