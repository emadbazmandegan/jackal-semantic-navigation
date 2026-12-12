from __future__ import annotations

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1] / "experiments" / "object_find"))

from validate_reports import assess_run, summarize_assessments  # noqa: E402


def test_validate_reports_rejects_unavailable_enabled_model():
    assessment = assess_run(
        {
            "task_id": "negative",
            "stack_id": "yolo_only",
            "runtime_profile": "gazebo",
            "repeat_index": 0,
            "expected_result": "not_found",
            "result": "not_found",
            "success": True,
            "false_positive": False,
            "false_negative": False,
            "perception_mode": "local",
            "candidate_count_total": 0,
            "kg": {"mission_count": 1, "mirror_errors": []},
            "perception_status": {
                "yolo": {"enabled": True, "available": False},
                "embedding": {"enabled": False, "available": False},
                "gemma4": {"enabled": False, "available": False},
            },
        }
    )

    assert assessment["trust_level"] == "invalid"
    assert "enabled_model_runtime_unavailable" in assessment["issues"]
    assert assessment["valid_for"] == ["diagnostic_only"]


def test_validate_reports_accepts_color_blob_sanity_positive():
    assessment = assess_run(
        {
            "task_id": "positive",
            "stack_id": "color_blob_sanity",
            "runtime_profile": "gazebo",
            "repeat_index": 0,
            "expected_result": "found",
            "result": "found",
            "success": True,
            "false_positive": False,
            "false_negative": False,
            "perception_mode": "local",
            "candidate_count_total": 1,
            "kg": {"mission_count": 1, "mirror_errors": []},
            "perception_artifacts": {"frame_count": 1, "crop_count": 1},
            "perception_status": {
                "color_blob": {"enabled": True, "available": True},
                "yolo": {"enabled": False, "available": False},
                "embedding": {"enabled": False, "available": False},
                "gemma4": {"enabled": False, "available": False},
            },
        }
    )
    summary = summarize_assessments([assessment])

    assert assessment["trust_level"] == "valid"
    assert "camera_mission_kg_sanity" in assessment["valid_for"]
    assert summary["valid_runs"] == 1
