from __future__ import annotations

import os
import random
import sys
from pathlib import Path

import yaml

sys.path.append(str(Path(__file__).resolve().parents[1] / "experiments" / "object_find"))

from optimize_policy import (  # noqa: E402
    _failed_run_report,
    _optuna_storage_url,
    build_trial_stack,
    evaluate_objective,
    sample_random_params,
)
from run_experiment import _experiment_env  # noqa: E402


def test_experiment_env_applies_stack_overrides_and_restores(monkeypatch):
    monkeypatch.setenv("JACKAL_MAPLESS_MAX_STEP_M", "old")
    stack = {
        "id": "policy_stack",
        "perception_mode": "simulation",
        "model_profile": "",
        "kg_aware": True,
        "env": {
            "JACKAL_MAPLESS_MAX_STEP_M": 2.0,
            "JACKAL_USE_NAV2": True,
            "JACKAL_MAP_TOPIC": "",
            "JACKAL_REMOVE_ME": None,
        },
    }

    with _experiment_env(stack, "gazebo"):
        assert os.environ["JACKAL_AGENT_PROFILE"] == "gazebo"
        assert os.environ["JACKAL_KG_AWARE_PLANNING"] == "1"
        assert os.environ["JACKAL_MAPLESS_MAX_STEP_M"] == "2.0"
        assert os.environ["JACKAL_USE_NAV2"] == "1"
        assert os.environ["JACKAL_MAP_TOPIC"] == ""
        assert os.environ["HF_HOME"].endswith(".cache/huggingface")
        assert os.environ["TRANSFORMERS_CACHE"] == os.environ["HF_HOME"]
        assert "JACKAL_REMOVE_ME" not in os.environ

    assert os.environ["JACKAL_MAPLESS_MAX_STEP_M"] == "old"
    assert "HF_HOME" not in os.environ
    assert "TRANSFORMERS_CACHE" not in os.environ


def test_smoke_benchmark_speed_overrides_slow_stack_settings():
    stack = {
        "id": "policy_stack",
        "perception_mode": "local",
        "model_profile": "yolo_gemma_e2b",
        "kg_aware": True,
        "env": {
            "JACKAL_MAX_MISSION_DURATION_S": 420,
            "JACKAL_MISSION_MAX_FRONTIERS": 45,
            "JACKAL_SEMANTIC_MAP_ENABLED": 1,
            "JACKAL_VLM_PRELOAD_BLOCK": 1,
        },
    }

    with _experiment_env(stack, "gazebo", benchmark_speed="smoke"):
        assert os.environ["JACKAL_MAX_MISSION_DURATION_S"] == "120"
        assert os.environ["JACKAL_MISSION_MAX_FRONTIERS"] == "6"
        assert os.environ["JACKAL_NAV2_GOAL_TIMEOUT_S"] == "36"
        assert os.environ["JACKAL_FRONTIER_NAVIGATION_TIMEOUT_S"] == "36"
        assert os.environ["JACKAL_FRONTIER_REACHED_TOLERANCE_M"] == "1.8"
        assert os.environ["JACKAL_SEMANTIC_MAP_ENABLED"] == "0"
        assert os.environ["JACKAL_VLM_PRELOAD_BLOCK"] == "0"
        assert os.environ["JACKAL_VLM_PRELOAD_STRICT"] == "0"


def test_evaluate_objective_penalizes_failures_but_keeps_target_nav_time():
    runs = [
        {
            "success": True,
            "false_positive": False,
            "false_negative": False,
            "duration_s": 10.0,
            "distance_traveled_m": 4.0,
            "frontiers_considered": 2,
            "navigation_recovery_events": 1,
        },
        {
            "success": False,
            "false_positive": False,
            "false_negative": True,
            "duration_s": 30.0,
            "distance_traveled_m": 8.0,
            "frontiers_considered": 5,
            "navigation_recovery_events": 2,
        },
    ]

    objective = evaluate_objective(
        runs,
        success_threshold=0.9,
        max_false_positive_rate=0.0,
        failure_penalty_s=100.0,
    )

    assert objective["success_rate"] == 0.5
    assert objective["mean_success_duration_s"] == 10.0
    assert objective["mean_distance_traveled_m"] == 6.0
    assert objective["mean_frontiers_considered"] == 3.5
    assert objective["mean_recovery_events"] == 1.5
    assert objective["failure_count"] == 1
    assert objective["eligible"] is False
    assert objective["distance_penalty_s"] == 3.0
    assert objective["frontier_penalty_s"] == 7.0
    assert objective["recovery_penalty_s"] == 30.0
    assert objective["score_s"] == 140.0


def test_evaluate_objective_penalizes_latency_stuck_vlm_and_collisions():
    runs = [
        {
            "success": True,
            "false_positive": False,
            "false_negative": False,
            "duration_s": 20.0,
            "distance_traveled_m": 2.0,
            "frontiers_considered": 1,
            "navigation_recovery_events": 0,
            "navigation_timeout_events": 1,
            "stuck_or_unreachable_events": 2,
            "event_counts": {"gazebo_contact": 1},
            "perception_latency_ms": {"mean": 1000.0},
            "semantic_map_latency_ms": {"mean": 5000.0},
            "vlm_planner_status_counts": {"timeout": 1, "ok": 1},
            "perception_status": {
                "yolo": {"enabled": True, "available": True},
                "gemma4": {"enabled": True, "available": True},
            },
        }
    ]

    objective = evaluate_objective(
        runs,
        success_threshold=0.8,
        failure_penalty_s=100.0,
        distance_weight=0.0,
        frontier_weight=0.0,
        recovery_weight=0.0,
        navigation_timeout_weight=10.0,
        stuck_weight=20.0,
        perception_latency_weight=0.001,
        semantic_latency_weight=0.001,
        vlm_timeout_weight=30.0,
        collision_weight=200.0,
    )

    assert objective["success_rate"] == 1.0
    assert objective["collision_rate"] == 1.0
    assert objective["eligible"] is False
    assert objective["mean_perception_latency_ms"] == 1000.0
    assert objective["mean_semantic_map_latency_ms"] == 5000.0
    assert objective["mean_vlm_planner_timeouts"] == 1.0
    assert objective["navigation_timeout_penalty_s"] == 10.0
    assert objective["stuck_penalty_s"] == 40.0
    assert objective["perception_latency_penalty_s"] == 1.0
    assert objective["semantic_latency_penalty_s"] == 5.0
    assert objective["vlm_timeout_penalty_s"] == 30.0
    assert objective["collision_penalty_s"] == 200.0
    assert objective["score_s"] == 306.0


def test_optuna_storage_url_defaults_to_resumable_sqlite(tmp_path):
    default_storage = _optuna_storage_url(None, tmp_path / "report")
    explicit_file = _optuna_storage_url(tmp_path / "study.db", tmp_path / "report")
    explicit_url = _optuna_storage_url("postgresql://example/study", tmp_path / "report")

    assert default_storage.startswith("sqlite:///")
    assert default_storage.endswith("/report/optuna_study.db")
    assert explicit_file.startswith("sqlite:///")
    assert explicit_file.endswith("/study.db")
    assert explicit_url == "postgresql://example/study"


def test_failed_run_report_counts_timeout_as_failed_benchmark_row():
    report = _failed_run_report(
        task={
            "id": "cross_aisle",
            "target_text": "stop sign",
            "expected_object_id": "object_stop_sign_001",
        },
        stack={"id": "policy_stack", "perception_mode": "local"},
        repeat_index=0,
        runtime_profile="gazebo",
        result="timeout",
        duration_s=90.0,
        error="Run timed out after 90 seconds.",
    )

    objective = evaluate_objective([report], success_threshold=0.5, failure_penalty_s=180.0)

    assert report["success"] is False
    assert report["false_negative"] is True
    assert report["frontier_candidate_count_total"] == 0
    assert report["frontier_evidence"]["selected_count"] == 0
    assert objective["run_count"] == 1
    assert objective["failure_count"] == 1
    assert objective["mean_duration_s"] == 90.0


def test_build_trial_stack_merges_fixed_base_and_sampled_env():
    stack = build_trial_stack(
        {"id": "base", "label": "Base", "env": {"JACKAL_INFO_GAIN_WEIGHT": 1.0}},
        2,
        {"JACKAL_USE_NAV2": 1},
        {"JACKAL_INFO_GAIN_WEIGHT": 2.0},
    )

    assert stack["id"] == "base_policy_002"
    assert stack["env"]["JACKAL_USE_NAV2"] == 1
    assert stack["env"]["JACKAL_INFO_GAIN_WEIGHT"] == 2.0


def test_sample_random_params_respects_integer_choices():
    params = sample_random_params(
        [
            {"name": "float_param", "type": "float", "low": 1.0, "high": 2.0},
            {"name": "int_param", "type": "int", "low": 3, "high": 5},
            {"name": "choice_param", "type": "int", "choices": [12, 18]},
        ],
        random.Random(7),
    )

    assert 1.0 <= params["float_param"] <= 2.0
    assert 3 <= params["int_param"] <= 5
    assert params["choice_param"] in {12, 18}


def test_kg_vlm_stacks_enable_vlm_planning():
    stacks_path = (
        Path(__file__).resolve().parents[1] / "experiments" / "object_find" / "stacks.yaml"
    )
    stacks = yaml.safe_load(stacks_path.read_text(encoding="utf-8"))["stacks"]
    by_id = {stack["id"]: stack for stack in stacks}

    for stack_id in (
        "yolo_gemma_e2b_kg",
        "yolo_gemma_e4b_kg",
        "hybrid_gemma_e2b_kg",
        "hybrid_gemma_e4b_kg",
    ):
        assert by_id[stack_id]["kg_aware"] is True
        assert by_id[stack_id]["env"]["JACKAL_VLM_PLANNING_ENABLED"] == 1


def test_warehouse_backpack_optuna_files_define_cross_aisle_benchmark():
    root = Path(__file__).resolve().parents[1] / "experiments" / "object_find"
    tasks = yaml.safe_load((root / "tasks_warehouse_backpack.yaml").read_text())["tasks"]
    search_space = yaml.safe_load(
        (root / "search_spaces" / "warehouse_backpack_optuna.yaml").read_text()
    )

    assert len(tasks) == 3
    assert all(task["scenario_reset"] == "cross_aisle" for task in tasks)
    assert all(task["target_text"] == "red backpack" for task in tasks)
    assert all(task["min_robot_target_distance_m"] >= 8.0 for task in tasks)
    assert search_space["fixed_env"]["JACKAL_ALLOW_SCENARIO_TRUTH_FRONTIERS"] == 0
    assert search_space["fixed_env"]["JACKAL_VLM_PLANNING_ENABLED"] == 1
    assert search_space["fixed_env"]["JACKAL_VLM_PLANNING_SYNC"] == 0
    assert search_space["fixed_env"]["JACKAL_VLM_PRELOAD"] == 1
    names = {item["name"] for item in search_space["parameters"]}
    assert "JACKAL_KG_RELEVANCE_WEIGHT" in names
    assert "JACKAL_NAV2_STUCK_TIMEOUT_S" in names
