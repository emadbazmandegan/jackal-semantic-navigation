from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import shlex
import time
from pathlib import Path
from typing import Any

import yaml
from metrics import render_markdown_report, summarize_runs
from run_experiment import EXPERIMENT_ROOT, _load_yaml, run_one

DEFAULT_FIXED_ENV: dict[str, Any] = {
    "JACKAL_MAPLESS_PLANNING": 1,
    "JACKAL_USE_NAV2": 1,
    "JACKAL_MAP_FRAME": "odom",
    "JACKAL_ODOM_FRAME": "odom",
    "JACKAL_BASE_FRAME": "base_link",
    "JACKAL_MAP_TOPIC": "",
    "JACKAL_NAV2_ACTION": "/j100_kg/navigate_to_pose",
    "JACKAL_ALLOW_SCENARIO_TRUTH_FRONTIERS": 0,
    "JACKAL_EXPERIMENT_READY_TIMEOUT_S": 10,
    "JACKAL_MAX_MISSION_DURATION_S": 300,
}


DEFAULT_SEARCH_SPACE: list[dict[str, Any]] = [
    {"name": "JACKAL_INFO_GAIN_WEIGHT", "type": "float", "low": 0.6, "high": 2.8},
    {"name": "JACKAL_TARGET_PRIOR_WEIGHT", "type": "float", "low": 0.0, "high": 2.5},
    {"name": "JACKAL_KG_RELEVANCE_WEIGHT", "type": "float", "low": 0.0, "high": 2.5},
    {"name": "JACKAL_SEMANTIC_NOVELTY_WEIGHT", "type": "float", "low": 0.0, "high": 1.5},
    {"name": "JACKAL_VIEWPOINT_QUALITY_WEIGHT", "type": "float", "low": 0.0, "high": 1.2},
    {"name": "JACKAL_TRAVEL_COST_WEIGHT", "type": "float", "low": 0.0, "high": 0.9},
    {"name": "JACKAL_REVISIT_PENALTY_WEIGHT", "type": "float", "low": 0.5, "high": 4.0},
    {"name": "JACKAL_RISK_WEIGHT", "type": "float", "low": 0.5, "high": 4.0},
    {"name": "JACKAL_MAPLESS_MAX_VIEWPOINTS", "type": "int", "low": 4, "high": 16},
    {"name": "JACKAL_MAPLESS_MIN_STEP_M", "type": "float", "low": 0.4, "high": 1.1},
    {"name": "JACKAL_MAPLESS_MAX_STEP_M", "type": "float", "low": 0.8, "high": 2.3},
    {"name": "JACKAL_MAPLESS_MIN_CLEARANCE_M", "type": "float", "low": 0.55, "high": 1.2},
    {
        "name": "JACKAL_MAPLESS_SECTOR_DEGREES",
        "type": "int",
        "choices": [12, 15, 18, 24, 30],
    },
    {
        "name": "JACKAL_MAPLESS_MAX_ABS_ANGLE_DEGREES",
        "type": "int",
        "low": 80,
        "high": 140,
    },
    {"name": "JACKAL_VLM_PLANNING_MAX_FRONTIERS", "type": "int", "low": 2, "high": 6},
    {
        "name": "JACKAL_VLM_PLANNING_MIN_CONFIDENCE",
        "type": "float",
        "low": 0.5,
        "high": 0.85,
    },
    {
        "name": "JACKAL_TARGET_SCAN_DEGREES",
        "type": "int",
        "choices": [60, 90, 120, 135, 180],
    },
    {
        "name": "JACKAL_NAV2_NEAR_GOAL_TOLERANCE_M",
        "type": "float",
        "low": 0.35,
        "high": 0.9,
    },
    {"name": "JACKAL_NAV2_GOAL_TIMEOUT_S", "type": "int", "low": 20, "high": 120},
    {"name": "JACKAL_NAV_RECOVERY_ATTEMPTS", "type": "int", "low": 1, "high": 5},
    {"name": "JACKAL_MISSION_MAX_FRONTIERS", "type": "int", "low": 8, "high": 30},
]


async def main() -> None:
    args = parse_args()
    tasks = _select_by_id(_load_yaml(args.tasks)["tasks"], args.task, "task")
    stacks = _load_yaml(args.stacks)["stacks"]
    base_stack = _find_one(stacks, args.base_stack, "stack")
    search_space, fixed_env = _load_search_space(args.search_space)
    fixed_env = {**DEFAULT_FIXED_ENV, **fixed_env}

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "started_at_wall_time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "method": args.method,
        "runtime_profile": args.runtime_profile,
        "benchmark_speed": args.benchmark_speed,
        "base_stack": base_stack,
        "tasks": tasks,
        "repeats": args.repeats,
        "trials": args.trials,
        "seed": args.seed,
        "success_threshold": args.success_threshold,
        "max_false_positive_rate": args.max_false_positive_rate,
        "failure_penalty_s": args.failure_penalty_s,
        "distance_weight": args.distance_weight,
        "frontier_weight": args.frontier_weight,
        "recovery_weight": args.recovery_weight,
        "navigation_timeout_weight": args.navigation_timeout_weight,
        "stuck_weight": args.stuck_weight,
        "perception_latency_weight": args.perception_latency_weight,
        "semantic_latency_weight": args.semantic_latency_weight,
        "vlm_timeout_weight": args.vlm_timeout_weight,
        "collision_weight": args.collision_weight,
        "max_collision_rate": args.max_collision_rate,
        "require_model_runtime_ready": args.require_model_runtime_ready,
        "run_timeout_s": args.run_timeout_s,
        "study_name": args.study_name,
        "study_storage": args.study_storage,
        "load_if_exists": args.load_if_exists,
        "fixed_env": fixed_env,
        "search_space": search_space,
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    best: dict[str, Any] | None = None
    trial_log = output_dir / "optimization_trials.jsonl"
    if args.method == "optuna":
        results = await _run_optuna(args, tasks, base_stack, search_space, fixed_env, output_dir)
    else:
        results = await _run_random(args, tasks, base_stack, search_space, fixed_env, output_dir)

    with trial_log.open("w", encoding="utf-8") as handle:
        for result in results:
            handle.write(json.dumps(result) + "\n")
            if best is None or result["objective"]["score_s"] < best["objective"]["score_s"]:
                best = result

    summary = {
        "method": args.method,
        "trial_count": len(results),
        "best": best,
        "ranked_trials": sorted(
            (
                {
                    "trial_index": item["trial_index"],
                    "score_s": item["objective"]["score_s"],
                    "success_rate": item["objective"]["success_rate"],
                    "mean_success_duration_s": item["objective"]["mean_success_duration_s"],
                    "eligible": item["objective"]["eligible"],
                    "constraints_satisfied": item["objective"].get("constraints_satisfied"),
                    "collision_rate": item["objective"].get("collision_rate"),
                    "mean_perception_latency_ms": item["objective"].get(
                        "mean_perception_latency_ms"
                    ),
                    "mean_navigation_timeout_events": item["objective"].get(
                        "mean_navigation_timeout_events"
                    ),
                    "mean_stuck_or_unreachable_events": item["objective"].get(
                        "mean_stuck_or_unreachable_events"
                    ),
                }
                for item in results
            ),
            key=lambda item: item["score_s"],
        ),
    }
    (output_dir / "optimization_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    if best is not None:
        _write_best_config(output_dir, best)
    print(json.dumps(summary, indent=2))


async def _run_random(
    args: argparse.Namespace,
    tasks: list[dict[str, Any]],
    base_stack: dict[str, Any],
    search_space: list[dict[str, Any]],
    fixed_env: dict[str, Any],
    output_dir: Path,
) -> list[dict[str, Any]]:
    rng = random.Random(args.seed)
    results = []
    for trial_index in range(args.trials):
        params = sample_random_params(search_space, rng)
        result = await run_policy_trial(
            trial_index=trial_index,
            params=params,
            tasks=tasks,
            base_stack=base_stack,
            fixed_env=fixed_env,
            repeats=args.repeats,
            runtime_profile=args.runtime_profile,
            benchmark_speed=args.benchmark_speed,
            output_dir=output_dir,
            success_threshold=args.success_threshold,
            max_false_positive_rate=args.max_false_positive_rate,
            failure_penalty_s=args.failure_penalty_s,
            distance_weight=args.distance_weight,
            frontier_weight=args.frontier_weight,
            recovery_weight=args.recovery_weight,
            navigation_timeout_weight=args.navigation_timeout_weight,
            stuck_weight=args.stuck_weight,
            perception_latency_weight=args.perception_latency_weight,
            semantic_latency_weight=args.semantic_latency_weight,
            vlm_timeout_weight=args.vlm_timeout_weight,
            collision_weight=args.collision_weight,
            max_collision_rate=args.max_collision_rate,
            require_model_runtime_ready=args.require_model_runtime_ready,
            run_timeout_s=args.run_timeout_s,
        )
        results.append(result)
        _print_trial_result(result)
    return results


async def _run_optuna(
    args: argparse.Namespace,
    tasks: list[dict[str, Any]],
    base_stack: dict[str, Any],
    search_space: list[dict[str, Any]],
    fixed_env: dict[str, Any],
    output_dir: Path,
) -> list[dict[str, Any]]:
    try:
        import optuna
    except ImportError as exc:
        raise SystemExit(
            "Optuna is not installed in this environment. Use --method random, or install optuna "
            "in the project venv and rerun with --method optuna."
        ) from exc

    sampler = optuna.samplers.TPESampler(seed=args.seed)
    storage = _optuna_storage_url(args.study_storage, output_dir)
    study_name = args.study_name or output_dir.name
    study = optuna.create_study(
        direction="minimize",
        sampler=sampler,
        storage=storage,
        study_name=study_name,
        load_if_exists=args.load_if_exists,
    )
    results = []
    for trial_index in range(args.trials):
        trial = study.ask()
        params = suggest_optuna_params(search_space, trial)
        result = await run_policy_trial(
            trial_index=trial_index,
            params=params,
            tasks=tasks,
            base_stack=base_stack,
            fixed_env=fixed_env,
            repeats=args.repeats,
            runtime_profile=args.runtime_profile,
            benchmark_speed=args.benchmark_speed,
            output_dir=output_dir,
            success_threshold=args.success_threshold,
            max_false_positive_rate=args.max_false_positive_rate,
            failure_penalty_s=args.failure_penalty_s,
            distance_weight=args.distance_weight,
            frontier_weight=args.frontier_weight,
            recovery_weight=args.recovery_weight,
            navigation_timeout_weight=args.navigation_timeout_weight,
            stuck_weight=args.stuck_weight,
            perception_latency_weight=args.perception_latency_weight,
            semantic_latency_weight=args.semantic_latency_weight,
            vlm_timeout_weight=args.vlm_timeout_weight,
            collision_weight=args.collision_weight,
            max_collision_rate=args.max_collision_rate,
            require_model_runtime_ready=args.require_model_runtime_ready,
            run_timeout_s=args.run_timeout_s,
        )
        study.tell(trial, result["objective"]["score_s"])
        result["optuna_trial_number"] = trial.number
        result["optuna_study_name"] = study.study_name
        result["optuna_storage"] = storage
        results.append(result)
        _print_trial_result(result)
    return results


async def run_policy_trial(
    *,
    trial_index: int,
    params: dict[str, Any],
    tasks: list[dict[str, Any]],
    base_stack: dict[str, Any],
    fixed_env: dict[str, Any],
    repeats: int,
    runtime_profile: str,
    benchmark_speed: str,
    output_dir: Path,
    success_threshold: float,
    max_false_positive_rate: float,
    failure_penalty_s: float,
    distance_weight: float,
    frontier_weight: float,
    recovery_weight: float,
    navigation_timeout_weight: float,
    stuck_weight: float,
    perception_latency_weight: float,
    semantic_latency_weight: float,
    vlm_timeout_weight: float,
    collision_weight: float,
    max_collision_rate: float,
    require_model_runtime_ready: bool,
    run_timeout_s: float | None,
) -> dict[str, Any]:
    trial_dir = output_dir / f"trial_{trial_index:03d}"
    trial_dir.mkdir(parents=True, exist_ok=True)
    stack = build_trial_stack(base_stack, trial_index, fixed_env, params)
    (trial_dir / "config.json").write_text(json.dumps(stack, indent=2), encoding="utf-8")

    runs: list[dict[str, Any]] = []
    error: str | None = None
    started = time.monotonic()
    try:
        with (trial_dir / "runs.jsonl").open("w", encoding="utf-8") as handle:
            for repeat_index in range(repeats):
                for task in tasks:
                    try:
                        run_coro = run_one(
                            task=task,
                            stack=stack,
                            repeat_index=repeat_index,
                            runtime_profile=runtime_profile,
                            benchmark_speed=benchmark_speed,
                            data_dir=(
                                trial_dir
                                / "data"
                                / stack["id"]
                                / str(task["id"])
                                / str(repeat_index)
                            ),
                            mission_timeout_s=run_timeout_s,
                        )
                        run = await run_coro
                    except asyncio.TimeoutError:
                        error = f"Run timed out after {run_timeout_s} seconds."
                        run = _failed_run_report(
                            task=task,
                            stack=stack,
                            repeat_index=repeat_index,
                            runtime_profile=runtime_profile,
                            benchmark_speed=benchmark_speed,
                            result="timeout",
                            duration_s=run_timeout_s,
                            error=error,
                        )
                    except Exception as exc:
                        error = f"{type(exc).__name__}: {exc}"
                        run = _failed_run_report(
                            task=task,
                            stack=stack,
                            repeat_index=repeat_index,
                            runtime_profile=runtime_profile,
                            benchmark_speed=benchmark_speed,
                            result="error",
                            duration_s=None,
                            error=error,
                        )
                    runs.append(run)
                    handle.write(json.dumps(run) + "\n")
                    handle.flush()
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"

    summary = summarize_runs(runs)
    objective = evaluate_objective(
        runs,
        success_threshold=success_threshold,
        max_false_positive_rate=max_false_positive_rate,
        failure_penalty_s=failure_penalty_s,
        distance_weight=distance_weight,
        frontier_weight=frontier_weight,
        recovery_weight=recovery_weight,
        navigation_timeout_weight=navigation_timeout_weight,
        stuck_weight=stuck_weight,
        perception_latency_weight=perception_latency_weight,
        semantic_latency_weight=semantic_latency_weight,
        vlm_timeout_weight=vlm_timeout_weight,
        collision_weight=collision_weight,
        max_collision_rate=max_collision_rate,
        require_model_runtime_ready=require_model_runtime_ready,
    )
    if error:
        objective["score_s"] += failure_penalty_s
        objective["error"] = error
    (trial_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (trial_dir / "summary.md").write_text(render_markdown_report(summary), encoding="utf-8")
    (trial_dir / "objective.json").write_text(json.dumps(objective, indent=2), encoding="utf-8")
    return {
        "trial_index": trial_index,
        "stack_id": stack["id"],
        "params": params,
        "fixed_env": fixed_env,
        "objective": objective,
        "summary": summary,
        "run_count": len(runs),
        "wall_time_s": round(time.monotonic() - started, 3),
        "artifacts": {
            "trial_dir": str(trial_dir),
            "config": str(trial_dir / "config.json"),
            "runs": str(trial_dir / "runs.jsonl"),
            "summary": str(trial_dir / "summary.json"),
            "objective": str(trial_dir / "objective.json"),
        },
    }


def _failed_run_report(
    *,
    task: dict[str, Any],
    stack: dict[str, Any],
    repeat_index: int,
    runtime_profile: str,
    result: str,
    duration_s: float | None,
    error: str,
    benchmark_speed: str = "scientific",
) -> dict[str, Any]:
    expected_result = task.get("expected_result") or "found"
    return {
        "task_id": task.get("id"),
        "stack_id": stack.get("id"),
        "mission_id": f"{result}_{task.get('id')}_{repeat_index}",
        "target_text": task.get("target_text"),
        "expected_result": expected_result,
        "result": result,
        "success": result == "not_found" and expected_result == "not_found",
        "false_positive": False,
        "false_negative": expected_result == "found",
        "expected_object_id": task.get("expected_object_id"),
        "found_object_id": None,
        "duration_s": duration_s,
        "distance_traveled_m": None,
        "event_count": 0,
        "event_counts": {},
        "frontiers_considered": 0,
        "frontiers_visited": 0,
        "frontier_candidate_events": 0,
        "frontier_candidate_count_total": 0,
        "active_scan_time_s": 0.0,
        "candidate_events": 0,
        "candidate_count_total": 0,
        "verified_events": 0,
        "semantic_observation_events": 0,
        "semantic_map_events": 0,
        "semantic_map_status_counts": {},
        "semantic_map_trigger_events": 0,
        "semantic_map_trigger_status_counts": {},
        "semantic_scene_ir_events": 0,
        "semantic_map_latency_ms": {"count": 0, "mean": None, "max": None},
        "navigation_recovery_events": 0,
        "navigation_timeout_events": 0,
        "stuck_or_unreachable_events": 0,
        "collision_events": 0,
        "contact_events": 0,
        "vlm_planner_events": 0,
        "vlm_planner_status_counts": {},
        "planner_score_terms": {},
        "selected_frontier_metrics": {
            "mean_path_cost": None,
            "mean_safety_risk": None,
            "mean_semantic_novelty": None,
            "mean_kg_relevance": None,
            "mean_viewpoint_quality": None,
        },
        "frontier_evidence": {
            "candidate_type_counts": {},
            "path_cost_source_counts": {},
            "nav2_reachable_count": 0,
            "nav2_reachable_total": 0,
            "nav2_reachable_rate": None,
            "selected_count": 0,
            "selected_with_path_cost_count": 0,
            "selected_nav2_reachable_count": 0,
        },
        "target_found_event": None,
        "perception_latency_ms": {"count": 0, "mean": None, "max": None},
        "repeat_index": repeat_index,
        "runtime_profile": runtime_profile,
        "benchmark_speed": benchmark_speed,
        "perception_mode": stack.get("perception_mode"),
        "model_profile": stack.get("model_profile"),
        "kg_aware": bool(stack.get("kg_aware", False)),
        "env_overrides": stack.get("env", {}),
        "error": error,
    }


def evaluate_objective(
    runs: list[dict[str, Any]],
    *,
    success_threshold: float = 0.9,
    max_false_positive_rate: float = 0.0,
    failure_penalty_s: float = 600.0,
    distance_weight: float = 0.5,
    frontier_weight: float = 2.0,
    recovery_weight: float = 20.0,
    navigation_timeout_weight: float = 15.0,
    stuck_weight: float = 25.0,
    perception_latency_weight: float = 0.002,
    semantic_latency_weight: float = 0.001,
    vlm_timeout_weight: float = 45.0,
    collision_weight: float = 300.0,
    max_collision_rate: float = 0.0,
    require_model_runtime_ready: bool = True,
) -> dict[str, Any]:
    if not runs:
        return {
            "score_s": failure_penalty_s * 2.0,
            "eligible": False,
            "success_rate": 0.0,
            "false_positive_rate": 0.0,
            "false_negative_rate": 0.0,
            "mean_success_duration_s": None,
            "mean_duration_s": None,
            "mean_distance_traveled_m": None,
            "mean_frontiers_considered": None,
            "mean_recovery_events": None,
            "mean_navigation_timeout_events": None,
            "mean_stuck_or_unreachable_events": None,
            "mean_collision_events": None,
            "collision_rate": 0.0,
            "mean_perception_latency_ms": None,
            "mean_semantic_map_latency_ms": None,
            "mean_vlm_planner_timeouts": None,
            "model_runtime_ready": True,
            "failure_count": 0,
            "run_count": 0,
        }

    successes = [run for run in runs if run.get("success")]
    success_rate = len(successes) / len(runs)
    false_positive_rate = _rate(runs, "false_positive")
    false_negative_rate = _rate(runs, "false_negative")
    success_durations = [
        float(run["duration_s"]) for run in successes if run.get("duration_s") is not None
    ]
    all_durations = [float(run["duration_s"]) for run in runs if run.get("duration_s") is not None]
    mean_success_duration = _mean(success_durations)
    mean_duration = _mean(all_durations)
    mean_distance = _mean(_numeric_run_values(runs, "distance_traveled_m"))
    mean_frontiers = _mean(_numeric_run_values(runs, "frontiers_considered", default=0.0))
    mean_recovery_events = _mean(
        _numeric_run_values(runs, "navigation_recovery_events", default=0.0)
    )
    mean_navigation_timeouts = _mean(
        _numeric_run_values(runs, "navigation_timeout_events", default=0.0)
    )
    mean_stuck_or_unreachable = _mean(
        _numeric_run_values(runs, "stuck_or_unreachable_events", default=0.0)
    )
    mean_collision_events = _mean(_collision_event_counts(runs))
    collision_rate = sum(1.0 for value in _collision_event_counts(runs) if value > 0.0) / len(runs)
    mean_perception_latency = _mean(_summary_mean_values(runs, "perception_latency_ms"))
    mean_semantic_latency = _mean(_summary_mean_values(runs, "semantic_map_latency_ms"))
    mean_vlm_planner_timeouts = _mean(_vlm_planner_timeout_counts(runs))
    model_runtime_ready = _model_runtime_ready(runs)
    failure_rate = 1.0 - success_rate
    base_duration_s = (
        mean_success_duration if mean_success_duration is not None else failure_penalty_s
    )
    failure_penalty = failure_rate * failure_penalty_s
    success_shortfall_penalty = max(0.0, success_threshold - success_rate) * failure_penalty_s
    false_positive_penalty = (
        max(0.0, false_positive_rate - max_false_positive_rate) * failure_penalty_s * 2.0
    )
    collision_penalty = max(0.0, collision_rate - max_collision_rate) * collision_weight
    distance_penalty = (mean_distance or 0.0) * distance_weight
    frontier_penalty = (mean_frontiers or 0.0) * frontier_weight
    recovery_penalty = (mean_recovery_events or 0.0) * recovery_weight
    navigation_timeout_penalty = (mean_navigation_timeouts or 0.0) * navigation_timeout_weight
    stuck_penalty = (mean_stuck_or_unreachable or 0.0) * stuck_weight
    perception_latency_penalty = (mean_perception_latency or 0.0) * perception_latency_weight
    semantic_latency_penalty = (mean_semantic_latency or 0.0) * semantic_latency_weight
    vlm_timeout_penalty = (mean_vlm_planner_timeouts or 0.0) * vlm_timeout_weight
    model_runtime_penalty = (
        failure_penalty_s if require_model_runtime_ready and not model_runtime_ready else 0.0
    )
    score = (
        base_duration_s
        + failure_penalty
        + success_shortfall_penalty
        + false_positive_penalty
        + collision_penalty
        + distance_penalty
        + frontier_penalty
        + recovery_penalty
        + navigation_timeout_penalty
        + stuck_penalty
        + perception_latency_penalty
        + semantic_latency_penalty
        + vlm_timeout_penalty
        + model_runtime_penalty
    )
    return {
        "score_s": round(score, 3),
        "eligible": success_rate >= success_threshold
        and false_positive_rate <= max_false_positive_rate
        and collision_rate <= max_collision_rate
        and (model_runtime_ready or not require_model_runtime_ready),
        "collision_safe": collision_rate <= max_collision_rate,
        "model_runtime_ready": model_runtime_ready,
        "constraints_satisfied": success_rate >= success_threshold
        and false_positive_rate <= max_false_positive_rate
        and collision_rate <= max_collision_rate
        and (model_runtime_ready or not require_model_runtime_ready),
        "success_rate": round(success_rate, 4),
        "false_positive_rate": round(false_positive_rate, 4),
        "false_negative_rate": round(false_negative_rate, 4),
        "collision_rate": round(collision_rate, 4),
        "mean_success_duration_s": _round_or_none(mean_success_duration),
        "mean_duration_s": _round_or_none(mean_duration),
        "mean_distance_traveled_m": _round_or_none(mean_distance),
        "mean_frontiers_considered": _round_or_none(mean_frontiers),
        "mean_recovery_events": _round_or_none(mean_recovery_events),
        "mean_navigation_timeout_events": _round_or_none(mean_navigation_timeouts),
        "mean_stuck_or_unreachable_events": _round_or_none(mean_stuck_or_unreachable),
        "mean_collision_events": _round_or_none(mean_collision_events),
        "mean_perception_latency_ms": _round_or_none(mean_perception_latency),
        "mean_semantic_map_latency_ms": _round_or_none(mean_semantic_latency),
        "mean_vlm_planner_timeouts": _round_or_none(mean_vlm_planner_timeouts),
        "failure_count": len(runs) - len(successes),
        "run_count": len(runs),
        "success_threshold": success_threshold,
        "max_false_positive_rate": max_false_positive_rate,
        "max_collision_rate": max_collision_rate,
        "failure_penalty_s": failure_penalty_s,
        "require_model_runtime_ready": require_model_runtime_ready,
        "distance_weight": distance_weight,
        "frontier_weight": frontier_weight,
        "recovery_weight": recovery_weight,
        "navigation_timeout_weight": navigation_timeout_weight,
        "stuck_weight": stuck_weight,
        "perception_latency_weight": perception_latency_weight,
        "semantic_latency_weight": semantic_latency_weight,
        "vlm_timeout_weight": vlm_timeout_weight,
        "collision_weight": collision_weight,
        "base_duration_s": _round_or_none(base_duration_s),
        "failure_penalty_component_s": round(failure_penalty, 3),
        "success_shortfall_penalty_s": round(success_shortfall_penalty, 3),
        "false_positive_penalty_s": round(false_positive_penalty, 3),
        "collision_penalty_s": round(collision_penalty, 3),
        "distance_penalty_s": round(distance_penalty, 3),
        "frontier_penalty_s": round(frontier_penalty, 3),
        "recovery_penalty_s": round(recovery_penalty, 3),
        "navigation_timeout_penalty_s": round(navigation_timeout_penalty, 3),
        "stuck_penalty_s": round(stuck_penalty, 3),
        "perception_latency_penalty_s": round(perception_latency_penalty, 3),
        "semantic_latency_penalty_s": round(semantic_latency_penalty, 3),
        "vlm_timeout_penalty_s": round(vlm_timeout_penalty, 3),
        "model_runtime_penalty_s": round(model_runtime_penalty, 3),
    }


def build_trial_stack(
    base_stack: dict[str, Any],
    trial_index: int,
    fixed_env: dict[str, Any],
    params: dict[str, Any],
) -> dict[str, Any]:
    base_env = base_stack.get("env") or {}
    return {
        **base_stack,
        "id": f"{base_stack['id']}_policy_{trial_index:03d}",
        "label": f"{base_stack.get('label', base_stack['id'])} policy trial {trial_index:03d}",
        "env": {**fixed_env, **base_env, **params},
        "policy_trial_index": trial_index,
        "policy_params": params,
    }


def sample_random_params(
    search_space: list[dict[str, Any]],
    rng: random.Random,
) -> dict[str, Any]:
    params: dict[str, Any] = {}
    for spec in search_space:
        name = str(spec["name"])
        choices = spec.get("choices")
        if choices:
            params[name] = rng.choice(list(choices))
            continue
        kind = spec.get("type", "float")
        if kind == "int":
            params[name] = rng.randint(int(spec["low"]), int(spec["high"]))
        elif kind == "bool":
            params[name] = bool(rng.getrandbits(1))
        else:
            value = rng.uniform(float(spec["low"]), float(spec["high"]))
            params[name] = round(value, int(spec.get("round", 3)))
    return params


def suggest_optuna_params(search_space: list[dict[str, Any]], trial) -> dict[str, Any]:
    params: dict[str, Any] = {}
    for spec in search_space:
        name = str(spec["name"])
        choices = spec.get("choices")
        if choices:
            params[name] = trial.suggest_categorical(name, list(choices))
            continue
        kind = spec.get("type", "float")
        if kind == "int":
            params[name] = trial.suggest_int(name, int(spec["low"]), int(spec["high"]))
        elif kind == "bool":
            params[name] = trial.suggest_categorical(name, [False, True])
        else:
            params[name] = round(
                trial.suggest_float(name, float(spec["low"]), float(spec["high"])),
                int(spec.get("round", 3)),
            )
    return params


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Optimize Jackal exploration/navigation policy parameters over benchmark tasks."
    )
    parser.add_argument("--tasks", type=Path, default=EXPERIMENT_ROOT / "tasks.yaml")
    parser.add_argument("--stacks", type=Path, default=EXPERIMENT_ROOT / "stacks.yaml")
    parser.add_argument("--task", action="append", help="Task id to run. May be repeated.")
    parser.add_argument("--base-stack", default="yolo_gemma_e2b_kg_slam")
    parser.add_argument(
        "--runtime-profile",
        default="gazebo",
        choices=["simulation", "gazebo"],
        help="Use gazebo for live ROS/Gazebo optimization or simulation for fast smoke tests.",
    )
    parser.add_argument(
        "--benchmark-speed",
        default="fast-wallclock",
        choices=["scientific", "fast-wallclock", "smoke"],
        help=(
            "fast-wallclock reuses warmed models without changing mission policy; "
            "scientific keeps the requested stack untouched; smoke shortens missions."
        ),
    )
    parser.add_argument("--method", choices=["random", "optuna"], default="random")
    parser.add_argument("--trials", type=int, default=8)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--seed", type=int, default=20260515)
    parser.add_argument("--success-threshold", type=float, default=0.9)
    parser.add_argument("--max-false-positive-rate", type=float, default=0.0)
    parser.add_argument("--failure-penalty-s", type=float, default=600.0)
    parser.add_argument(
        "--distance-weight",
        type=float,
        default=0.5,
        help="Seconds added to the objective per meter traveled.",
    )
    parser.add_argument(
        "--frontier-weight",
        type=float,
        default=2.0,
        help="Seconds added to the objective per considered frontier.",
    )
    parser.add_argument(
        "--recovery-weight",
        type=float,
        default=20.0,
        help="Seconds added to the objective per navigation recovery event.",
    )
    parser.add_argument(
        "--navigation-timeout-weight",
        type=float,
        default=15.0,
        help="Seconds added to the objective per navigation timeout event.",
    )
    parser.add_argument(
        "--stuck-weight",
        type=float,
        default=25.0,
        help="Seconds added to the objective per stuck/unreachable event.",
    )
    parser.add_argument(
        "--perception-latency-weight",
        type=float,
        default=0.002,
        help="Seconds added per millisecond of mean perception latency.",
    )
    parser.add_argument(
        "--semantic-latency-weight",
        type=float,
        default=0.001,
        help="Seconds added per millisecond of mean semantic-map VLM latency.",
    )
    parser.add_argument(
        "--vlm-timeout-weight",
        type=float,
        default=45.0,
        help="Seconds added per VLM planner timeout/busy/error event.",
    )
    parser.add_argument(
        "--collision-weight",
        type=float,
        default=300.0,
        help="Seconds added when a run has contact/collision events.",
    )
    parser.add_argument("--max-collision-rate", type=float, default=0.0)
    parser.add_argument(
        "--require-model-runtime-ready",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Penalize and mark trials ineligible if an enabled model is unavailable.",
    )
    parser.add_argument(
        "--run-timeout-s",
        type=float,
        default=None,
        help="Optional wall-clock timeout for each task/repeat run.",
    )
    parser.add_argument("--search-space", type=Path)
    parser.add_argument(
        "--study-name",
        help="Persistent Optuna study name. Defaults to the output directory name.",
    )
    parser.add_argument(
        "--study-storage",
        help=(
            "Optuna storage URL. Defaults to sqlite:///<output-dir>/optuna_study.db "
            "for resumable local runs."
        ),
    )
    parser.add_argument(
        "--load-if-exists",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Resume the named study when the storage already exists.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=EXPERIMENT_ROOT / "reports" / "policy_optimization_latest",
    )
    return parser.parse_args()


def _load_search_space(path: Path | None) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if path is None:
        return list(DEFAULT_SEARCH_SPACE), {}
    with path.open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle) or {}
    if isinstance(payload, list):
        return payload, {}
    return list(payload.get("parameters", DEFAULT_SEARCH_SPACE)), dict(payload.get("fixed_env", {}))


def _select_by_id(
    items: list[dict[str, Any]],
    ids: list[str] | None,
    label: str,
) -> list[dict[str, Any]]:
    if not ids:
        return items
    wanted = set(ids)
    selected = [item for item in items if item.get("id") in wanted]
    missing = wanted - {str(item.get("id")) for item in selected}
    if missing:
        raise SystemExit(f"Unknown {label} id(s): {', '.join(sorted(missing))}")
    return selected


def _find_one(items: list[dict[str, Any]], item_id: str, label: str) -> dict[str, Any]:
    for item in items:
        if item.get("id") == item_id:
            return item
    raise SystemExit(f"Unknown {label} id: {item_id}")


def _write_best_config(output_dir: Path, best: dict[str, Any]) -> None:
    env = {**best["fixed_env"], **best["params"]}
    config_path = Path(best.get("artifacts", {}).get("config", ""))
    if config_path.exists():
        try:
            payload = json.loads(config_path.read_text(encoding="utf-8"))
            config_env = payload.get("env")
            if isinstance(config_env, dict):
                env = dict(config_env)
        except (OSError, json.JSONDecodeError):
            pass
    (output_dir / "best_config.json").write_text(json.dumps(env, indent=2), encoding="utf-8")
    lines = []
    for key, value in sorted(env.items()):
        if value is None:
            lines.append(f"unset {key}")
        else:
            lines.append(f"export {key}={shlex.quote(str(value))}")
    (output_dir / "best_config.env").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _print_trial_result(result: dict[str, Any]) -> None:
    objective = result["objective"]
    print(
        "trial={trial} score_s={score} success={success} mean_success_s={mean} runs={runs}".format(
            trial=result["trial_index"],
            score=objective["score_s"],
            success=objective["success_rate"],
            mean=objective["mean_success_duration_s"],
            runs=result["run_count"],
        ),
        flush=True,
    )


def _rate(runs: list[dict[str, Any]], key: str) -> float:
    return sum(1.0 for run in runs if run.get(key)) / len(runs)


def _summary_mean_values(runs: list[dict[str, Any]], key: str) -> list[float]:
    values: list[float] = []
    for run in runs:
        summary = run.get(key)
        if not isinstance(summary, dict):
            continue
        value = summary.get("mean")
        if value is None:
            continue
        try:
            values.append(float(value))
        except (TypeError, ValueError):
            continue
    return values


def _vlm_planner_timeout_counts(runs: list[dict[str, Any]]) -> list[float]:
    bad_statuses = {"timeout", "busy", "error", "failed", "unavailable"}
    values: list[float] = []
    for run in runs:
        counts = run.get("vlm_planner_status_counts")
        if not isinstance(counts, dict):
            values.append(0.0)
            continue
        total = 0.0
        for status, count in counts.items():
            if str(status).lower() in bad_statuses:
                try:
                    total += float(count)
                except (TypeError, ValueError):
                    continue
        values.append(total)
    return values


def _collision_event_counts(runs: list[dict[str, Any]]) -> list[float]:
    names = {
        "collision",
        "collisions",
        "collision_event",
        "collision_events",
        "contact",
        "contacts",
        "contact_event",
        "contact_events",
        "gazebo_contact",
        "gazebo_contacts",
    }
    values: list[float] = []
    for run in runs:
        explicit = 0.0
        for key in ("collision_events", "contact_events"):
            try:
                explicit += float(run.get(key, 0.0) or 0.0)
            except (TypeError, ValueError):
                pass
        event_counts = run.get("event_counts")
        if isinstance(event_counts, dict):
            for name, count in event_counts.items():
                normalized = str(name).lower()
                if normalized in names or "collision" in normalized or "contact" in normalized:
                    try:
                        explicit += float(count)
                    except (TypeError, ValueError):
                        continue
        values.append(explicit)
    return values


def _model_runtime_ready(runs: list[dict[str, Any]]) -> bool:
    for run in runs:
        status = run.get("perception_status")
        if not isinstance(status, dict):
            continue
        for key in ("yolo", "embedding", "gemma4"):
            component = status.get(key)
            if not isinstance(component, dict):
                continue
            if component.get("enabled") and not component.get("available"):
                return False
    return True


def _optuna_storage_url(storage: str | os.PathLike[str] | None, output_dir: Path) -> str:
    if not storage:
        return f"sqlite:///{(output_dir / 'optuna_study.db').resolve()}"
    storage_text = os.fspath(storage)
    if "://" in storage_text:
        return storage_text
    return f"sqlite:///{Path(storage_text).expanduser().resolve()}"


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _numeric_run_values(
    runs: list[dict[str, Any]],
    key: str,
    *,
    default: float | None = None,
) -> list[float]:
    values: list[float] = []
    for run in runs:
        value = run.get(key, default)
        if value is None:
            continue
        try:
            values.append(float(value))
        except (TypeError, ValueError):
            continue
    return values


def _round_or_none(value: float | None) -> float | None:
    return round(value, 3) if value is not None else None


if __name__ == "__main__":
    asyncio.run(main())
