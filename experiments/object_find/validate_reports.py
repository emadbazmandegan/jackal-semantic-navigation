from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any


def main() -> None:
    args = parse_args()
    runs = _load_runs(args.report_dir)
    if not runs:
        raise SystemExit("No runs found.")

    assessments = [assess_run(run) for run in runs]
    summary = summarize_assessments(assessments)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "quality.json").write_text(
        json.dumps({"summary": summary, "runs": assessments}, indent=2),
        encoding="utf-8",
    )
    (args.output_dir / "quality.md").write_text(
        render_markdown(summary, assessments),
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))

    if args.strict and summary["invalid_runs"] > 0:
        raise SystemExit(2)


def assess_run(run: dict[str, Any]) -> dict[str, Any]:
    issues: list[str] = []
    warnings: list[str] = []
    valid_for: list[str] = []

    if not _model_runtime_ready(run):
        issues.append("enabled_model_runtime_unavailable")
    if run.get("runtime_profile") == "gazebo" and int(run.get("repeat_index", 0) or 0) > 0:
        issues.append("gazebo_repeat_without_recorded_reset")
    if run.get("expected_result") == "found" and not run.get("success"):
        issues.append("positive_task_not_found")
    if run.get("false_positive"):
        issues.append("false_positive")
    if run.get("false_negative"):
        issues.append("false_negative")
    if run.get("kg", {}).get("mission_count", 0) < 1:
        issues.append("kg_mission_missing")
    if run.get("kg", {}).get("mirror_errors"):
        issues.append("kg_mirror_errors")
    if _scenario_truth_frontiers_enabled(run):
        issues.append("scenario_truth_frontiers_enabled")
    if _vlm_planning_enabled(run):
        vlm_planner_events = _vlm_planner_event_count(run)
        if vlm_planner_events <= 0:
            warnings.append("vlm_planning_enabled_without_advice_events")
        elif _vlm_planner_all_timeout(run, vlm_planner_events):
            warnings.append("vlm_planner_all_timeout")
        elif _vlm_planner_all_failed(run, vlm_planner_events):
            warnings.append("vlm_planner_all_failed")
    if _semantic_map_enabled(run):
        semantic_map_events = _semantic_map_event_count(run)
        if semantic_map_events <= 0:
            warnings.append("semantic_map_enabled_without_events")
        elif _semantic_map_all_non_success(run, semantic_map_events):
            warnings.append("semantic_map_no_successful_scene_ir")
    edge_type_counts = run.get("kg", {}).get("edge_type_counts") or {}
    if _uses_frontier_planning(run):
        if int(run.get("frontier_candidate_count_total", 0) or 0) == 0:
            warnings.append("no_logged_frontier_candidates")
        frontier_evidence = run.get("frontier_evidence") or {}
        selected_metrics = run.get("selected_frontier_metrics") or {}
        if (
            int(frontier_evidence.get("selected_count", 0) or 0) > 0
            and selected_metrics.get("mean_path_cost") is None
        ):
            warnings.append("selected_frontier_missing_path_cost")
        if not any(
            int(edge_type_counts.get(edge_type, 0) or 0) > 0
            for edge_type in (
                "CONSIDERED_FRONTIER",
                "SELECTED_FRONTIER",
                "VISITED_FRONTIER",
                "UNREACHABLE_FRONTIER",
            )
        ):
            warnings.append("no_kg_frontier_decision_edges")
        if (
            _expects_nav2_path_cost(run)
            and int(
                (frontier_evidence.get("path_cost_source_counts") or {}).get(
                    "nav2_compute_path_to_pose",
                    0,
                )
                or 0
            )
            == 0
        ):
            warnings.append("no_nav2_path_cost_evidence")
        if _requires_geometry_frontier_evidence(run) and not _has_geometry_frontier_evidence(run):
            warnings.append("no_live_geometry_frontier_evidence")

    artifact_counts = run.get("perception_artifacts") or {}
    frame_count = int(artifact_counts.get("frame_count", 0) or 0)
    crop_count = int(artifact_counts.get("crop_count", 0) or 0)
    candidate_count = int(run.get("candidate_count_total", 0) or 0)
    if _uses_local_perception(run) and frame_count == 0 and _model_runtime_ready(run):
        warnings.append("no_saved_camera_frame_artifact")
    if run.get("expected_result") == "found" and run.get("success") and candidate_count == 0:
        issues.append("positive_success_without_candidate")
    if run.get("expected_result") == "found" and run.get("success") and crop_count == 0:
        warnings.append("positive_success_without_crop_artifact")
    if run.get("expected_result") == "not_found" and run.get("success"):
        valid_for.append("negative_control")
    if run.get("runtime_profile") == "gazebo" and run.get("success"):
        valid_for.append("gazebo_smoke")
    if (
        run.get("success")
        and _model_runtime_ready(run)
        and not _vlm_planning_insufficient_for_comparison(run)
        and run.get("stack_id")
        not in {
            "frontier_only",
            "color_blob_sanity",
            "simulation_oracle",
        }
    ):
        valid_for.append("model_comparison_candidate")
    if run.get("stack_id") == "color_blob_sanity" and run.get("success"):
        valid_for.append("camera_mission_kg_sanity")
    if run.get("stack_id") == "frontier_only" and run.get("success"):
        valid_for.append("planner_negative_baseline")
    if _semantic_map_has_success(run):
        valid_for.append("semantic_map_evidence")

    trust_level = "valid"
    if issues:
        trust_level = "invalid"
        valid_for = ["diagnostic_only"]
    elif warnings:
        trust_level = "warning"

    return {
        "trust_level": trust_level,
        "valid_for": valid_for,
        "issues": issues,
        "warnings": warnings,
        "source_report_dir": run.get("source_report_dir"),
        "task_id": run.get("task_id"),
        "stack_id": run.get("stack_id"),
        "runtime_profile": run.get("runtime_profile"),
        "repeat_index": run.get("repeat_index"),
        "expected_result": run.get("expected_result"),
        "result": run.get("result"),
        "success": run.get("success"),
        "duration_s": run.get("duration_s"),
        "distance_traveled_m": run.get("distance_traveled_m"),
        "candidate_count_total": run.get("candidate_count_total"),
        "perception_latency_ms": run.get("perception_latency_ms"),
        "perception_artifacts": artifact_counts,
        "frontier_evidence": run.get("frontier_evidence"),
        "kg_edge_type_counts": edge_type_counts,
        "vlm_planner_events": _vlm_planner_event_count(run),
        "vlm_planner_status_counts": run.get("vlm_planner_status_counts"),
        "semantic_map_events": _semantic_map_event_count(run),
        "semantic_map_status_counts": run.get("semantic_map_status_counts"),
        "semantic_scene_ir_events": run.get("semantic_scene_ir_events"),
    }


def summarize_assessments(assessments: list[dict[str, Any]]) -> dict[str, Any]:
    by_trust = Counter(item["trust_level"] for item in assessments)
    by_issue: Counter[str] = Counter()
    by_valid_for: Counter[str] = Counter()
    for item in assessments:
        by_issue.update(item["issues"])
        by_valid_for.update(item["valid_for"])
    return {
        "run_count": len(assessments),
        "valid_runs": by_trust.get("valid", 0),
        "warning_runs": by_trust.get("warning", 0),
        "invalid_runs": by_trust.get("invalid", 0),
        "issues": dict(sorted(by_issue.items())),
        "valid_for": dict(sorted(by_valid_for.items())),
    }


def render_markdown(summary: dict[str, Any], assessments: list[dict[str, Any]]) -> str:
    lines = [
        "# Object-Find Report Quality Review",
        "",
        f"Runs reviewed: {summary['run_count']}",
        f"Valid: {summary['valid_runs']}",
        f"Warnings: {summary['warning_runs']}",
        f"Invalid: {summary['invalid_runs']}",
        "",
        "## Validity Buckets",
        "",
    ]
    if summary["valid_for"]:
        for name, count in summary["valid_for"].items():
            lines.append(f"- `{name}`: {count}")
    else:
        lines.append("- None")
    lines.extend(
        [
            "",
            "## Issues",
            "",
        ]
    )
    if summary["issues"]:
        for name, count in summary["issues"].items():
            lines.append(f"- `{name}`: {count}")
    else:
        lines.append("- None")

    lines.extend(
        [
            "",
            "## Runs",
            "",
            "| Trust | Stack | Task | Result | Time s | Candidates | Issues | Warnings | Valid for |",
            "|---|---|---|---|---:|---:|---|---|---|",
        ]
    )
    for item in assessments:
        lines.append(
            "| "
            + " | ".join(
                [
                    str(item["trust_level"]),
                    str(item.get("stack_id")),
                    str(item.get("task_id")),
                    str(item.get("result")),
                    _fmt(item.get("duration_s")),
                    str(item.get("candidate_count_total")),
                    ", ".join(item.get("issues") or []) or "-",
                    ", ".join(item.get("warnings") or []) or "-",
                    ", ".join(item.get("valid_for") or []) or "-",
                ]
            )
            + " |"
        )
    lines.extend(
        [
            "",
            "## Rules",
            "",
            "- Enabled model runtimes must be available before a run is valid for model comparison.",
            "- Oracle/control stacks are not model-comparison evidence.",
            "- Gazebo repeats need explicit, recorded scenario reset evidence.",
            "- Scenario-truth frontiers must stay disabled for reportable Gazebo planner runs.",
            "- Frontier runs should log candidate frontiers, Nav2 path-cost evidence when enabled, and KG frontier decision edges.",
            "- SLAM/live-map stacks should show occupancy-grid or costmap frontier evidence; otherwise they remain diagnostics.",
            "- VLM-planning stacks should produce successful VLM advice events; missing/all-timeout/all-error VLM planner runs are warning-level diagnostics and are excluded from model-comparison buckets.",
            "- Semantic-map stacks should produce at least one successful scene-IR event before being cited as semantic-map evidence.",
            "- Positive found tasks must produce at least one candidate.",
            "- Negative controls are valid only when no target is found.",
            "- KG mission writes and mirror health are required for lifecycle evidence.",
        ]
    )
    return "\n".join(lines) + "\n"


def _load_runs(report_dirs: list[Path]) -> list[dict[str, Any]]:
    runs: list[dict[str, Any]] = []
    for report_dir in report_dirs:
        runs_path = report_dir / "runs.jsonl"
        if not runs_path.exists():
            raise SystemExit(f"Missing runs.jsonl: {runs_path}")
        with runs_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                run = json.loads(line)
                run["source_report_dir"] = str(report_dir)
                runs.append(run)
    return runs


def _model_runtime_ready(run: dict[str, Any]) -> bool:
    status = run.get("perception_status")
    if not isinstance(status, dict):
        return True
    for key in ("yolo", "color_blob", "embedding", "gemma4"):
        component = status.get(key)
        if not isinstance(component, dict):
            continue
        if component.get("enabled") and not component.get("available"):
            return False
    return True


def _uses_local_perception(run: dict[str, Any]) -> bool:
    return run.get("perception_mode") == "local" and run.get("stack_id") != "frontier_only"


def _uses_frontier_planning(run: dict[str, Any]) -> bool:
    return (
        int(run.get("frontiers_considered", 0) or 0) > 0
        or int(run.get("frontier_candidate_count_total", 0) or 0) > 0
        or bool(run.get("frontier_evidence"))
    )


def _expects_nav2_path_cost(run: dict[str, Any]) -> bool:
    env = run.get("environment") if isinstance(run.get("environment"), dict) else {}
    overrides = run.get("env_overrides") if isinstance(run.get("env_overrides"), dict) else {}
    merged = {**env, **overrides}
    return (
        run.get("runtime_profile") == "gazebo"
        and str(merged.get("JACKAL_USE_NAV2", "")).lower() in {"1", "true", "yes", "on"}
        and str(merged.get("JACKAL_NAV2_PATH_ESTIMATION_ENABLED", "1")).lower()
        not in {"0", "false", "no", "off"}
    )


def _scenario_truth_frontiers_enabled(run: dict[str, Any]) -> bool:
    if run.get("runtime_profile") != "gazebo":
        return False
    env = run.get("environment") if isinstance(run.get("environment"), dict) else {}
    overrides = run.get("env_overrides") if isinstance(run.get("env_overrides"), dict) else {}
    merged = {**env, **overrides}
    return str(merged.get("JACKAL_ALLOW_SCENARIO_TRUTH_FRONTIERS", "0")).lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


def _requires_geometry_frontier_evidence(run: dict[str, Any]) -> bool:
    if run.get("runtime_profile") != "gazebo":
        return False
    env = run.get("environment") if isinstance(run.get("environment"), dict) else {}
    overrides = run.get("env_overrides") if isinstance(run.get("env_overrides"), dict) else {}
    merged = {**env, **overrides}
    if str(merged.get("JACKAL_REQUIRE_GEOMETRIC_FRONTIER_EVIDENCE", "0")).lower() in {
        "1",
        "true",
        "yes",
        "on",
    }:
        return True
    if str(merged.get("JACKAL_MAP_SOURCE", "")).lower() in {
        "slam",
        "slam_toolbox",
        "live_slam",
        "occupancy_grid",
    }:
        return True
    return "slam" in str(run.get("stack_id", "")).lower()


def _has_geometry_frontier_evidence(run: dict[str, Any]) -> bool:
    frontier_evidence = run.get("frontier_evidence") or {}
    type_counts = frontier_evidence.get("candidate_type_counts") or {}
    return any(
        int(type_counts.get(frontier_type, 0) or 0) > 0
        for frontier_type in {"occupancy_grid_frontier", "costmap_frontier"}
    )


def _vlm_planning_enabled(run: dict[str, Any]) -> bool:
    status = run.get("perception_status")
    if not isinstance(status, dict):
        return False
    planning = status.get("vlm_planning")
    return isinstance(planning, dict) and bool(planning.get("enabled"))


def _semantic_map_enabled(run: dict[str, Any]) -> bool:
    status = run.get("perception_status")
    if not isinstance(status, dict):
        return False
    semantic_map = status.get("semantic_map")
    if isinstance(semantic_map, dict) and bool(semantic_map.get("enabled")):
        return True
    env = run.get("environment") if isinstance(run.get("environment"), dict) else {}
    overrides = run.get("env_overrides") if isinstance(run.get("env_overrides"), dict) else {}
    merged = {**env, **overrides}
    return str(merged.get("JACKAL_SEMANTIC_MAP_ENABLED", "0")).lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


def _vlm_planner_event_count(run: dict[str, Any]) -> int:
    if run.get("vlm_planner_events") is not None:
        return int(run.get("vlm_planner_events") or 0)
    event_counts = run.get("event_counts") if isinstance(run.get("event_counts"), dict) else {}
    return int(event_counts.get("vlm_planner_advice", 0) or 0)


def _semantic_map_event_count(run: dict[str, Any]) -> int:
    if run.get("semantic_map_events") is not None:
        return int(run.get("semantic_map_events") or 0)
    event_counts = run.get("event_counts") if isinstance(run.get("event_counts"), dict) else {}
    return int(event_counts.get("semantic_map_update", 0) or 0)


def _semantic_map_has_success(run: dict[str, Any]) -> bool:
    if int(run.get("semantic_scene_ir_events", 0) or 0) > 0:
        return True
    status_counts = (
        run.get("semantic_map_status_counts")
        if isinstance(run.get("semantic_map_status_counts"), dict)
        else {}
    )
    return int(status_counts.get("ok", 0) or 0) > 0


def _semantic_map_all_non_success(run: dict[str, Any], event_count: int) -> bool:
    status_counts = (
        run.get("semantic_map_status_counts")
        if isinstance(run.get("semantic_map_status_counts"), dict)
        else {}
    )
    success_count = int(status_counts.get("ok", 0) or 0)
    return event_count > 0 and success_count <= 0


def _vlm_planner_all_timeout(run: dict[str, Any], event_count: int) -> bool:
    status_counts = (
        run.get("vlm_planner_status_counts")
        if isinstance(run.get("vlm_planner_status_counts"), dict)
        else {}
    )
    return event_count > 0 and int(status_counts.get("timeout", 0) or 0) >= event_count


def _vlm_planner_all_failed(run: dict[str, Any], event_count: int) -> bool:
    status_counts = (
        run.get("vlm_planner_status_counts")
        if isinstance(run.get("vlm_planner_status_counts"), dict)
        else {}
    )
    failed_count = sum(
        int(status_counts.get(status, 0) or 0) for status in ("timeout", "error", "unavailable")
    )
    return event_count > 0 and failed_count >= event_count


def _vlm_planning_insufficient_for_comparison(run: dict[str, Any]) -> bool:
    if not _vlm_planning_enabled(run):
        return False
    event_count = _vlm_planner_event_count(run)
    return event_count <= 0 or _vlm_planner_all_failed(run, event_count)


def _fmt(value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.4g}"
    return str(value)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate object-find benchmark report quality before comparison."
    )
    parser.add_argument("report_dir", nargs="+", type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--strict", action="store_true", help="Exit nonzero if any run is invalid.")
    return parser.parse_args()


if __name__ == "__main__":
    main()
