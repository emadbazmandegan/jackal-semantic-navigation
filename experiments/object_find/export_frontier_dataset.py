from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any


def main() -> None:
    args = parse_args()
    rows: list[dict[str, Any]] = []
    for report_dir in args.report_dir:
        rows.extend(export_report_frontiers(report_dir))
    if not rows:
        raise SystemExit("No frontier rows found.")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows_path = args.output_dir / "frontiers.jsonl"
    with rows_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    summary = summarize_rows(rows)
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (args.output_dir / "README.md").write_text(render_readme(summary), encoding="utf-8")
    print(json.dumps(summary, indent=2))


def export_report_frontiers(report_dir: Path) -> list[dict[str, Any]]:
    runs_path = report_dir / "runs.jsonl"
    if not runs_path.exists():
        raise SystemExit(f"Missing runs.jsonl: {runs_path}")
    rows: list[dict[str, Any]] = []
    with runs_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            run = json.loads(line)
            rows.extend(export_run_frontiers(run, report_dir=report_dir))
    return rows


def export_run_frontiers(
    run: dict[str, Any], *, report_dir: Path | None = None
) -> list[dict[str, Any]]:
    events_path = _events_path(run, report_dir)
    if events_path is None or not events_path.exists():
        return []
    events = _load_jsonl(events_path)
    selected_order = _selected_frontier_order(events)
    visited = _visited_frontiers(events)
    rows: list[dict[str, Any]] = []
    for event_index, event in enumerate(events):
        if event.get("type") != "frontier_candidates":
            continue
        for frontier in event.get("frontiers", []) or []:
            if not isinstance(frontier, dict):
                continue
            frontier_id = frontier.get("id")
            metadata = (
                frontier.get("metadata") if isinstance(frontier.get("metadata"), dict) else {}
            )
            score_breakdown = frontier.get("score_breakdown")
            if not isinstance(score_breakdown, dict):
                score_breakdown = {}
            rows.append(
                {
                    "source_report_dir": str(report_dir) if report_dir else None,
                    "events_path": str(events_path),
                    "event_index": event_index,
                    "task_id": run.get("task_id"),
                    "stack_id": run.get("stack_id"),
                    "runtime_profile": run.get("runtime_profile"),
                    "mission_id": run.get("mission_id"),
                    "target_text": run.get("target_text"),
                    "run_result": run.get("result"),
                    "run_success": bool(run.get("success")),
                    "run_duration_s": run.get("duration_s"),
                    "run_distance_m": run.get("distance_traveled_m"),
                    "frontier_id": frontier_id,
                    "frontier_type": frontier.get("frontier_type"),
                    "information_gain": frontier.get("information_gain"),
                    "path_cost": frontier.get("path_cost"),
                    "nav2_reachable": frontier.get("nav2_reachable"),
                    "safety_risk": frontier.get("safety_risk"),
                    "semantic_novelty": frontier.get("semantic_novelty"),
                    "kg_relevance": frontier.get("kg_relevance"),
                    "viewpoint_quality": frontier.get("viewpoint_quality"),
                    "last_score": frontier.get("last_score"),
                    "cluster_size_cells": frontier.get("cluster_size_cells"),
                    "place_id": frontier.get("place_id"),
                    "selected": frontier_id in selected_order,
                    "selection_rank": selected_order.get(frontier_id),
                    "visited": frontier_id in visited,
                    "selected_in_successful_run": bool(run.get("success"))
                    and frontier_id in selected_order,
                    "path_cost_source": metadata.get("path_cost_source"),
                    "safety_risk_source": metadata.get("safety_risk_source"),
                    "source": metadata.get("source"),
                    "score_terms": score_breakdown,
                }
            )
    return rows


def summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    stack_counts = Counter(str(row.get("stack_id")) for row in rows)
    type_counts = Counter(str(row.get("frontier_type")) for row in rows)
    source_counts = Counter(str(row.get("path_cost_source")) for row in rows)
    selected = [row for row in rows if row.get("selected")]
    successful_selected = [row for row in rows if row.get("selected_in_successful_run")]
    return {
        "row_count": len(rows),
        "mission_count": len({row.get("mission_id") for row in rows}),
        "stack_counts": dict(sorted(stack_counts.items())),
        "frontier_type_counts": dict(sorted(type_counts.items())),
        "path_cost_source_counts": dict(sorted(source_counts.items())),
        "selected_count": len(selected),
        "visited_count": sum(1 for row in rows if row.get("visited")),
        "selected_in_successful_run_count": len(successful_selected),
        "mean_selected_path_cost": _mean(
            [float(row["path_cost"]) for row in selected if row.get("path_cost") is not None]
        ),
        "mean_selected_safety_risk": _mean(
            [float(row["safety_risk"]) for row in selected if row.get("safety_risk") is not None]
        ),
        "note": (
            "Rows are offline learning/evaluation artifacts. They must not be fed back into "
            "the live planner as scenario ground truth during benchmark runs."
        ),
    }


def render_readme(summary: dict[str, Any]) -> str:
    return (
        "# Frontier Dataset Export\n\n"
        "This directory contains offline frontier-level rows extracted from benchmark event logs.\n"
        "Use it for analysis, imitation learning, or future RL/ranking experiments. Do not feed\n"
        "ground-truth run outcomes into the live planner during reported benchmarks.\n\n"
        f"- Rows: `{summary['row_count']}`\n"
        f"- Missions: `{summary['mission_count']}`\n"
        f"- Selected frontiers: `{summary['selected_count']}`\n"
        f"- Visited frontiers: `{summary['visited_count']}`\n"
        f"- Frontier types: `{summary['frontier_type_counts']}`\n"
        f"- Path-cost sources: `{summary['path_cost_source_counts']}`\n"
    )


def _selected_frontier_order(events: list[dict[str, Any]]) -> dict[str, int]:
    order: dict[str, int] = {}
    for event in events:
        if event.get("type") != "planner_decision":
            continue
        if event.get("action") != "navigate_to_frontier":
            continue
        if not isinstance(event.get("score_breakdown"), dict):
            continue
        frontier_id = event.get("frontier_id")
        if frontier_id and frontier_id not in order:
            order[str(frontier_id)] = len(order) + 1
    return order


def _visited_frontiers(events: list[dict[str, Any]]) -> set[str]:
    visited: set[str] = set()
    for event in events:
        if event.get("type") in {"candidate_detections", "active_scan"} and event.get(
            "frontier_id"
        ):
            visited.add(str(event["frontier_id"]))
        if (
            event.get("type") == "planner_decision"
            and event.get("action") == "scan_near_frontier"
            and event.get("frontier_id")
        ):
            visited.add(str(event["frontier_id"]))
    return visited


def _events_path(run: dict[str, Any], report_dir: Path | None) -> Path | None:
    raw = (run.get("artifacts") or {}).get("events")
    if not raw:
        return None
    path = Path(str(raw))
    if path.exists():
        return path
    if report_dir is not None:
        candidate = report_dir / path
        if candidate.exists():
            return candidate
    return path


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _mean(values: list[float]) -> float | None:
    if not values:
        return None
    return round(sum(values) / len(values), 4)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export per-frontier offline learning rows from benchmark reports."
    )
    parser.add_argument("report_dir", nargs="+", type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    return parser.parse_args()


if __name__ == "__main__":
    main()
