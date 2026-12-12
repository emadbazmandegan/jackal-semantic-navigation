from __future__ import annotations

from collections import Counter
from datetime import datetime
from math import sqrt
from typing import Any

PRIMARY_OBJECTIVE = (
    "Minimize time_to_goal and search_effort while preserving high success "
    "and low false-positive rate."
)


def summarize_mission(
    mission: dict[str, Any],
    events: list[dict[str, Any]],
    *,
    task: dict[str, Any] | None = None,
    stack: dict[str, Any] | None = None,
) -> dict[str, Any]:
    event_counts = Counter(event.get("type", "unknown") for event in events)
    planner_events = [event for event in events if event.get("type") == "planner_decision"]
    frontier_selection_events = [
        event
        for event in planner_events
        if event.get("action") == "reject_frontier_distance_limit"
        or (
            event.get("action") == "navigate_to_frontier"
            and isinstance(event.get("score_breakdown"), dict)
        )
    ]
    detection_events = [event for event in events if event.get("type") == "candidate_detections"]
    verification_events = [event for event in events if event.get("type") == "candidate_verified"]
    frontier_candidate_events = [
        event for event in events if event.get("type") == "frontier_candidates"
    ]
    vlm_planner_events = [event for event in events if event.get("type") == "vlm_planner_advice"]
    semantic_map_events = [event for event in events if event.get("type") == "semantic_map_update"]
    semantic_map_trigger_events = [
        event for event in events if event.get("type") == "semantic_map_trigger_result"
    ]
    semantic_observation_events = [
        event
        for event in events
        if event.get("type") == "kg_update"
        and any(
            "SemanticObservation" in node.get("labels", [])
            for node in event.get("nodes", [])
            if isinstance(node, dict)
        )
    ]
    navigation_counts = _navigation_robustness_counts(planner_events)
    target_found = next((event for event in events if event.get("type") == "target_found"), None)
    robot_states = _mission_robot_states(events, mission_id=str(mission.get("id", "")))
    active_scan_durations = [
        float(event["duration_s"])
        for event in events
        if event.get("type") == "active_scan" and event.get("duration_s") is not None
    ]
    latencies = [
        float(event["latency_ms"])
        for event in events
        if event.get("type") == "perception_latency" and event.get("latency_ms") is not None
    ]
    found_object_id = mission.get("found_object_id")
    expected_object_id = (task or {}).get("expected_object_id")
    expected_result = (task or {}).get("expected_result") or "found"
    false_positive = bool(
        (expected_result == "not_found" and found_object_id)
        or (found_object_id and expected_object_id and found_object_id != expected_object_id)
    )
    false_negative = bool(expected_result == "found" and not found_object_id and expected_object_id)
    success = (
        mission.get("result") == "found" and expected_result == "found" and not false_positive
    ) or (mission.get("result") == "not_found" and expected_result == "not_found")

    return {
        "task_id": (task or {}).get("id"),
        "stack_id": (stack or {}).get("id"),
        "mission_id": mission["id"],
        "target_text": mission["target_text"],
        "expected_result": expected_result,
        "result": mission.get("result"),
        "success": success,
        "false_positive": false_positive,
        "false_negative": false_negative,
        "expected_object_id": expected_object_id,
        "found_object_id": found_object_id,
        "duration_s": _duration_seconds(mission.get("started_at"), mission.get("ended_at")),
        "distance_traveled_m": _path_distance(robot_states),
        "event_count": len(events),
        "event_counts": dict(event_counts),
        "frontiers_considered": len(frontier_selection_events),
        "frontiers_visited": _unique_frontier_count(detection_events),
        "frontier_candidate_events": len(frontier_candidate_events),
        "frontier_candidate_count_total": sum(
            int(event.get("count", 0)) for event in frontier_candidate_events
        ),
        "active_scan_time_s": round(sum(active_scan_durations), 3),
        "candidate_events": len(detection_events),
        "candidate_count_total": sum(int(event.get("count", 0)) for event in detection_events),
        "candidate_source_counts": _candidate_source_counts(detection_events),
        "verified_events": len(verification_events),
        "verified_source_counts": _verified_source_counts(verification_events),
        "semantic_observation_events": len(semantic_observation_events),
        "semantic_map_events": len(semantic_map_events),
        "semantic_map_status_counts": _event_status_counts(semantic_map_events),
        "semantic_map_trigger_events": len(semantic_map_trigger_events),
        "semantic_map_trigger_status_counts": _semantic_trigger_status_counts(
            semantic_map_trigger_events
        ),
        "semantic_scene_ir_events": sum(
            1
            for event in semantic_map_events
            if event.get("status") == "ok" and isinstance(event.get("scene_ir"), dict)
        ),
        "semantic_map_latency_ms": _latency_summary(semantic_map_events),
        "navigation_recovery_events": navigation_counts["recovery"],
        "navigation_timeout_events": navigation_counts["timeout"],
        "stuck_or_unreachable_events": navigation_counts["stuck_or_unreachable"],
        "vlm_planner_events": len(vlm_planner_events),
        "vlm_planner_status_counts": _vlm_planner_status_counts(vlm_planner_events),
        "planner_score_terms": _planner_score_terms(planner_events),
        "selected_frontier_metrics": _selected_frontier_metrics(planner_events),
        "frontier_evidence": _frontier_evidence(frontier_candidate_events, planner_events),
        "target_found_event": target_found,
        "perception_latency_ms": {
            "count": len(latencies),
            "mean": round(sum(latencies) / len(latencies), 3) if latencies else None,
            "max": round(max(latencies), 3) if latencies else None,
        },
    }


def summarize_runs(runs: list[dict[str, Any]]) -> dict[str, Any]:
    by_stack: dict[str, list[dict[str, Any]]] = {}
    for run in runs:
        by_stack.setdefault(str(run.get("stack_id")), []).append(run)
    stack_summaries = {
        stack_id: _summarize_stack(items) for stack_id, items in sorted(by_stack.items())
    }
    return {
        "objective": PRIMARY_OBJECTIVE,
        "run_count": len(runs),
        "stacks": stack_summaries,
        "rankings": {
            "success_constrained_efficiency": _rank_success_constrained_efficiency(stack_summaries),
            "pareto_front": _pareto_front(stack_summaries),
        },
    }


def render_markdown_report(summary: dict[str, Any]) -> str:
    lines = [
        "# Object-Find Benchmark Summary",
        "",
        f"Objective: {summary.get('objective', PRIMARY_OBJECTIVE)}",
        "",
        f"Run count: {summary.get('run_count', 0)}",
        "",
        "## Stack Results",
        "",
        "| Stack | Ready | n | Success | 95% CI | FP | FN | Mean time s | Mean distance m | Mean frontiers | Efficiency |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for stack_id, values in summary.get("stacks", {}).items():
        ci = values.get("success_rate_ci95") or [None, None]
        lines.append(
            "| "
            + " | ".join(
                [
                    str(stack_id),
                    "yes" if values.get("model_runtime_ready", True) else "no",
                    str(values.get("n")),
                    _fmt(values.get("success_rate")),
                    f"{_fmt(ci[0])}-{_fmt(ci[1])}",
                    _fmt(values.get("false_positive_rate")),
                    _fmt(values.get("false_negative_rate")),
                    _fmt(values.get("mean_duration_s")),
                    _fmt(values.get("mean_distance_traveled_m")),
                    _fmt(values.get("mean_frontiers_considered")),
                    _fmt(values.get("efficiency_score")),
                ]
            )
            + " |"
        )

    lines.extend(["", "## Rankings", ""])
    rankings = summary.get("rankings", {})
    efficiency = rankings.get("success_constrained_efficiency", [])
    if efficiency:
        lines.append("Success-constrained efficiency ranking:")
        for index, item in enumerate(efficiency, start=1):
            lines.append(
                f"{index}. `{item['stack_id']}` score={_fmt(item.get('efficiency_score'))} "
                f"success={_fmt(item.get('success_rate'))}"
            )
    else:
        lines.append("Success-constrained efficiency ranking: no eligible stacks yet.")

    pareto = rankings.get("pareto_front", [])
    lines.append("")
    if pareto:
        lines.append("Pareto front:")
        for item in pareto:
            lines.append(
                f"- `{item['stack_id']}` success={_fmt(item.get('success_rate'))}, "
                f"time={_fmt(item.get('mean_duration_s'))}, "
                f"distance={_fmt(item.get('mean_distance_traveled_m'))}, "
                f"fp={_fmt(item.get('false_positive_rate'))}"
            )
    else:
        lines.append("Pareto front: no successful stacks yet.")

    lines.extend(
        [
            "",
            "## Perception Proposal Sources",
            "",
            "| Stack | Candidate sources | Verified sources | Mean candidates | Mean latency ms |",
            "|---|---|---|---:|---:|",
        ]
    )
    for stack_id, values in summary.get("stacks", {}).items():
        lines.append(
            "| "
            + " | ".join(
                [
                    str(stack_id),
                    _fmt_counter(values.get("candidate_source_counts")),
                    _fmt_counter(values.get("verified_source_counts")),
                    _fmt(values.get("mean_candidate_count")),
                    _fmt(values.get("mean_perception_latency_ms")),
                ]
            )
            + " |"
        )

    lines.extend(
        [
            "",
            "## Semantic Frontier Evidence",
            "",
            "| Stack | Mean candidates | Nav2 reachable | Path-cost sources | Frontier types | Semantic obs | KG frontier edges |",
            "|---|---:|---:|---|---|---:|---:|",
        ]
    )
    for stack_id, values in summary.get("stacks", {}).items():
        lines.append(
            "| "
            + " | ".join(
                [
                    str(stack_id),
                    _fmt(values.get("mean_frontier_candidate_count")),
                    _fmt(values.get("mean_frontier_nav2_reachable_rate")),
                    _fmt_counter(values.get("frontier_path_cost_source_counts")),
                    _fmt_counter(values.get("frontier_type_counts")),
                    _fmt(values.get("mean_semantic_observation_events")),
                    _fmt(values.get("frontier_decision_edge_count")),
                ]
            )
            + " |"
        )

    lines.extend(
        [
            "",
            "## VLM Planner",
            "",
            "| Stack | Mean calls | Status counts |",
            "|---|---:|---|",
        ]
    )
    for stack_id, values in summary.get("stacks", {}).items():
        lines.append(
            "| "
            + " | ".join(
                [
                    str(stack_id),
                    _fmt(values.get("mean_vlm_planner_events")),
                    _fmt_counter(values.get("vlm_planner_status_counts")),
                ]
            )
            + " |"
        )

    lines.extend(
        [
            "",
            "## Navigation Robustness",
            "",
            "| Stack | Mean recoveries | Mean timeouts | Mean stuck/unreachable |",
            "|---|---:|---:|---:|",
        ]
    )
    for stack_id, values in summary.get("stacks", {}).items():
        lines.append(
            "| "
            + " | ".join(
                [
                    str(stack_id),
                    _fmt(values.get("mean_navigation_recovery_events")),
                    _fmt(values.get("mean_navigation_timeout_events")),
                    _fmt(values.get("mean_stuck_or_unreachable_events")),
                ]
            )
            + " |"
        )

    lines.extend(
        [
            "",
            "## Semantic Map Scene IR",
            "",
            "| Stack | Mean updates | Mean scene IR | Status counts | Trigger statuses | Mean latency ms |",
            "|---|---:|---:|---|---|---:|",
        ]
    )
    for stack_id, values in summary.get("stacks", {}).items():
        lines.append(
            "| "
            + " | ".join(
                [
                    str(stack_id),
                    _fmt(values.get("mean_semantic_map_events")),
                    _fmt(values.get("mean_semantic_scene_ir_events")),
                    _fmt_counter(values.get("semantic_map_status_counts")),
                    _fmt_counter(values.get("semantic_map_trigger_status_counts")),
                    _fmt(values.get("mean_semantic_map_latency_ms")),
                ]
            )
            + " |"
        )

    lines.extend(
        [
            "",
            "## Interpretation Guardrails",
            "",
            "- Treat single-repeat results as smoke tests, not evidence.",
            "- Compare stacks on identical tasks, seeds, spawn points, and distractor layouts.",
            "- Do not discard crashes, timeouts, or no-detection runs.",
            "- Keep simulation, Gazebo, and real-robot results separate.",
        ]
    )
    return "\n".join(lines) + "\n"


def _summarize_stack(items: list[dict[str, Any]]) -> dict[str, Any]:
    successes = [1.0 if item.get("success") else 0.0 for item in items]
    false_positives = [1.0 if item.get("false_positive") else 0.0 for item in items]
    false_negatives = [1.0 if item.get("false_negative") else 0.0 for item in items]
    durations = [float(item["duration_s"]) for item in items if item.get("duration_s") is not None]
    distances = [
        float(item["distance_traveled_m"])
        for item in items
        if item.get("distance_traveled_m") is not None
    ]
    frontiers = [float(item.get("frontiers_considered", 0)) for item in items]
    frontier_candidates = [float(item.get("frontier_candidate_count_total", 0)) for item in items]
    selected_path_costs = [
        float(item["selected_frontier_metrics"]["mean_path_cost"])
        for item in items
        if item.get("selected_frontier_metrics", {}).get("mean_path_cost") is not None
    ]
    selected_safety_risks = [
        float(item["selected_frontier_metrics"]["mean_safety_risk"])
        for item in items
        if item.get("selected_frontier_metrics", {}).get("mean_safety_risk") is not None
    ]
    nav2_reachable_rates = [
        float(item["frontier_evidence"]["nav2_reachable_rate"])
        for item in items
        if item.get("frontier_evidence", {}).get("nav2_reachable_rate") is not None
    ]
    frontier_path_sources: Counter[str] = Counter()
    frontier_types: Counter[str] = Counter()
    kg_edge_types: Counter[str] = Counter()
    for item in items:
        frontier_path_sources.update(
            item.get("frontier_evidence", {}).get("path_cost_source_counts") or {}
        )
        frontier_types.update(item.get("frontier_evidence", {}).get("candidate_type_counts") or {})
        kg_edge_types.update(item.get("kg", {}).get("edge_type_counts") or {})
    semantic_observations = [float(item.get("semantic_observation_events", 0)) for item in items]
    semantic_map_events = [float(item.get("semantic_map_events", 0)) for item in items]
    semantic_scene_ir_events = [float(item.get("semantic_scene_ir_events", 0)) for item in items]
    semantic_map_statuses: Counter[str] = Counter()
    semantic_map_trigger_statuses: Counter[str] = Counter()
    semantic_map_latency_means = [
        float(item["semantic_map_latency_ms"]["mean"])
        for item in items
        if item.get("semantic_map_latency_ms", {}).get("mean") is not None
    ]
    for item in items:
        semantic_map_statuses.update(item.get("semantic_map_status_counts") or {})
        semantic_map_trigger_statuses.update(item.get("semantic_map_trigger_status_counts") or {})
    navigation_recoveries = [float(item.get("navigation_recovery_events", 0)) for item in items]
    navigation_timeouts = [float(item.get("navigation_timeout_events", 0)) for item in items]
    stuck_or_unreachable = [float(item.get("stuck_or_unreachable_events", 0)) for item in items]
    vlm_planner_events = [float(item.get("vlm_planner_events", 0)) for item in items]
    vlm_planner_statuses: Counter[str] = Counter()
    for item in items:
        vlm_planner_statuses.update(item.get("vlm_planner_status_counts") or {})
    candidate_sources: Counter[str] = Counter()
    verified_sources: Counter[str] = Counter()
    for item in items:
        candidate_sources.update(item.get("candidate_source_counts") or {})
        verified_sources.update(item.get("verified_source_counts") or {})
    candidate_counts = [float(item.get("candidate_count_total", 0)) for item in items]
    active_scan_times = [float(item.get("active_scan_time_s", 0.0)) for item in items]
    kg_nodes = [float(item.get("kg", {}).get("node_count", 0)) for item in items]
    kg_edges = [float(item.get("kg", {}).get("edge_count", 0)) for item in items]
    latency_means = [
        float(item["perception_latency_ms"]["mean"])
        for item in items
        if item.get("perception_latency_ms", {}).get("mean") is not None
    ]
    success_rate = _mean(successes)
    fp_rate = _mean(false_positives)
    mean_duration = _mean(durations)
    mean_distance = _mean(distances)
    mean_frontiers = _mean(frontiers)
    return {
        "n": len(items),
        "model_runtime_ready": _model_runtime_ready(items),
        "success_rate": success_rate,
        "success_rate_ci95": _wilson_interval(sum(successes), len(successes)),
        "false_positive_rate": fp_rate,
        "false_negative_rate": _mean(false_negatives),
        "mean_duration_s": mean_duration,
        "median_duration_s": _median(durations),
        "p95_duration_s": _percentile(durations, 0.95),
        "mean_distance_traveled_m": mean_distance,
        "median_distance_traveled_m": _median(distances),
        "p95_distance_traveled_m": _percentile(distances, 0.95),
        "mean_frontiers_considered": mean_frontiers,
        "mean_frontier_candidate_count": _mean(frontier_candidates),
        "mean_frontier_nav2_reachable_rate": _mean(nav2_reachable_rates),
        "frontier_path_cost_source_counts": dict(sorted(frontier_path_sources.items())),
        "frontier_type_counts": dict(sorted(frontier_types.items())),
        "mean_selected_frontier_path_cost": _mean(selected_path_costs),
        "mean_selected_frontier_safety_risk": _mean(selected_safety_risks),
        "mean_semantic_observation_events": _mean(semantic_observations),
        "mean_semantic_map_events": _mean(semantic_map_events),
        "mean_semantic_scene_ir_events": _mean(semantic_scene_ir_events),
        "semantic_map_status_counts": dict(sorted(semantic_map_statuses.items())),
        "semantic_map_trigger_status_counts": dict(sorted(semantic_map_trigger_statuses.items())),
        "mean_semantic_map_latency_ms": _mean(semantic_map_latency_means),
        "mean_navigation_recovery_events": _mean(navigation_recoveries),
        "mean_navigation_timeout_events": _mean(navigation_timeouts),
        "mean_stuck_or_unreachable_events": _mean(stuck_or_unreachable),
        "mean_vlm_planner_events": _mean(vlm_planner_events),
        "vlm_planner_status_counts": dict(sorted(vlm_planner_statuses.items())),
        "candidate_source_counts": dict(sorted(candidate_sources.items())),
        "verified_source_counts": dict(sorted(verified_sources.items())),
        "mean_active_scan_time_s": _mean(active_scan_times),
        "mean_candidate_count": _mean(candidate_counts),
        "mean_perception_latency_ms": _mean(latency_means),
        "mean_kg_nodes": _mean(kg_nodes),
        "mean_kg_edges": _mean(kg_edges),
        "kg_edge_type_counts": dict(sorted(kg_edge_types.items())),
        "frontier_decision_edge_count": _frontier_decision_edge_count(kg_edge_types),
        "efficiency_score": _efficiency_score(
            success_rate=success_rate,
            false_positive_rate=fp_rate,
            mean_duration_s=mean_duration,
            mean_distance_m=mean_distance,
            mean_frontiers=mean_frontiers,
        ),
    }


def _duration_seconds(started_at: str | None, ended_at: str | None) -> float | None:
    if not started_at or not ended_at:
        return None
    try:
        start = datetime.fromisoformat(started_at.replace("Z", "+00:00"))
        end = datetime.fromisoformat(ended_at.replace("Z", "+00:00"))
    except ValueError:
        return None
    return round((end - start).total_seconds(), 3)


def _path_distance(robot_states: list[dict[str, Any]]) -> float | None:
    if len(robot_states) < 2:
        return None
    total = 0.0
    previous = robot_states[0].get("pose")
    for state in robot_states[1:]:
        pose = state.get("pose")
        if not isinstance(previous, dict) or not isinstance(pose, dict):
            previous = pose
            continue
        total += (
            (float(pose.get("x", 0.0)) - float(previous.get("x", 0.0))) ** 2
            + (float(pose.get("y", 0.0)) - float(previous.get("y", 0.0))) ** 2
        ) ** 0.5
        previous = pose
    return round(total, 3)


def _mission_robot_states(
    events: list[dict[str, Any]],
    *,
    mission_id: str,
) -> list[dict[str, Any]]:
    start_index: int | None = None
    for index, event in enumerate(events):
        if event.get("type") != "mission_state":
            continue
        if mission_id and event.get("mission_id") != mission_id:
            continue
        start_index = index
        break
    relevant_events = events[start_index + 1 :] if start_index is not None else events
    return [event for event in relevant_events if event.get("type") == "robot_state"]


def _planner_score_terms(planner_events: list[dict[str, Any]]) -> dict[str, float | None]:
    terms: dict[str, list[float]] = {}
    for event in planner_events:
        breakdown = event.get("score_breakdown")
        if not isinstance(breakdown, dict):
            continue
        for key, value in breakdown.items():
            try:
                terms.setdefault(str(key), []).append(float(value))
            except (TypeError, ValueError):
                continue
    return {key: _mean(values) for key, values in sorted(terms.items())}


def _selected_frontier_metrics(planner_events: list[dict[str, Any]]) -> dict[str, float | None]:
    selected = [
        event
        for event in planner_events
        if event.get("action") == "navigate_to_frontier" and event.get("score_breakdown")
    ]
    return {
        "mean_path_cost": _mean(_numeric_event_values(selected, "path_cost")),
        "mean_safety_risk": _mean(_numeric_event_values(selected, "safety_risk")),
        "mean_semantic_novelty": _mean(_numeric_event_values(selected, "semantic_novelty")),
        "mean_kg_relevance": _mean(_numeric_event_values(selected, "kg_relevance")),
        "mean_viewpoint_quality": _mean(_numeric_event_values(selected, "viewpoint_quality")),
    }


def _frontier_evidence(
    frontier_candidate_events: list[dict[str, Any]],
    planner_events: list[dict[str, Any]],
) -> dict[str, Any]:
    candidate_types: Counter[str] = Counter()
    path_sources: Counter[str] = Counter()
    reachable_total = 0
    reachable_yes = 0
    for event in frontier_candidate_events:
        for frontier in event.get("frontiers", []) or []:
            if not isinstance(frontier, dict):
                continue
            candidate_types[str(frontier.get("frontier_type") or "unknown")] += 1
            metadata = (
                frontier.get("metadata") if isinstance(frontier.get("metadata"), dict) else {}
            )
            source = metadata.get("path_cost_source")
            if source:
                path_sources[str(source)] += 1
            if frontier.get("nav2_reachable") is not None:
                reachable_total += 1
                if bool(frontier.get("nav2_reachable")):
                    reachable_yes += 1

    selected_events = [
        event
        for event in planner_events
        if event.get("action") == "navigate_to_frontier"
        and isinstance(event.get("score_breakdown"), dict)
    ]
    return {
        "candidate_type_counts": dict(sorted(candidate_types.items())),
        "path_cost_source_counts": dict(sorted(path_sources.items())),
        "nav2_reachable_count": reachable_yes,
        "nav2_reachable_total": reachable_total,
        "nav2_reachable_rate": (
            round(reachable_yes / reachable_total, 4) if reachable_total else None
        ),
        "selected_count": len(selected_events),
        "selected_with_path_cost_count": sum(
            1 for event in selected_events if event.get("path_cost") is not None
        ),
        "selected_nav2_reachable_count": sum(
            1 for event in selected_events if event.get("nav2_reachable") is True
        ),
    }


def _vlm_planner_status_counts(events: list[dict[str, Any]]) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for event in events:
        advice = event.get("advice")
        status = "unknown"
        if isinstance(advice, dict):
            status = str(advice.get("status") or "unknown")
        counts[status] += 1
    return dict(sorted(counts.items()))


def _candidate_source_counts(events: list[dict[str, Any]]) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for event in events:
        for candidate in event.get("candidates", []) or []:
            if not isinstance(candidate, dict):
                continue
            counts[_proposal_source(candidate.get("model"))] += 1
    return dict(sorted(counts.items()))


def _verified_source_counts(events: list[dict[str, Any]]) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for event in events:
        candidate = event.get("candidate")
        if not isinstance(candidate, dict):
            continue
        counts[_proposal_source(candidate.get("model"))] += 1
    return dict(sorted(counts.items()))


def _proposal_source(model: Any) -> str:
    text = str(model or "unknown").lower()
    if text.startswith("nanoowl"):
        return "nanoowl"
    if text.startswith("yolo"):
        return "yolo"
    if text.startswith("color_blob"):
        return "color_blob"
    if text.startswith("full_frame"):
        return "full_frame"
    if "nanoowl" in text:
        return "nanoowl"
    if "yolo" in text:
        return "yolo"
    if "siglip" in text or "clip" in text:
        return "embedding"
    return text or "unknown"


def _event_status_counts(events: list[dict[str, Any]]) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for event in events:
        counts[str(event.get("status") or "unknown")] += 1
    return dict(sorted(counts.items()))


def _semantic_trigger_status_counts(events: list[dict[str, Any]]) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for event in events:
        result = event.get("result")
        if isinstance(result, dict):
            counts[str(result.get("status") or "unknown")] += 1
        else:
            counts["unknown"] += 1
    return dict(sorted(counts.items()))


def _navigation_robustness_counts(planner_events: list[dict[str, Any]]) -> dict[str, int]:
    recovery_actions = {
        "navigate_to_frontier_recovery",
        "accept_recovery_near_frontier",
        "sensor_recovery_frontiers",
    }
    timeout_actions = {
        "navigation_attempt_timeout",
        "navigation_skipped_deadline",
    }
    stuck_or_unreachable_actions = {
        "navigation_attempt_timeout",
        "navigation_skipped_deadline",
        "reject_frontier_nav2_unreachable",
        "unreachable",
        "sensor_recovery_frontiers",
    }
    recovery = 0
    timeout = 0
    stuck_or_unreachable = 0
    for event in planner_events:
        action = str(event.get("action") or "")
        if action in recovery_actions:
            recovery += 1
        if action in timeout_actions:
            timeout += 1
        if action in stuck_or_unreachable_actions or "stuck" in action:
            stuck_or_unreachable += 1
    return {
        "recovery": recovery,
        "timeout": timeout,
        "stuck_or_unreachable": stuck_or_unreachable,
    }


def _latency_summary(events: list[dict[str, Any]]) -> dict[str, float | int | None]:
    latencies = [
        float(event["latency_ms"]) for event in events if event.get("latency_ms") is not None
    ]
    return {
        "count": len(latencies),
        "mean": round(sum(latencies) / len(latencies), 3) if latencies else None,
        "max": round(max(latencies), 3) if latencies else None,
    }


def _numeric_event_values(events: list[dict[str, Any]], key: str) -> list[float]:
    values = []
    for event in events:
        try:
            value = event.get(key)
            if value is None:
                continue
            values.append(float(value))
        except (TypeError, ValueError):
            continue
    return values


def _unique_frontier_count(events: list[dict[str, Any]]) -> int:
    return len({event.get("frontier_id") for event in events if event.get("frontier_id")})


def _mean(values: list[float]) -> float | None:
    if not values:
        return None
    return round(sum(values) / len(values), 4)


def _median(values: list[float]) -> float | None:
    if not values:
        return None
    sorted_values = sorted(values)
    midpoint = len(sorted_values) // 2
    if len(sorted_values) % 2:
        return round(sorted_values[midpoint], 4)
    return round((sorted_values[midpoint - 1] + sorted_values[midpoint]) / 2.0, 4)


def _percentile(values: list[float], quantile: float) -> float | None:
    if not values:
        return None
    sorted_values = sorted(values)
    if len(sorted_values) == 1:
        return round(sorted_values[0], 4)
    rank = max(0.0, min(1.0, quantile)) * (len(sorted_values) - 1)
    lower = int(rank)
    upper = min(lower + 1, len(sorted_values) - 1)
    fraction = rank - lower
    return round(sorted_values[lower] * (1.0 - fraction) + sorted_values[upper] * fraction, 4)


def _wilson_interval(successes: float, n: int, z: float = 1.96) -> list[float] | None:
    if n <= 0:
        return None
    phat = successes / n
    denominator = 1 + z * z / n
    center = (phat + z * z / (2 * n)) / denominator
    margin = z * sqrt((phat * (1 - phat) + z * z / (4 * n)) / n) / denominator
    return [round(max(0.0, center - margin), 4), round(min(1.0, center + margin), 4)]


def _efficiency_score(
    *,
    success_rate: float | None,
    false_positive_rate: float | None,
    mean_duration_s: float | None,
    mean_distance_m: float | None,
    mean_frontiers: float | None,
) -> float | None:
    if success_rate is None or mean_duration_s is None or mean_distance_m is None:
        return None
    fp_penalty = 1.0 + 5.0 * float(false_positive_rate or 0.0)
    frontier_penalty = 1.0 + 0.05 * float(mean_frontiers or 0.0)
    cost = max(0.001, mean_duration_s + 0.75 * mean_distance_m)
    return round(success_rate / (cost * fp_penalty * frontier_penalty), 6)


def _frontier_decision_edge_count(edge_type_counts: Counter[str]) -> int:
    return sum(
        int(edge_type_counts.get(edge_type, 0))
        for edge_type in (
            "CONSIDERED_FRONTIER",
            "SELECTED_FRONTIER",
            "REJECTED_FRONTIER",
            "UNREACHABLE_FRONTIER",
            "VISITED_FRONTIER",
        )
    )


def _rank_success_constrained_efficiency(
    stack_summaries: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    eligible = [
        {"stack_id": stack_id, **values}
        for stack_id, values in stack_summaries.items()
        if values.get("model_runtime_ready", True)
        and values.get("success_rate", 0.0) >= 0.8
        and values.get("false_positive_rate", 1.0) <= 0.05
        and values.get("efficiency_score") is not None
    ]
    eligible.sort(key=lambda item: float(item["efficiency_score"]), reverse=True)
    return eligible


def _model_runtime_ready(items: list[dict[str, Any]]) -> bool:
    for item in items:
        status = item.get("perception_status")
        if not isinstance(status, dict):
            continue
        for key in ("nanoowl", "yolo", "embedding", "gemma4"):
            component = status.get(key)
            if not isinstance(component, dict):
                continue
            if component.get("enabled") and not component.get("available"):
                return False
    return True


def _pareto_front(stack_summaries: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    candidates = [
        {"stack_id": stack_id, **values}
        for stack_id, values in stack_summaries.items()
        if values.get("model_runtime_ready", True)
        and values.get("success_rate") is not None
        and values.get("false_positive_rate") is not None
        and values.get("mean_duration_s") is not None
        and values.get("mean_distance_traveled_m") is not None
    ]
    front: list[dict[str, Any]] = []
    for candidate in candidates:
        if not any(_dominates(other, candidate) for other in candidates if other is not candidate):
            front.append(candidate)
    return sorted(
        front,
        key=lambda item: (
            -float(item.get("success_rate") or 0.0),
            float(item.get("mean_duration_s") or 1e9),
            float(item.get("mean_distance_traveled_m") or 1e9),
        ),
    )


def _dominates(left: dict[str, Any], right: dict[str, Any]) -> bool:
    comparisons = [
        float(left.get("success_rate") or 0.0) >= float(right.get("success_rate") or 0.0),
        float(left.get("false_positive_rate") or 1.0)
        <= float(right.get("false_positive_rate") or 1.0),
        float(left.get("mean_duration_s") or 1e9) <= float(right.get("mean_duration_s") or 1e9),
        float(left.get("mean_distance_traveled_m") or 1e9)
        <= float(right.get("mean_distance_traveled_m") or 1e9),
    ]
    strict = [
        float(left.get("success_rate") or 0.0) > float(right.get("success_rate") or 0.0),
        float(left.get("false_positive_rate") or 1.0)
        < float(right.get("false_positive_rate") or 1.0),
        float(left.get("mean_duration_s") or 1e9) < float(right.get("mean_duration_s") or 1e9),
        float(left.get("mean_distance_traveled_m") or 1e9)
        < float(right.get("mean_distance_traveled_m") or 1e9),
    ]
    return all(comparisons) and any(strict)


def _fmt(value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.4g}"
    return str(value)


def _fmt_counter(value: Any) -> str:
    if not isinstance(value, dict) or not value:
        return "-"
    return ", ".join(f"{key}:{count}" for key, count in sorted(value.items()))
