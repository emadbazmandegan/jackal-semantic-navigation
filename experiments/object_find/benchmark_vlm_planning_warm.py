from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml
from benchmark_vlm_planning_isolated import find_latest_events, load_snapshot

from jackal_kg_agent.external_models import Gemma4Verifier, _planner_max_new_tokens
from jackal_kg_agent.models import Frontier


def main() -> None:
    args = parse_args()
    input_path = Path(args.input) if args.input else find_latest_events()
    snapshot = load_snapshot(input_path)
    output_dir = Path(args.output_dir) if args.output_dir else default_output_dir()
    output_dir.mkdir(parents=True, exist_ok=True)

    config = yaml.safe_load(Path(args.perception_config).read_text(encoding="utf-8"))
    gemma_config = dict(config.get("engines", {}).get("gemma4", {}))
    gemma_config["model"] = args.model or gemma_config.get("model", "gemma-4-E2B")
    if args.hf_model_id:
        gemma_config["hf_model_id"] = args.hf_model_id
    if args.max_new_tokens is not None:
        gemma_config["max_new_tokens"] = args.max_new_tokens

    os.environ.setdefault("HF_HOME", str(Path.cwd() / ".cache" / "huggingface"))
    os.environ.setdefault("TRANSFORMERS_CACHE", os.environ["HF_HOME"])

    verifier = Gemma4Verifier(
        model=str(gemma_config.get("model", "gemma-4-E2B")),
        hf_model_id=gemma_config.get("hf_model_id"),
        device=gemma_config.get("device"),
        max_new_tokens=int(gemma_config.get("max_new_tokens", 192)),
        torch_dtype=str(gemma_config.get("torch_dtype", "auto")),
        quantization=gemma_config.get("quantization"),
    )

    frame_ref = snapshot.get("frame_ref")
    if not frame_ref:
        raise SystemExit(f"No saved camera frame found next to {input_path}.")

    frontiers = snapshot["frontiers"][: args.max_frontiers]
    summaries = frontier_summaries(frontiers)
    robot_pose = snapshot["robot_pose"]
    target_text = snapshot["target_text"]

    load_start = time.perf_counter()
    verifier.load()
    load_latency_ms = elapsed_ms(load_start)

    warmup_start = time.perf_counter()
    warmup_output = verifier.plan_frontier(
        query=target_text,
        robot_pose=robot_pose,
        frontiers=summaries,
        image_ref=frame_ref,
    )
    warmup_latency_ms = elapsed_ms(warmup_start)

    runs: list[dict[str, Any]] = []
    for index in range(args.repeats):
        start = time.perf_counter()
        output = verifier.plan_frontier(
            query=target_text,
            robot_pose=robot_pose,
            frontiers=summaries,
            image_ref=frame_ref,
        )
        runs.append(
            {
                "index": index,
                "latency_ms": elapsed_ms(start),
                "status": output.get("status"),
                "frontier_id": output.get("frontier_id"),
                "confidence": output.get("confidence"),
                "reason": output.get("reason"),
                "semantic_labels": output.get("semantic_labels"),
                "model": output.get("model"),
                "raw_response_tail": str(output.get("raw_response", ""))[-1200:],
            }
        )

    latencies = [run["latency_ms"] for run in runs]
    summary = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "benchmark": "warm_gemma_frontier_planning",
        "input_events": str(input_path),
        "frame_ref": str(frame_ref),
        "target_text": target_text,
        "frontier_count": len(snapshot["frontiers"]),
        "bench_frontier_count": len(summaries),
        "model": verifier.model_id,
        "device": verifier.device,
        "torch_dtype": verifier.torch_dtype,
        "quantization": verifier.quantization,
        "max_new_tokens_config": verifier.max_new_tokens,
        "planner_max_new_tokens_effective": _planner_max_new_tokens(verifier.max_new_tokens),
        "load_latency_ms": load_latency_ms,
        "warmup_generation_latency_ms": warmup_latency_ms,
        "warmup_output": compact_output(warmup_output),
        "runs": runs,
        "latency_ms": summarize_latencies(latencies),
        "input_preview": {
            "robot_pose": robot_pose.model_dump(mode="json"),
            "frontiers": summaries,
        },
    }

    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (output_dir / "summary.md").write_text(render_markdown(summary), encoding="utf-8")
    print(json.dumps(summary, indent=2))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", help="Path to a saved events.jsonl file.")
    parser.add_argument("--output-dir", help="Directory for benchmark outputs.")
    parser.add_argument("--perception-config", default="configs/perception.default.yaml")
    parser.add_argument("--model", default=None)
    parser.add_argument("--hf-model-id", default=None)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--max-frontiers", type=int, default=3)
    parser.add_argument("--max-new-tokens", type=int, default=None)
    return parser.parse_args()


def default_output_dir() -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return Path("experiments/object_find/reports") / f"vlm_planning_warm_{stamp}"


def frontier_summaries(frontiers: list[Frontier]) -> list[dict[str, Any]]:
    return [
        {
            "frontier_id": frontier.id,
            "x": round(frontier.pose_map.x, 2),
            "y": round(frontier.pose_map.y, 2),
            "yaw": round(frontier.pose_map.yaw, 2),
            "information_gain": round(frontier.information_gain, 3),
            "place_id": frontier.place_id,
            "frontier_type": frontier.frontier_type,
            "path_cost": frontier.path_cost,
            "nav2_reachable": frontier.nav2_reachable,
            "safety_risk": round(frontier.safety_risk, 3),
            "semantic_novelty": round(frontier.semantic_novelty, 3),
            "kg_relevance": round(frontier.kg_relevance, 3),
            "viewpoint_quality": frontier.viewpoint_quality,
            "score_breakdown": frontier.score_breakdown,
        }
        for frontier in frontiers
    ]


def elapsed_ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 3)


def summarize_latencies(latencies: list[float]) -> dict[str, float | None]:
    if not latencies:
        return {"count": 0, "mean": None, "median": None, "min": None, "max": None}
    return {
        "count": len(latencies),
        "mean": round(statistics.mean(latencies), 3),
        "median": round(statistics.median(latencies), 3),
        "min": round(min(latencies), 3),
        "max": round(max(latencies), 3),
    }


def compact_output(output: dict[str, Any]) -> dict[str, Any]:
    return {
        "status": output.get("status"),
        "frontier_id": output.get("frontier_id"),
        "confidence": output.get("confidence"),
        "semantic_novelty": output.get("semantic_novelty"),
        "kg_relevance": output.get("kg_relevance"),
        "semantic_labels": output.get("semantic_labels"),
        "reason": output.get("reason"),
        "model": output.get("model"),
        "raw_response_tail": str(output.get("raw_response", ""))[-1200:],
    }


def render_markdown(summary: dict[str, Any]) -> str:
    latency = summary["latency_ms"]
    lines = [
        "# Warm VLM Frontier Planning Benchmark",
        "",
        f"- Created at: `{summary['created_at']}`",
        f"- Model: `{summary['model']}`",
        f"- Input events: `{summary['input_events']}`",
        f"- Frame: `{summary['frame_ref']}`",
        f"- Target: `{summary['target_text']}`",
        f"- Frontier candidates given to VLM: `{summary['bench_frontier_count']}`",
        f"- Model load latency: `{summary['load_latency_ms']} ms`",
        f"- First generation warmup latency: `{summary['warmup_generation_latency_ms']} ms`",
        "",
        "## Warm Planning Calls",
        "",
        f"- Count: `{latency['count']}`",
        f"- Mean: `{latency['mean']} ms`",
        f"- Median: `{latency['median']} ms`",
        f"- Min: `{latency['min']} ms`",
        f"- Max: `{latency['max']} ms`",
        "",
        "## Runs",
        "",
    ]
    for run in summary["runs"]:
        lines.append(
            f"- Run `{run['index']}`: `{run['latency_ms']} ms`, "
            f"status=`{run['status']}`, frontier=`{run['frontier_id']}`, "
            f"confidence=`{run['confidence']}`"
        )
    lines.extend(
        [
            "",
            "## Warmup Output",
            "",
            "```json",
            json.dumps(summary["warmup_output"], indent=2),
            "```",
        ]
    )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
