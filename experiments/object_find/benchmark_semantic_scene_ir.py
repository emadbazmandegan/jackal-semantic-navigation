from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml
from benchmark_vlm_planning_isolated import find_latest_events, load_snapshot
from benchmark_vlm_planning_warm import elapsed_ms, frontier_summaries

from jackal_kg_agent.external_models import Gemma4Verifier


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

    frame_ref = snapshot.get("frame_ref")
    if not frame_ref:
        raise SystemExit(f"No saved camera frame found next to {input_path}.")

    verifier = Gemma4Verifier(
        model=str(gemma_config.get("model", "gemma-4-E2B")),
        hf_model_id=gemma_config.get("hf_model_id"),
        device=gemma_config.get("device"),
        max_new_tokens=int(gemma_config.get("max_new_tokens", 192)),
        torch_dtype=str(gemma_config.get("torch_dtype", "auto")),
        quantization=gemma_config.get("quantization"),
    )

    frontiers = frontier_summaries(snapshot["frontiers"][: args.max_frontiers])
    map_summary = {
        "available": True,
        "source": "saved_benchmark_context",
        "coverage": "unknown",
        "unknown_space": "unknown",
        "occupied_space": "unknown",
    }
    point_cloud_summary = {"available": False, "source": "not_captured_in_events"}

    load_start = time.perf_counter()
    verifier.load()
    load_latency_ms = elapsed_ms(load_start)

    warmup_start = time.perf_counter()
    warmup_output = verifier.describe_scene(
        query=snapshot["target_text"],
        robot_pose=snapshot["robot_pose"],
        frontiers=frontiers,
        image_ref=frame_ref,
        map_summary=map_summary,
        point_cloud_summary=point_cloud_summary,
    )
    warmup_latency_ms = elapsed_ms(warmup_start)

    runs: list[dict[str, Any]] = []
    for index in range(args.repeats):
        start = time.perf_counter()
        output = verifier.describe_scene(
            query=snapshot["target_text"],
            robot_pose=snapshot["robot_pose"],
            frontiers=frontiers,
            image_ref=frame_ref,
            map_summary=map_summary,
            point_cloud_summary=point_cloud_summary,
        )
        scene_ir = output.get("scene_ir") if isinstance(output.get("scene_ir"), dict) else {}
        runs.append(
            {
                "index": index,
                "latency_ms": elapsed_ms(start),
                "status": output.get("status"),
                "confidence": output.get("confidence"),
                "place_type": scene_ir.get("place_type"),
                "object_count": len(scene_ir.get("objects") or []),
                "landmark_count": len(scene_ir.get("landmarks") or []),
                "hazard_count": len(scene_ir.get("hazards") or []),
                "target_relevance": scene_ir.get("target_relevance"),
                "summary": scene_ir.get("summary"),
                "model": output.get("model"),
                "raw_response_tail": str(output.get("raw_response", ""))[-1200:],
            }
        )

    summary = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "benchmark": "warm_gemma_semantic_scene_ir",
        "input_events": str(input_path),
        "frame_ref": str(frame_ref),
        "target_text": snapshot["target_text"],
        "frontier_count": len(snapshot["frontiers"]),
        "bench_frontier_count": len(frontiers),
        "model": verifier.model_id,
        "device": verifier.device,
        "torch_dtype": verifier.torch_dtype,
        "quantization": verifier.quantization,
        "max_new_tokens_config": verifier.max_new_tokens,
        "load_latency_ms": load_latency_ms,
        "warmup_generation_latency_ms": warmup_latency_ms,
        "warmup_output": compact_scene_output(warmup_output),
        "runs": runs,
        "status_counts": dict(
            sorted(Counter(str(run.get("status") or "unknown") for run in runs).items())
        ),
        "latency_ms": summarize_latencies([run["latency_ms"] for run in runs]),
        "input_preview": {
            "robot_pose": snapshot["robot_pose"].model_dump(mode="json"),
            "frontiers": frontiers,
            "map_summary": map_summary,
            "point_cloud_summary": point_cloud_summary,
        },
    }

    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (output_dir / "summary.md").write_text(render_markdown(summary), encoding="utf-8")
    print(json.dumps(summary, indent=2))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark local Gemma semantic scene-IR latency on a saved robot camera frame."
    )
    parser.add_argument("--input", help="Path to a saved events.jsonl file.")
    parser.add_argument("--output-dir", help="Directory for benchmark outputs.")
    parser.add_argument("--perception-config", default="configs/perception.default.yaml")
    parser.add_argument("--model", default=None)
    parser.add_argument("--hf-model-id", default=None)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--max-frontiers", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=96)
    return parser.parse_args()


def default_output_dir() -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return Path("experiments/object_find/reports") / f"semantic_scene_ir_warm_{stamp}"


def compact_scene_output(output: dict[str, Any]) -> dict[str, Any]:
    scene_ir = output.get("scene_ir") if isinstance(output.get("scene_ir"), dict) else {}
    return {
        "status": output.get("status"),
        "confidence": output.get("confidence"),
        "place_type": scene_ir.get("place_type"),
        "objects": scene_ir.get("objects"),
        "landmarks": scene_ir.get("landmarks"),
        "hazards": scene_ir.get("hazards"),
        "target_relevance": scene_ir.get("target_relevance"),
        "summary": scene_ir.get("summary"),
        "model": output.get("model"),
        "raw_response_tail": str(output.get("raw_response", ""))[-1200:],
    }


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


def render_markdown(summary: dict[str, Any]) -> str:
    latency = summary["latency_ms"]
    lines = [
        "# Warm VLM Semantic Scene-IR Benchmark",
        "",
        f"- Created at: `{summary['created_at']}`",
        f"- Model: `{summary['model']}`",
        f"- Input events: `{summary['input_events']}`",
        f"- Frame: `{summary['frame_ref']}`",
        f"- Target: `{summary['target_text']}`",
        f"- Frontier context candidates: `{summary['bench_frontier_count']}`",
        f"- Model load latency: `{summary['load_latency_ms']} ms`",
        f"- First scene-IR warmup latency: `{summary['warmup_generation_latency_ms']} ms`",
        f"- Status counts: `{summary['status_counts']}`",
        "",
        "## Warm Scene-IR Calls",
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
            f"status=`{run['status']}`, place=`{run['place_type']}`, "
            f"objects=`{run['object_count']}`, landmarks=`{run['landmark_count']}`, "
            f"hazards=`{run['hazard_count']}`"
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
