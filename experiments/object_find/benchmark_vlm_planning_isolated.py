from __future__ import annotations

import argparse
import asyncio
import json
import os
import threading
import time
from datetime import datetime, timezone
from multiprocessing import Process, Queue
from pathlib import Path
from typing import Any

import yaml

from jackal_kg_agent.audio import PiperTTSService
from jackal_kg_agent.events import EventBus
from jackal_kg_agent.kg_memory import InMemoryKnowledgeGraph
from jackal_kg_agent.mission_manager import MissionManager, MissionRuntime
from jackal_kg_agent.models import Frontier, Pose, RobotState
from jackal_kg_agent.perception import LocalHybridPerceptionEngine
from jackal_kg_agent.planner import FrontierPlanner


class SnapshotRobot:
    def __init__(self, pose: Pose) -> None:
        self._state = RobotState(robot_id="isolated_benchmark_robot", pose=pose)

    def state(self) -> RobotState:
        return self._state


class BlockingVlmPlanner:
    def __init__(self, *, sleep_s: float, chosen_frontier_id: str) -> None:
        self.sleep_s = sleep_s
        self.chosen_frontier_id = chosen_frontier_id
        self.calls = 0
        self.active = 0
        self.max_active = 0
        self.inputs: list[dict[str, Any]] = []
        self._lock = threading.Lock()

    def plan_next_frontier(
        self,
        *,
        query: str,
        robot_pose: Pose,
        frontiers: list[Frontier],
    ) -> dict[str, Any]:
        with self._lock:
            self.calls += 1
            self.active += 1
            self.max_active = max(self.max_active, self.active)
            self.inputs.append(
                {
                    "query": query,
                    "robot_pose": robot_pose.model_dump(mode="json"),
                    "frontier_ids": [frontier.id for frontier in frontiers],
                }
            )
        try:
            time.sleep(self.sleep_s)
            return {
                "status": "ok",
                "frontier_id": self.chosen_frontier_id,
                "confidence": 0.91,
                "reason": "Synthetic slow VLM plan over a real saved frontier snapshot.",
                "semantic_novelty": 0.65,
                "kg_relevance": 0.35,
                "semantic_labels": {
                    "places": ["aisle", "warehouse"],
                    "objects": [],
                    "landmarks": ["shelf row"],
                    "hazards": [],
                },
                "model": "blocking_vlm_planner_benchmark",
            }
        finally:
            with self._lock:
                self.active -= 1


async def main() -> None:
    args = parse_args()
    snapshot = load_snapshot(Path(args.input) if args.input else find_latest_events())
    output_dir = Path(args.output_dir) if args.output_dir else default_output_dir()
    output_dir.mkdir(parents=True, exist_ok=True)

    single_flight = await run_single_flight_benchmark(
        snapshot=snapshot,
        concurrency=args.concurrency,
        planner_sleep_s=args.planner_sleep_s,
        timeout_s=args.timeout_s,
    )
    real_gemma = None
    if args.real_gemma:
        real_gemma = run_real_gemma_probe(
            snapshot=snapshot,
            timeout_s=args.gemma_timeout_s,
            config_path=Path(args.perception_config),
        )

    summary = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "input_events": str(snapshot["events_path"]),
        "frame_ref": str(snapshot.get("frame_ref")) if snapshot.get("frame_ref") else None,
        "target_text": snapshot["target_text"],
        "frontier_count": len(snapshot["frontiers"]),
        "single_flight": single_flight,
        "real_gemma_probe": real_gemma,
        "recommendation": {
            "policy": "single_flight_with_heuristic_fallback",
            "reason": (
                "VLM planning is too slow for the navigation control loop. Keep Nav2/frontier/KG "
                "heuristics moving the robot, allow only one Gemma planning call per mission "
                "snapshot, and apply VLM advice only when it returns before it becomes stale."
            ),
        },
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (output_dir / "summary.md").write_text(render_markdown(summary), encoding="utf-8")
    print(json.dumps(summary, indent=2))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", help="Path to a saved events.jsonl file.")
    parser.add_argument("--output-dir", help="Directory for summary.json and summary.md.")
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--planner-sleep-s", type=float, default=0.5)
    parser.add_argument("--timeout-s", type=float, default=0.05)
    parser.add_argument("--real-gemma", action="store_true")
    parser.add_argument("--gemma-timeout-s", type=float, default=20.0)
    parser.add_argument(
        "--perception-config",
        default="configs/perception.default.yaml",
        help="Perception config to use for the optional real Gemma probe.",
    )
    return parser.parse_args()


def find_latest_events() -> Path:
    candidates = sorted(
        Path("experiments/object_find/reports").glob("**/events.jsonl"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    if not candidates:
        raise SystemExit("No saved events.jsonl files found under experiments/object_find/reports.")
    return candidates[0]


def default_output_dir() -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return Path("experiments/object_find/reports") / f"vlm_planning_isolated_{stamp}"


def load_snapshot(events_path: Path) -> dict[str, Any]:
    mission_target = "red backpack"
    robot_pose = Pose(x=0.0, y=0.0)
    frontier_payloads: list[dict[str, Any]] = []
    planner_input: dict[str, Any] | None = None

    with events_path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            event = json.loads(line)
            if event.get("type") == "mission_state" and event.get("target"):
                mission_target = str(event["target"])
            if event.get("type") == "robot_state" and event.get("pose"):
                robot_pose = Pose.model_validate(event["pose"])
            if event.get("type") == "frontier_candidates" and event.get("frontiers"):
                frontier_payloads = list(event["frontiers"])
            if (
                event.get("type") == "vlm_debug"
                and event.get("operation") == "planner"
                and event.get("input")
            ):
                planner_input = dict(event["input"])
                break

    if planner_input:
        mission_target = str(planner_input.get("target_text") or mission_target)
        if planner_input.get("robot_pose"):
            robot_pose = Pose.model_validate(planner_input["robot_pose"])
        frontier_payloads = list(planner_input.get("frontiers") or frontier_payloads)
    if not frontier_payloads:
        raise SystemExit(f"No frontier snapshot found in {events_path}.")

    frontiers = [_frontier_from_payload(payload) for payload in frontier_payloads]
    frame_ref = _find_frame_ref(events_path.parent)
    return {
        "events_path": events_path,
        "target_text": mission_target,
        "robot_pose": robot_pose,
        "frontiers": frontiers,
        "frame_ref": frame_ref,
    }


async def run_single_flight_benchmark(
    *,
    snapshot: dict[str, Any],
    concurrency: int,
    planner_sleep_s: float,
    timeout_s: float,
) -> dict[str, Any]:
    kg = InMemoryKnowledgeGraph()
    event_bus = EventBus()
    chosen = max(snapshot["frontiers"], key=lambda frontier: frontier.information_gain)
    perception = BlockingVlmPlanner(sleep_s=planner_sleep_s, chosen_frontier_id=chosen.id)
    runtime = MissionRuntime(
        kg=kg,
        robot=SnapshotRobot(snapshot["robot_pose"]),
        planner=FrontierPlanner(kg),
        perception=perception,
        tts=PiperTTSService(Path(".tmp") / "vlm_planning_benchmark_tts"),
        event_bus=event_bus,
    )
    manager = MissionManager(runtime)
    target_text = snapshot["target_text"]
    frontiers = snapshot["frontiers"]
    heuristic = frontiers[0]

    old_env = {
        "JACKAL_VLM_PLANNING_ENABLED": os.getenv("JACKAL_VLM_PLANNING_ENABLED"),
        "JACKAL_VLM_PLANNING_TIMEOUT_S": os.getenv("JACKAL_VLM_PLANNING_TIMEOUT_S"),
        "JACKAL_VLM_PLANNING_MAX_FRONTIERS": os.getenv("JACKAL_VLM_PLANNING_MAX_FRONTIERS"),
        "JACKAL_VLM_PLANNING_BUSY_NOTICE_INTERVAL_S": os.getenv(
            "JACKAL_VLM_PLANNING_BUSY_NOTICE_INTERVAL_S"
        ),
    }
    os.environ["JACKAL_VLM_PLANNING_ENABLED"] = "1"
    os.environ["JACKAL_VLM_PLANNING_TIMEOUT_S"] = str(timeout_s)
    os.environ["JACKAL_VLM_PLANNING_MAX_FRONTIERS"] = str(min(8, len(frontiers)))
    os.environ["JACKAL_VLM_PLANNING_BUSY_NOTICE_INTERVAL_S"] = "999"
    try:
        start = time.perf_counter()
        initial_results = await asyncio.gather(
            *[
                manager._apply_vlm_planning_advice(
                    mission_id="isolated_vlm_planning",
                    target_text=target_text,
                    frontier=heuristic,
                    frontiers=frontiers,
                )
                for _ in range(concurrency)
            ]
        )
        initial_latency_ms = (time.perf_counter() - start) * 1000
        await asyncio.sleep(planner_sleep_s + 0.05)
        consume_start = time.perf_counter()
        final_result = await manager._apply_vlm_planning_advice(
            mission_id="isolated_vlm_planning",
            target_text=target_text,
            frontier=heuristic,
            frontiers=frontiers,
        )
        consume_latency_ms = (time.perf_counter() - consume_start) * 1000
    finally:
        for key, value in old_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value

    advice_events = [
        event for event in event_bus.history if event.get("type") == "vlm_planner_advice"
    ]
    return {
        "concurrency": concurrency,
        "planner_sleep_s": planner_sleep_s,
        "timeout_s": timeout_s,
        "actual_planner_calls": perception.calls,
        "max_concurrent_planner_calls": perception.max_active,
        "initial_latency_ms": round(initial_latency_ms, 3),
        "consume_completed_advice_latency_ms": round(consume_latency_ms, 3),
        "initial_result_frontier_ids": [
            result.id if result else None for result in initial_results
        ],
        "final_result_frontier_id": final_result.id if final_result else None,
        "advice_statuses": [event.get("advice", {}).get("status") for event in advice_events],
        "single_flight_enforced": perception.calls == 1 and perception.max_active == 1,
    }


def run_real_gemma_probe(
    *,
    snapshot: dict[str, Any],
    timeout_s: float,
    config_path: Path,
) -> dict[str, Any]:
    output: Queue = Queue()
    process = Process(
        target=_real_gemma_worker,
        args=(
            output,
            snapshot["target_text"],
            snapshot["robot_pose"].model_dump(mode="json"),
            [frontier.model_dump(mode="json") for frontier in snapshot["frontiers"]],
            str(snapshot.get("frame_ref") or ""),
            str(config_path),
        ),
    )
    start = time.perf_counter()
    process.start()
    process.join(timeout_s)
    latency_ms = (time.perf_counter() - start) * 1000
    if process.is_alive():
        process.terminate()
        process.join(5)
        return {
            "status": "timeout",
            "timeout_s": timeout_s,
            "latency_ms": round(latency_ms, 3),
            "reason": "Real Gemma planner did not finish inside the isolated benchmark budget.",
        }
    if not output.empty():
        result = output.get()
    else:
        result = {"status": "error", "reason": f"Worker exited with code {process.exitcode}."}
    result["latency_ms"] = round(latency_ms, 3)
    return result


def _real_gemma_worker(
    output: Queue,
    target_text: str,
    robot_pose_payload: dict[str, Any],
    frontier_payloads: list[dict[str, Any]],
    frame_ref: str,
    config_path: str,
) -> None:
    try:
        _ensure_writable_hf_cache()
        config = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
        frame_bytes = Path(frame_ref).read_bytes() if frame_ref else None
        engine = LocalHybridPerceptionEngine(
            data_dir=Path(".tmp") / "real_gemma_planning_probe",
            config=config,
            frame_provider=(lambda: frame_bytes),
        )
        result = engine.plan_next_frontier(
            query=target_text,
            robot_pose=Pose.model_validate(robot_pose_payload),
            frontiers=[Frontier.model_validate(payload) for payload in frontier_payloads],
        )
        output.put({"status": "completed", "planner_output": result})
    except Exception as exc:
        output.put({"status": "error", "reason": str(exc)})


def _ensure_writable_hf_cache() -> None:
    hf_home = Path(os.getenv("HF_HOME", Path.cwd() / ".cache" / "huggingface"))
    hf_home.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HOME", str(hf_home))
    os.environ.setdefault("TRANSFORMERS_CACHE", str(hf_home))


def _frontier_from_payload(payload: dict[str, Any]) -> Frontier:
    normalized = dict(payload)
    if "frontier_id" in normalized and "id" not in normalized:
        normalized["id"] = normalized.pop("frontier_id")
    if "pose_map" not in normalized:
        normalized["pose_map"] = {
            "x": normalized.get("x", 0.0),
            "y": normalized.get("y", 0.0),
            "z": 0.0,
            "yaw": normalized.get("yaw", 0.0),
        }
    normalized.setdefault("information_gain", 0.0)
    normalized.setdefault("status", "open")
    return Frontier.model_validate(normalized)


def _find_frame_ref(data_dir: Path) -> Path | None:
    frames = sorted((data_dir / "perception" / "frames").glob("*.jpg"))
    return frames[-1] if frames else None


def render_markdown(summary: dict[str, Any]) -> str:
    single = summary["single_flight"]
    real = summary.get("real_gemma_probe")
    lines = [
        "# Isolated VLM Planning Benchmark",
        "",
        f"- Created at: `{summary['created_at']}`",
        f"- Input events: `{summary['input_events']}`",
        f"- Frame ref: `{summary.get('frame_ref')}`",
        f"- Target: `{summary['target_text']}`",
        f"- Frontier count: `{summary['frontier_count']}`",
        "",
        "## Single-Flight Result",
        "",
        f"- Concurrent requests: `{single['concurrency']}`",
        f"- Actual planner calls: `{single['actual_planner_calls']}`",
        f"- Max concurrent planner calls: `{single['max_concurrent_planner_calls']}`",
        f"- Initial fallback latency: `{single['initial_latency_ms']} ms`",
        f"- Completed-advice consume latency: `{single['consume_completed_advice_latency_ms']} ms`",
        f"- Single-flight enforced: `{single['single_flight_enforced']}`",
        f"- Advice statuses: `{single['advice_statuses']}`",
        "",
        "## Interpretation",
        "",
        (
            "The robot should not wait for Gemma planning inside the navigation control loop. "
            "It should keep moving with the geometric/KG frontier heuristic while one VLM "
            "planner request is in flight, then apply the VLM result only if it returns in time "
            "and still matches the current frontier snapshot."
        ),
    ]
    if real is not None:
        lines.extend(["", "## Real Gemma Probe", "", f"```json\n{json.dumps(real, indent=2)}\n```"])
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    asyncio.run(main())
