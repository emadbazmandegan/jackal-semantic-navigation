from __future__ import annotations

import argparse
import asyncio
import json
import os
import signal
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import yaml
from metrics import render_markdown_report, summarize_mission, summarize_runs

from jackal_kg_agent.models import JoystickCommand, Pose
from jackal_kg_agent.runtime import AppRuntime

EXPERIMENT_ROOT = Path(__file__).resolve().parent


async def main() -> None:
    args = parse_args()
    if (
        args.runtime_profile == "gazebo"
        and args.repeats > 1
        and not _env_flag("JACKAL_ALLOW_UNRESET_GAZEBO_REPEATS")
    ):
        raise SystemExit(
            "Gazebo repeats require an explicit scenario reset between repeats. "
            "Set JACKAL_ALLOW_UNRESET_GAZEBO_REPEATS=1 only for debugging."
        )
    tasks = _load_yaml(args.tasks)["tasks"]
    stacks = _load_yaml(args.stacks)["stacks"]
    if args.task:
        tasks = [task for task in tasks if task["id"] in set(args.task)]
    if args.stack:
        stacks = [stack for stack in stacks if stack["id"] in set(args.stack)]
    if not tasks:
        raise SystemExit("No matching tasks.")
    if not stacks:
        raise SystemExit("No matching stacks.")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    runs_jsonl = output_dir / "runs.jsonl"
    all_runs: list[dict[str, Any]] = []
    with runs_jsonl.open("w", encoding="utf-8") as handle:
        for repeat_index in range(args.repeats):
            for stack in stacks:
                for task in tasks:
                    result = await run_one(
                        task=task,
                        stack=stack,
                        repeat_index=repeat_index,
                        runtime_profile=args.runtime_profile,
                        benchmark_speed=args.benchmark_speed,
                        data_dir=output_dir / "data" / stack["id"] / task["id"] / str(repeat_index),
                        mission_timeout_s=args.mission_timeout_s,
                    )
                    all_runs.append(result)
                    handle.write(json.dumps(result) + "\n")
                    handle.flush()

    summary = summarize_runs(all_runs)
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (output_dir / "summary.md").write_text(render_markdown_report(summary), encoding="utf-8")
    print(json.dumps(summary, indent=2))


async def run_one(
    *,
    task: dict[str, Any],
    stack: dict[str, Any],
    repeat_index: int,
    runtime_profile: str,
    benchmark_speed: str,
    data_dir: Path,
    mission_timeout_s: float | None = None,
) -> dict[str, Any]:
    environment_snapshot: dict[str, str] = {}
    perception_status: dict[str, Any] = {}
    runtime: AppRuntime | None = None
    try:
        with _experiment_env(stack, runtime_profile, benchmark_speed):
            if runtime_profile == "gazebo" and _env_flag(
                "JACKAL_EXPERIMENT_RESTART_GAZEBO_ON_RESET",
                default=False,
            ):
                _progress("restart_gazebo_begin", task=task["id"], stack=stack["id"])
                await asyncio.to_thread(_restart_gazebo_stack_for_experiment)
                _progress("restart_gazebo_done", task=task["id"], stack=stack["id"])
            runtime = AppRuntime(data_dir=data_dir)
            _progress("runtime_ready", task=task["id"], stack=stack["id"])
            if runtime_profile == "gazebo":
                _progress("startup_ready_wait_begin", task=task["id"], stack=stack["id"])
                await _ensure_gazebo_navigation_ready(runtime, phase="startup")
                _progress("startup_ready_wait_done", task=task["id"], stack=stack["id"])
                if task.get("scenario_reset") == "cross_aisle":
                    _progress("scenario_reset_begin", task=task["id"], stack=stack["id"])
                    scenario = await asyncio.to_thread(
                        runtime.gazebo.reset_object_find_scene,
                        seed=int(task.get("seed", 0)) + repeat_index,
                        target_label=_scenario_reset_target_label(task),
                        min_robot_target_distance_m=float(
                            task.get("min_robot_target_distance_m", 6.0)
                        ),
                    )
                    _progress(
                        "scenario_reset_done",
                        task=task["id"],
                        stack=stack["id"],
                        scenario_id=scenario.get("scenario_id"),
                        object_count=len(scenario.get("objects", [])),
                    )
                    task = {**task, "scenario": scenario}
                    robot_spawn_pose = Pose.model_validate(scenario["robot_spawn"]["pose"])
                    prepare_for_episode_reset = getattr(
                        runtime.robot,
                        "prepare_for_episode_reset",
                        None,
                    )
                    if prepare_for_episode_reset:
                        prepare_for_episode_reset(robot_spawn_pose)
                    elif hasattr(runtime.robot, "set_pose"):
                        runtime.robot.set_pose(robot_spawn_pose)
                    set_scenario_frontiers = getattr(runtime.robot, "set_scenario_frontiers", None)
                    if set_scenario_frontiers:
                        set_scenario_frontiers(scenario)
                    _progress("scenario_nav_ready_wait_begin", task=task["id"], stack=stack["id"])
                    await _ensure_gazebo_navigation_ready(
                        runtime,
                        phase="scenario_reset",
                        initial_pose=robot_spawn_pose,
                    )
                    _progress("scenario_nav_ready_wait_done", task=task["id"], stack=stack["id"])
                    _progress("base_motion_probe_begin", task=task["id"], stack=stack["id"])
                    await _ensure_gazebo_base_motion_ready(
                        runtime,
                        phase="scenario_reset",
                        initial_pose=robot_spawn_pose,
                    )
                    _progress("base_motion_probe_done", task=task["id"], stack=stack["id"])
                    await _reapply_initial_pose_after_reset(runtime, robot_spawn_pose)
                    if _env_flag("JACKAL_EXPERIMENT_CLEAR_EVENTS_AFTER_RESET", default=True):
                        runtime.event_bus.clear_history()
            should_set_pose = runtime_profile != "gazebo" or _env_flag(
                "JACKAL_EXPERIMENT_SET_INITIALPOSE"
            )
            if should_set_pose and task.get("spawn_pose") and hasattr(runtime.robot, "set_pose"):
                runtime.robot.set_pose(Pose.model_validate(task["spawn_pose"]))
            _progress(
                "mission_begin", task=task["id"], stack=stack["id"], target=task["target_text"]
            )
            mission = await _run_mission_with_timeout(
                runtime,
                str(task["target_text"]),
                timeout_s=mission_timeout_s,
            )
            _progress("mission_done", task=task["id"], stack=stack["id"], state=mission.state)
            environment_snapshot = _jackal_environment_snapshot()
            perception_status = (
                runtime.perception.status() if hasattr(runtime.perception, "status") else {}
            )
        report = summarize_mission(
            mission.model_dump(mode="json"),
            runtime.event_bus.history,
            task=task,
            stack=stack,
        )
        report.update(
            {
                "repeat_index": repeat_index,
                "runtime_profile": runtime_profile,
                "benchmark_speed": benchmark_speed,
                "perception_mode": stack.get("perception_mode"),
                "model_profile": stack.get("model_profile"),
                "kg_aware": bool(stack.get("kg_aware", False)),
                "env_overrides": _normalized_stack_env(stack),
                "mission_timeout_s": mission_timeout_s,
                "environment": environment_snapshot,
                "perception_status": perception_status,
            }
        )
        kg_snapshot = runtime.kg.snapshot()
        semantic_map_snapshot = runtime.semantic_map.snapshot()
        report["kg"] = {
            "node_count": len(kg_snapshot.get("nodes", [])),
            "edge_count": len(kg_snapshot.get("edges", [])),
            "mission_count": len(kg_snapshot.get("missions", [])),
            "frontier_count": len(kg_snapshot.get("frontiers", [])),
            "edge_type_counts": _edge_type_counts(kg_snapshot.get("edges", [])),
            "mirror_errors": getattr(runtime.kg, "mirror_errors", []),
        }
        perception_artifacts = _perception_artifact_counts(data_dir)
        report["perception_artifacts"] = perception_artifacts
        events_path = data_dir / "events.jsonl"
        events_path.parent.mkdir(parents=True, exist_ok=True)
        with events_path.open("w", encoding="utf-8") as handle:
            for event in runtime.event_bus.history:
                handle.write(json.dumps(event) + "\n")
        mission_path = data_dir / "mission.json"
        metadata_path = data_dir / "metadata.json"
        metrics_path = data_dir / "metrics.json"
        candidates_path = data_dir / "perception_candidates.jsonl"
        vlm_path = data_dir / "vlm_calls.jsonl"
        vlm_debug_path = data_dir / "vlm_debug.jsonl"
        kg_path = data_dir / "kg_updates.jsonl"
        kg_snapshot_path = data_dir / "kg_snapshot.json"
        semantic_map_path = data_dir / "semantic_map.json"
        robot_path = data_dir / "robot_path.csv"
        mission_path.write_text(
            json.dumps(mission.model_dump(mode="json"), indent=2),
            encoding="utf-8",
        )
        metadata_path.write_text(
            json.dumps(
                {
                    "task": task,
                    "stack": stack,
                    "repeat_index": repeat_index,
                    "runtime_profile": runtime_profile,
                    "benchmark_speed": benchmark_speed,
                    "mission_timeout_s": mission_timeout_s,
                    "environment": environment_snapshot,
                    "perception_status": perception_status,
                    "perception_artifacts": perception_artifacts,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        _write_jsonl(
            candidates_path,
            _candidate_rows(
                runtime.event_bus.history,
                mission_id=mission.id,
                task=task,
                stack=stack,
            ),
        )
        _write_jsonl(
            vlm_path,
            (
                event
                for event in runtime.event_bus.history
                if event.get("type") == "candidate_verified"
            ),
        )
        _write_jsonl(
            vlm_debug_path,
            (
                event
                for event in runtime.event_bus.history
                if event.get("type")
                in {
                    "vlm_debug",
                    "vlm_planner_advice",
                    "semantic_map_update",
                    "semantic_map_trigger_result",
                }
            ),
        )
        _write_jsonl(
            kg_path,
            (event for event in runtime.event_bus.history if event.get("type") == "kg_update"),
        )
        kg_snapshot_path.write_text(json.dumps(kg_snapshot, indent=2), encoding="utf-8")
        semantic_map_path.write_text(
            json.dumps(semantic_map_snapshot, indent=2),
            encoding="utf-8",
        )
        _write_robot_path(robot_path, runtime.event_bus.history)
        report["artifacts"] = {
            "events": str(events_path),
            "metadata": str(metadata_path),
            "mission": str(mission_path),
            "metrics": str(metrics_path),
            "perception_candidates": str(candidates_path),
            "vlm_calls": str(vlm_path),
            "vlm_debug": str(vlm_debug_path),
            "kg_updates": str(kg_path),
            "kg_snapshot": str(kg_snapshot_path),
            "semantic_map": str(semantic_map_path),
            "robot_path": str(robot_path),
        }
        metrics_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        return report
    finally:
        if runtime is not None:
            try:
                await runtime.robot.cancel_navigation()
            except Exception:
                pass
            try:
                await runtime.missions.stop_background_tasks()
            except Exception:
                pass
            try:
                await runtime.semantic_map.stop()
            except Exception:
                pass
            runtime.close()


async def _run_mission_with_timeout(
    runtime: AppRuntime,
    target_text: str,
    *,
    timeout_s: float | None,
):
    if not timeout_s or timeout_s <= 0:
        return await runtime.run_demo(target_text)

    intent = runtime.command_parser.parse(f"find my {target_text}").intent
    if intent is None:
        raise ValueError(f"Unsupported target: {target_text}")
    mission = await runtime.missions.start_find_object(
        intent,
        source="demo",
        transcript=f"find my {target_text}",
        run_background=True,
    )
    try:
        return await asyncio.wait_for(
            asyncio.shield(runtime.missions.wait(mission.id)),
            timeout=timeout_s,
        )
    except asyncio.TimeoutError:
        await runtime.event_bus.publish(
            {
                "type": "experiment_timeout",
                "mission_id": mission.id,
                "target": target_text,
                "timeout_s": timeout_s,
            }
        )
        try:
            await runtime.robot.cancel_navigation()
        except Exception:
            pass
        await runtime.missions.abort_running_missions(
            result="timeout",
            notification=f"I timed out while searching for the {target_text}.",
        )
        finished = runtime.kg.missions.get(mission.id)
        if finished is None:
            raise
        return finished


async def _ensure_gazebo_navigation_ready(
    runtime: AppRuntime,
    *,
    phase: str,
    initial_pose: Pose | None = None,
) -> bool:
    force_restart = (
        _env_flag(
            "JACKAL_EXPERIMENT_RESTART_NAVIGATION_ON_RESET",
            default=False,
        )
        and phase == "scenario_reset"
    )
    if force_restart:
        # Cross-aisle Gazebo episodes intentionally replace the scene and robot
        # pose before Nav2 is used. Waiting for the old/pre-reset Nav2 state
        # burns a full readiness timeout on every task before doing the forced
        # restart anyway, so go directly to the restart path.
        ready = False
    else:
        ready = await _wait_for_gazebo_navigation_ready(runtime, phase=phase, require=False)
    if phase == "startup" and not _env_flag(
        "JACKAL_EXPERIMENT_STARTUP_REQUIRES_NAV2",
        default=False,
    ):
        # Cross-aisle Gazebo tasks randomize the robot pose after runtime
        # creation. Restarting Nav2 here can leave a delayed lifecycle script
        # that later publishes the default initial pose over the scenario pose.
        return bool(ready)
    if ready and not force_restart:
        return True
    should_restart = force_restart or _env_flag(
        "JACKAL_EXPERIMENT_RESTART_NAVIGATION_ON_NOT_READY",
        default=True,
    )
    if should_restart:
        restart = getattr(runtime.gazebo, "restart_navigation_stack", None)
        if restart is not None:
            await asyncio.to_thread(restart, reason=f"experiment_{phase}")
            settle_s = max(
                0.0,
                float(os.getenv("JACKAL_EXPERIMENT_NAV_RESTART_SETTLE_S", "0.0")),
            )
            if settle_s > 0:
                await asyncio.sleep(settle_s)
            if initial_pose is not None:
                await _reapply_initial_pose_after_reset(runtime, initial_pose)
            return await _wait_for_gazebo_navigation_ready(runtime, phase=phase, require=True)
    if _env_flag("JACKAL_EXPERIMENT_REQUIRE_READY", default=True):
        raise RuntimeError(f"Gazebo robot/navigation did not become ready during {phase}.")
    return bool(ready)


async def _ensure_gazebo_base_motion_ready(
    runtime: AppRuntime,
    *,
    phase: str,
    initial_pose: Pose | None = None,
) -> None:
    if not _env_flag("JACKAL_EXPERIMENT_REQUIRE_BASE_MOTION_READY", default=True):
        return
    joystick = getattr(runtime.robot, "joystick", None)
    if joystick is None:
        return
    if hasattr(runtime.robot, "_pose_override_until_s"):
        runtime.robot._pose_override_until_s = 0.0
        await asyncio.sleep(float(os.getenv("JACKAL_EXPERIMENT_BASE_MOTION_POSE_SETTLE_S", "0.25")))
    start_pose = runtime.robot.state().pose
    start_odom_pose = _raw_robot_odom_pose(runtime)
    duration_s = max(0.1, float(os.getenv("JACKAL_EXPERIMENT_BASE_MOTION_PROBE_S", "1.0")))
    speed_mps = max(0.05, float(os.getenv("JACKAL_EXPERIMENT_BASE_MOTION_PROBE_MPS", "0.45")))
    min_motion_m = max(0.01, float(os.getenv("JACKAL_EXPERIMENT_BASE_MOTION_MIN_M", "0.08")))
    deadline = time.monotonic() + duration_s
    try:
        while time.monotonic() < deadline:
            await joystick(JoystickCommand(linear_x=speed_mps, angular_z=0.0, deadman=True))
            await asyncio.sleep(0.1)
    finally:
        await runtime.robot.publish_zero_velocity()
    if hasattr(runtime.robot, "_pose_override_until_s"):
        runtime.robot._pose_override_until_s = 0.0
        await asyncio.sleep(float(os.getenv("JACKAL_EXPERIMENT_BASE_MOTION_POSE_SETTLE_S", "0.25")))
    end_pose = runtime.robot.state().pose
    end_odom_pose = _raw_robot_odom_pose(runtime)
    state_moved_m = start_pose.distance_xy(end_pose)
    odom_moved_m = (
        start_odom_pose.distance_xy(end_odom_pose)
        if start_odom_pose is not None and end_odom_pose is not None
        else 0.0
    )
    moved_m = max(state_moved_m, odom_moved_m)
    await runtime.event_bus.publish(
        {
            "type": "experiment_base_motion_probe",
            "phase": phase,
            "moved_m": round(moved_m, 4),
            "state_moved_m": round(state_moved_m, 4),
            "odom_moved_m": round(odom_moved_m, 4),
            "required_m": min_motion_m,
            "start_pose": start_pose.model_dump(mode="json"),
            "end_pose": end_pose.model_dump(mode="json"),
            "start_odom_pose": start_odom_pose.model_dump(mode="json")
            if start_odom_pose is not None
            else None,
            "end_odom_pose": end_odom_pose.model_dump(mode="json")
            if end_odom_pose is not None
            else None,
        }
    )
    if initial_pose is not None:
        await _reapply_initial_pose_after_reset(runtime, initial_pose)
    if moved_m < min_motion_m:
        raise RuntimeError(
            f"Gazebo base motion probe failed during {phase}: moved {moved_m:.3f} m, "
            f"expected at least {min_motion_m:.3f} m. Platform controller is likely inactive."
        )


def _raw_robot_odom_pose(runtime: AppRuntime) -> Pose | None:
    pose = getattr(runtime.robot, "_tf_odom_base", None)
    if isinstance(pose, Pose):
        return pose.model_copy(deep=True)
    return None


async def _wait_for_gazebo_navigation_ready(
    runtime: AppRuntime, *, phase: str, require: bool | None = None
) -> bool:
    timeout_s = float(os.getenv("JACKAL_EXPERIMENT_READY_TIMEOUT_S", "45.0"))
    if phase == "startup" and not _env_flag(
        "JACKAL_EXPERIMENT_STARTUP_REQUIRES_NAV2",
        default=False,
    ):
        return await _wait_for_gazebo_startup_streams(runtime, timeout_s=timeout_s, require=require)
    else:
        wait_ready = getattr(runtime.robot, "wait_for_navigation_ready", None)
    if wait_ready is None:
        wait_ready = getattr(runtime.robot, "wait_for_navigation_ready", None)
    if wait_ready is None:
        wait_ready = getattr(runtime.robot, "wait_until_ready", None)
    if wait_ready is None:
        return True
    ready = await asyncio.to_thread(wait_ready, timeout_s)
    require_ready = _env_flag("JACKAL_EXPERIMENT_REQUIRE_READY", default=True)
    if require is not None:
        require_ready = require
    if not ready and require_ready:
        raise RuntimeError(f"Gazebo robot/navigation did not become ready during {phase}.")
    return bool(ready)


async def _wait_for_gazebo_startup_streams(
    runtime: AppRuntime,
    *,
    timeout_s: float,
    require: bool | None = None,
) -> bool:
    """Wait for Gazebo sensor streams before the scenario starts Nav2.

    The benchmark reset sequence intentionally starts Gazebo first and then
    restarts Nav2 after the randomized cross-aisle scene is applied. Waiting
    for `/map` or Nav2 actions during this early startup phase adds a full
    timeout to every repeat. Post-reset readiness remains strict through
    `wait_for_navigation_ready`; this check only proves that the simulator
    bridge is alive enough to reset the scene.
    """

    snapshot_fn = getattr(runtime.robot, "readiness_snapshot", None)
    if snapshot_fn is None:
        wait_ready = getattr(runtime.robot, "wait_until_ready", None)
        if wait_ready is None:
            return True
        return bool(
            await asyncio.to_thread(
                wait_ready,
                min(
                    timeout_s, float(os.getenv("JACKAL_EXPERIMENT_STARTUP_STREAM_TIMEOUT_S", "15"))
                ),
            )
        )

    stream_timeout_s = min(
        timeout_s,
        float(os.getenv("JACKAL_EXPERIMENT_STARTUP_STREAM_TIMEOUT_S", "15")),
    )
    required = ["odom"]
    if _env_flag("JACKAL_EXPERIMENT_STARTUP_REQUIRE_CAMERA", default=True):
        required.append("camera")
    if _env_flag("JACKAL_EXPERIMENT_STARTUP_REQUIRE_SCAN", default=True):
        required.append("scan")
    deadline = time.monotonic() + max(0.1, stream_timeout_s)
    snapshot: dict[str, Any] = {}
    while time.monotonic() < deadline:
        snapshot = dict(snapshot_fn())
        if all(bool(snapshot.get(key)) for key in required):
            await runtime.event_bus.publish(
                {
                    "type": "robot_readiness",
                    "check": "gazebo_startup_streams",
                    "ready": True,
                    "failed_check": None,
                    "timeout_s": stream_timeout_s,
                    "required": required,
                    "snapshot": snapshot,
                }
            )
            return True
        await asyncio.sleep(0.2)

    failed = next((key for key in required if not snapshot.get(key)), "unknown")
    await runtime.event_bus.publish(
        {
            "type": "robot_readiness",
            "check": "gazebo_startup_streams",
            "ready": False,
            "failed_check": failed,
            "timeout_s": stream_timeout_s,
            "required": required,
            "snapshot": snapshot,
        }
    )
    require_ready = _env_flag("JACKAL_EXPERIMENT_REQUIRE_READY", default=True)
    if require is not None:
        require_ready = require
    if require_ready:
        raise RuntimeError(f"Gazebo startup streams did not become ready; missing {failed}.")
    return False


_gazebo_child: subprocess.Popen | None = None


def _restart_gazebo_stack_for_experiment() -> None:
    """Restart the robot physics/control stack for repeatable Gazebo trials."""

    repo_root = EXPERIMENT_ROOT.parents[1]
    log_root = (
        repo_root
        / "logs"
        / "gazebo_experiment_reset"
        / time.strftime(
            "%Y%m%d_%H%M%S",
            time.localtime(),
        )
    )
    log_root.mkdir(parents=True, exist_ok=True)
    # Only stop the session launched by this runner. Matching process names
    # globally can interrupt unrelated ROS jobs sharing a development host.
    global _gazebo_child
    if _gazebo_child is not None and _gazebo_child.poll() is None:
        os.killpg(_gazebo_child.pid, signal.SIGTERM)
        _gazebo_child.wait(
            timeout=float(os.getenv("JACKAL_EXPERIMENT_GAZEBO_STOP_TIMEOUT_S", "35"))
        )
    env = os.environ.copy()
    env.setdefault("JACKAL_SIM_WORLD_PROFILE", "clearpath_warehouse")
    # Repeated in-process benchmark restarts can leave stale Fast DDS shared
    # memory locks behind; UDP transport is slower but much more repeatable for
    # these single-robot local trials.
    env.setdefault("FASTDDS_BUILTIN_TRANSPORTS", "UDPv4")
    command = [
        "./scripts/bringup_clearpath_gazebo.sh",
        "./clearpath",
        "headless",
        env["JACKAL_SIM_WORLD_PROFILE"],
    ]
    log_path = log_root / "gazebo.log"
    with log_path.open("ab") as handle:
        process = subprocess.Popen(
            command,
            cwd=repo_root,
            env=env,
            stdout=handle,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    _gazebo_child = process
    (log_root / "gazebo.pid").write_text(str(process.pid), encoding="utf-8")
    settle_s = max(0.0, float(os.getenv("JACKAL_EXPERIMENT_GAZEBO_RESTART_SETTLE_S", "30.0")))
    if settle_s > 0:
        time.sleep(settle_s)


async def _reapply_initial_pose_after_reset(runtime: AppRuntime, pose: Pose) -> None:
    if not _env_flag("JACKAL_EXPERIMENT_REAPPLY_INITIALPOSE_AFTER_READY", default=True):
        return
    set_pose = getattr(runtime.robot, "set_pose", None)
    if set_pose is None:
        return
    repeats = max(1, int(os.getenv("JACKAL_EXPERIMENT_INITIALPOSE_REPEATS", "3")))
    interval_s = max(0.0, float(os.getenv("JACKAL_EXPERIMENT_INITIALPOSE_INTERVAL_S", "0.35")))
    for _ in range(repeats):
        set_pose(pose)
        await runtime.robot.publish_zero_velocity()
        if interval_s > 0:
            await asyncio.sleep(interval_s)
    wait_ready = getattr(runtime.robot, "wait_for_navigation_ready", None)
    if wait_ready is not None and _env_flag(
        "JACKAL_EXPERIMENT_WAIT_AFTER_INITIALPOSE_REAPPLY",
        default=False,
    ):
        timeout_s = float(os.getenv("JACKAL_EXPERIMENT_INITIALPOSE_READY_WAIT_S", "8.0"))
        await asyncio.to_thread(wait_ready, timeout_s)


@contextmanager
def _experiment_env(
    stack: dict[str, Any], runtime_profile: str, benchmark_speed: str = "scientific"
):
    hf_home = os.environ.get(
        "HF_HOME",
        str(EXPERIMENT_ROOT.parents[1] / ".cache" / "huggingface"),
    )
    values = {
        "JACKAL_AGENT_PROFILE": runtime_profile,
        "JACKAL_PERCEPTION_MODE": str(stack.get("perception_mode", "simulation")),
        "JACKAL_MODEL_PROFILE": str(stack.get("model_profile", "")),
        "JACKAL_KG_AWARE_PLANNING": "1" if stack.get("kg_aware", False) else "0",
        "HF_HOME": hf_home,
        "TRANSFORMERS_CACHE": os.environ.get("TRANSFORMERS_CACHE", hf_home),
    }
    stack_env = _normalized_stack_env(stack)
    values.update(stack_env)
    values.update(_benchmark_speed_env(stack, benchmark_speed))
    old_values = {key: os.environ.get(key) for key in values}
    try:
        for key, value in values.items():
            if value is not None:
                os.environ[key] = value
            else:
                os.environ.pop(key, None)
        yield
    finally:
        for key, value in old_values.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def _normalized_stack_env(stack: dict[str, Any]) -> dict[str, str | None]:
    env = stack.get("env") or {}
    if not isinstance(env, dict):
        raise TypeError(f"Stack env must be a mapping, got {type(env).__name__}.")
    return {str(key): _stringify_env_value(value) for key, value in env.items()}


def _scenario_reset_target_label(task: dict[str, Any]) -> str:
    """Return the object label to physically spawn for a scenario reset.

    Normal positive tasks spawn the same object the robot is asked to find.
    Negative-control tasks can set `scenario_target_label` or
    `absent_target_replacement` to spawn a different object while the robot
    searches for the requested absent target. This keeps the scenario reset
    reusable without leaking absence/presence information into the robot.
    """

    explicit = task.get("scenario_target_label")
    if explicit:
        return str(explicit)
    replacement = task.get("absent_target_replacement")
    if task.get("expected_result") == "not_found" and replacement:
        return str(replacement)
    return str(task["target_text"])


def _benchmark_speed_env(stack: dict[str, Any], benchmark_speed: str) -> dict[str, str | None]:
    if benchmark_speed == "scientific":
        return {"JACKAL_BENCHMARK_SPEED": "scientific"}

    model = _stack_gemma_model(stack)
    values: dict[str, str | None] = {
        "JACKAL_BENCHMARK_SPEED": benchmark_speed,
        # Reuse loaded model objects across task seeds. This lowers wall-clock
        # benchmark overhead but does not change the mission policy or metrics.
        "JACKAL_VLM_PROCESS_SCOPE": "1",
        "JACKAL_VLM_RETRY_ERROR_MODELS": "0",
    }
    if model and not _env_flag("JACKAL_BENCHMARK_KEEP_ALL_WARM"):
        values["JACKAL_VLM_KEEP_WARM_MODELS"] = model
        values["JACKAL_VLM_PLANNER_MODEL"] = model

    if benchmark_speed == "smoke":
        values.update(
            {
                # Smoke mode deliberately changes mission behavior and is only
                # for quick CI/dev loops, never for final reported performance.
                "JACKAL_MAX_MISSION_DURATION_S": "120",
                "JACKAL_MISSION_MAX_FRONTIERS": "6",
                "JACKAL_NAV2_GOAL_TIMEOUT_S": "36",
                "JACKAL_FRONTIER_NAVIGATION_TIMEOUT_S": "36",
                "JACKAL_NAV2_STUCK_TIMEOUT_S": "12",
                "JACKAL_LOCAL_CONTROL_STUCK_TIMEOUT_S": "12",
                "JACKAL_FRONTIER_REACHED_TOLERANCE_M": "1.8",
                "JACKAL_ACTIVE_SCAN_DEGREES": "60",
                "JACKAL_TARGET_SCAN_DEGREES": "60",
                "JACKAL_SEMANTIC_MAP_INTERVAL_S": "999",
                "JACKAL_SEMANTIC_MAP_ENABLED": "0",
                "JACKAL_VLM_PRELOAD_BLOCK": "0",
                "JACKAL_VLM_PRELOAD_STRICT": "0",
                "JACKAL_VLM_PLANNING_REQUIRE_WARM": "0",
                "JACKAL_SEMANTIC_MAP_REQUIRE_WARM": "0",
            }
        )
    return values


def _stack_gemma_model(stack: dict[str, Any]) -> str | None:
    profile = str(stack.get("model_profile") or stack.get("id") or "").lower()
    if "e4b" in profile:
        return "gemma-4-E4B"
    if "e2b" in profile or "gemma" in profile or "vlm" in profile:
        return "gemma-4-E2B"
    return None


def _stringify_env_value(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return "1" if value else "0"
    return str(value)


def _progress(stage: str, **fields: Any) -> None:
    if not _env_flag("JACKAL_EXPERIMENT_PROGRESS", default=True):
        return
    payload = {
        "event": "experiment_progress",
        "stage": stage,
        "time_s": round(time.time(), 3),
        **fields,
    }
    print(json.dumps(payload, sort_keys=True), flush=True)


def _jackal_environment_snapshot() -> dict[str, str]:
    keys = [
        key
        for key in os.environ
        if key.startswith("JACKAL_")
        or key in {"NEO4J_URI", "NEO4J_DATABASE", "HF_HOME", "TRANSFORMERS_CACHE"}
    ]
    return {key: os.environ[key] for key in sorted(keys)}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run object-find benchmark tasks.")
    parser.add_argument("--tasks", type=Path, default=EXPERIMENT_ROOT / "tasks.yaml")
    parser.add_argument("--stacks", type=Path, default=EXPERIMENT_ROOT / "stacks.yaml")
    parser.add_argument("--task", action="append", help="Task id to run. May be repeated.")
    parser.add_argument("--stack", action="append", help="Stack id to run. May be repeated.")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument(
        "--runtime-profile",
        default="simulation",
        choices=["simulation", "gazebo"],
        help="Use simulation for deterministic CI or gazebo for live ROS/Gazebo runs.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=EXPERIMENT_ROOT / "reports" / "latest",
    )
    parser.add_argument(
        "--benchmark-speed",
        default="scientific",
        choices=["scientific", "fast-wallclock", "smoke"],
        help=(
            "scientific keeps the requested stack untouched; fast-wallclock "
            "reuses warmed model objects and avoids unrelated VLM warmups; "
            "smoke shortens missions/scans and is not valid for final metrics."
        ),
    )
    parser.add_argument(
        "--mission-timeout-s",
        type=float,
        default=None,
        help=(
            "Optional per-mission timeout for benchmark hygiene. A timeout is "
            "recorded as an aborted/failed mission instead of letting one trial "
            "consume the full run."
        ),
    )
    return parser.parse_args()


def _load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def _write_jsonl(path: Path, rows) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")


def _candidate_rows(
    events: list[dict[str, Any]],
    *,
    mission_id: str,
    task: dict[str, Any],
    stack: dict[str, Any],
):
    for event in events:
        if event.get("type") != "candidate_detections":
            continue
        for candidate in event.get("candidates", []):
            yield {
                "mission_id": mission_id,
                "task_id": task.get("id"),
                "stack_id": stack.get("id"),
                "frontier_id": event.get("frontier_id"),
                "candidate": candidate,
            }


def _write_robot_path(path: Path, events: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        handle.write("index,x,y,z,yaw,mode,active_goal\n")
        index = 0
        for event in events:
            if event.get("type") != "robot_state":
                continue
            pose = event.get("pose") or {}
            handle.write(
                ",".join(
                    [
                        str(index),
                        str(pose.get("x", "")),
                        str(pose.get("y", "")),
                        str(pose.get("z", "")),
                        str(pose.get("yaw", "")),
                        str(event.get("mode", "")),
                        str(event.get("active_goal", "")),
                    ]
                )
                + "\n"
            )
            index += 1


def _perception_artifact_counts(data_dir: Path) -> dict[str, int]:
    frames_dir = data_dir / "perception" / "frames"
    crops_dir = data_dir / "perception" / "crops"
    return {
        "frame_count": len(list(frames_dir.glob("*"))) if frames_dir.exists() else 0,
        "crop_count": len(list(crops_dir.glob("*"))) if crops_dir.exists() else 0,
    }


def _edge_type_counts(edges: list[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for edge in edges:
        edge_type = str(edge.get("type", "unknown"))
        counts[edge_type] = counts.get(edge_type, 0) + 1
    return dict(sorted(counts.items()))


def _env_flag(name: str, *, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


if __name__ == "__main__":
    asyncio.run(main())
