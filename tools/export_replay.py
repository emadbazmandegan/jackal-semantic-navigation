"""Build the small, offline replay from read-only copies of the original Gazebo logs.

The input directory must contain the two archived report folders named below.
A fresh checkout already has the outputs. No ROS, models or simulator are used.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import shutil
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SERIES = "warehouse_research_sprint_3repeat_20260521_031016"
DIAGNOSTIC = "warehouse_research_sprint_bf16_20260521_025630"
TASK = "warehouse_cross_aisle_red_backpack_seed_20260519"
STACK = "probe_prebuilt_mapfile_fast_accept_nw"
CASES = [("A1", SERIES, 0), ("A2", SERIES, 1), ("A3", SERIES, 2), ("B1", DIAGNOSTIC, 0)]
STATUS = {"rejected", "verified", "skipped_low_confidence", "busy", "timeout"}


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stamp(raw: str) -> float:
    return datetime.fromisoformat(raw.replace("Z", "+00:00")).timestamp()


def point(pose: dict) -> list[float]:
    return [round(pose[key], 5) for key in ("x", "y", "yaw")]


def interpolate_times(anchors: dict[int, float], length: int) -> list[float]:
    """Place untimed robot states in event order between consecutive time anchors."""
    times = [0.0] * length
    marks = sorted(anchors.items())
    for (a, ta), (b, tb) in zip(marks, marks[1:], strict=False):
        if tb < ta - 0.01:
            raise ValueError(f"Out-of-order clocks between events {a} and {b}")
        for index in range(a, b + 1):
            t = ta + (tb - ta) * (index - a) / (b - a)
            times[index] = max(times[max(0, index - 1)], round(t, 4))
    return times


def export_run(directory: Path, code: str, series: str, repeat: int) -> dict:
    metrics = load(directory / "metrics.json")
    mission = load(directory / "mission.json")
    settings = load(directory / "metadata.json")["environment"]
    if metrics["runtime_profile"] != "gazebo" or metrics["task_id"] != TASK:
        raise ValueError("Unexpected recording")
    if metrics["stack_id"] != STACK or metrics["expected_result"] != "found":
        raise ValueError("Unexpected stack or task expectation")
    required = {
        "MODEL_PROFILE": "yolo_gemma_e2b",
        "MAP_SOURCE": "prebuilt_map",
        "USE_NAV2": "1",
        "MAP_FILE_COVERAGE_ENABLED": "1",
        "KG_AWARE_PLANNING": "1",
        "SEMANTIC_MAP_ENABLED": "0",
        "VLM_PLANNING_ENABLED": "0",
        "FAST_ACCEPT_COLOR_BLOB_CANDIDATES": "0",
        "FAST_ACCEPT_LOCAL_CANDIDATES": "0",
    }
    for key, value in required.items():
        if settings["JACKAL_" + key] != value:
            raise ValueError(f"Recording does not match documented {key}")
    start = stamp(mission["started_at"])
    duration = metrics["duration_s"]
    if abs(stamp(mission["ended_at"]) - start - duration) > 0.002:
        raise ValueError("Duration mismatch")
    with (directory / "events.jsonl").open(encoding="utf-8") as stream:
        events = [json.loads(line) for line in stream]
    # Gazebo resets and the previous trial's pose can be logged before acceptance.
    first = next(
        i
        for i, e in enumerate(events)
        if e.get("state") == "MISSION_ACCEPTED" and e.get("mission_id") == mission["id"]
    )
    events = events[first:]
    frames = sorted((directory / "perception/frames").glob("frame_*.jpg"))
    if len(frames) != sum(e["type"] == "candidate_detections" for e in events):
        raise ValueError("Missing or extra frame")
    anchors = {0: 0.0, len(events) - 1: duration}
    scores, plans = {}, []
    observations, candidates, checks, graph, goals = [], {}, {}, [], []
    for index, event in enumerate(events):
        kind = event["type"]
        if kind == "candidate_detections":
            frame = frames[len(observations)]
            t = int(frame.stem.removeprefix("frame_")) / 1e9 - start
            anchors[index] = round(t, 4)
            observations.append(round(t, 4))
            for c in event["candidates"]:
                if not Path(c["image_crop_ref"]).name.startswith(frame.stem + "_crop_"):
                    raise ValueError("Candidate does not match the timestamped frame")
                candidates[c["candidate_id"]] = {
                    "frame": len(observations) - 1,
                    "box": c["bbox_xyxy"],
                    "source": c["model"],
                }
        elif kind == "vlm_debug" and event["operation"] == "verifier":
            t = round(stamp(event["timestamp"]) - start, 4)
            anchors[index] = t
            key = event["input"]["candidate"]["candidate_id"]
            check = checks.setdefault(key, {})
            if event["status"] == "running":
                check["start"] = t
            else:
                check.update(end=t, latency=round(event["latency_ms"] / 1000, 4))
        elif kind == "candidate_verified":
            c = event["candidate"]
            result = c["verification"]
            data = candidates[c["candidate_id"]]
            if result["status"] not in STATUS:
                raise ValueError("Unknown candidate result")
            data.update(status=result["status"], reason=result["vlm_answer"]["reason"])
            data.update(checks.get(c["candidate_id"], {}))
            if "end" not in data:
                if data["status"] != "skipped_low_confidence":
                    raise ValueError("Missing verification trace")
                data["start"] = data["end"] = graph[-1]["time"]
        elif kind == "kg_update" and event["edges"]:
            edges = event["edges"]
            t = round(stamp(edges[0]["timestamp"]) - start, 4)
            graph.append({"time": t, "relations": [edge["type"] for edge in edges]})
            anchors[index] = t
        elif kind == "planner_decision":
            waypoint = event["frontier_id"]
            if "score_breakdown" in event:
                scores[waypoint] = {
                    "id": waypoint,
                    "score": round(event["score"], 5),
                    "terms": event["score_breakdown"],
                }
            elif "goal_pose" in event:
                goals.append([index, *point(event["goal_pose"])[:2]])
                plans.append(scores[waypoint])
    times = interpolate_times(anchors, len(events))
    for goal in goals:
        goal[0] = times[goal[0]]
    route = [
        [times[i], *point(e["pose"])] for i, e in enumerate(events) if e["type"] == "robot_state"
    ]
    distance = sum(math.dist(a[1:3], b[1:3]) for a, b in zip(route, route[1:], strict=False))
    if not route or abs(distance - metrics["distance_traveled_m"]) > 0.005:
        raise ValueError(f"Unexpected path length for {code}: {distance}")
    if any("status" not in c for c in candidates.values()):
        raise ValueError("Incomplete candidate")
    return {
        "id": code,
        "series": series,
        "repeat": repeat,
        "outcome": metrics["result"],
        "distance": metrics["distance_traveled_m"],
        "duration": duration,
        "timeout": float(settings["JACKAL_VLM_VERIFY_TIMEOUT_S"]),
        "tokens": int(settings["JACKAL_VLM_VERIFY_MAX_NEW_TOKENS"]),
        "lockWait": float(settings["JACKAL_VLM_VERIFY_LOCK_WAIT_S"]),
        "recordedSettings": {
            name: settings.get("JACKAL_" + name)
            for name in (
                *required,
                "VLM_VERIFY_MIN_CANDIDATE_CONFIDENCE",
                "VLM_VERIFY_REQUIRE_WARM",
                "VLM_VERIFY_WAIT_ON_TIMEOUT",
                "ALLOW_UNRESET_GAZEBO_REPEATS",
                "MAP_FILE_LOCAL_CONTROL_ENABLED",
                "MAP_FILE_LOCAL_CONTROL_MAX_M",
                "VLM_VERIFY_LOCK_WAIT_S",
                "VLM_VERIFY_TIMEOUT_S",
                "VLM_VERIFY_MAX_NEW_TOKENS",
            )
        },
        "frames": observations,
        "goals": goals,
        "plans": plans,
        "coverage": [
            float(settings["JACKAL_COVERAGE_" + limit + "_M"])
            for limit in ("MIN_X", "MAX_X", "MIN_Y", "MAX_Y")
        ],
        "candidates": list(candidates.values()),
        "graph": graph,
        "route": route,
        "fingerprints": {
            name: digest(directory / name)
            for name in (
                "events.jsonl",
                "mission.json",
                "metrics.json",
                "robot_path.csv",
                "metadata.json",
            )
        },
    }


def build(reports: Path, output: Path) -> None:
    runs = []
    for code, series, repeat in CASES:
        directory = reports / series / "data" / STACK / TASK / str(repeat)
        run = export_run(directory, code, series, repeat)
        runs.append(run)
        target = output / "frames" / code
        target.mkdir(parents=True, exist_ok=True)
        for index, frame in enumerate(
            sorted((directory / "perception/frames").glob("frame_*.jpg"))
        ):
            shutil.copyfile(frame, target / f"{index:02}.jpg")
    # Classic script rather than fetch() so double-clicking index.html works offline.
    text = json.dumps(runs, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    (output / "missions.js").write_text("window.JACKAL_RUNS = " + text + ";\n", encoding="utf-8")
    with (output / "settings.csv").open("w", newline="", encoding="utf-8") as out:
        table = csv.writer(out, lineterminator="\n")
        table.writerow(["setting", *(run["id"] for run in runs)])
        for name in runs[0]["recordedSettings"]:
            table.writerow(["JACKAL_" + name, *(r["recordedSettings"][name] for r in runs)])
    with (output / "summary.csv").open("w", newline="", encoding="utf-8") as out:
        table = csv.writer(out, lineterminator="\n")
        table.writerow(
            [
                "id",
                "outcome",
                "duration_s",
                "distance_m",
                "poses",
                "frames",
                "timeout_s",
                "candidate_results",
            ]
        )
        for run in runs:
            table.writerow(
                [
                    run["id"],
                    run["outcome"],
                    run["duration"],
                    run["distance"],
                    len(run["route"]),
                    len(run["frames"]),
                    run["timeout"],
                    " ".join(c["status"] for c in run["candidates"]),
                ]
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "replay")
    args = parser.parse_args()
    build(args.reports, args.output)
