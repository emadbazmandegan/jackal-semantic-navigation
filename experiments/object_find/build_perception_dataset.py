from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any


def main() -> None:
    args = parse_args()
    frames: list[dict[str, Any]] = []
    candidates: list[dict[str, Any]] = []
    verifications: list[dict[str, Any]] = []
    for report_dir in args.report_dir:
        report_runs = load_runs(report_dir)
        for run in report_runs:
            frames.extend(frame_rows(run, max_frames_per_run=args.max_frames_per_run))
            candidates.extend(candidate_rows(run))
            verifications.extend(verification_rows(run))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.output_dir / "frames.jsonl", frames)
    write_jsonl(args.output_dir / "candidates.jsonl", candidates)
    write_jsonl(args.output_dir / "verifications.jsonl", verifications)
    summary = summarize_dataset(frames, candidates, verifications)
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (args.output_dir / "README.md").write_text(render_readme(summary), encoding="utf-8")
    print(json.dumps(summary, indent=2))


def load_runs(report_dir: Path) -> list[dict[str, Any]]:
    runs_path = report_dir / "runs.jsonl"
    if not runs_path.exists():
        raise SystemExit(f"Missing runs.jsonl: {runs_path}")
    rows: list[dict[str, Any]] = []
    with runs_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            run = json.loads(line)
            run["source_report_dir"] = str(report_dir)
            rows.append(run)
    return rows


def frame_rows(run: dict[str, Any], *, max_frames_per_run: int) -> list[dict[str, Any]]:
    run_dir = run_data_dir(run)
    if run_dir is None:
        return []
    frames_dir = run_dir / "perception" / "frames"
    frames = sorted(frames_dir.glob("*.jpg"))
    if not frames:
        return []
    selected = sample_evenly(frames, max_frames_per_run)
    rows: list[dict[str, Any]] = []
    for index, image_path in selected:
        rows.append(
            {
                **run_identity(run),
                "row_type": "frame",
                "image_ref": str(image_path),
                "frame_index": index,
                "frame_count": len(frames),
                "requires_manual_visibility_label": True,
                "visible_target": None,
                "visible_target_bbox_xyxy": None,
                "note": (
                    "Use this row for perception-only annotation. The end-to-end "
                    "scenario ground truth is evaluation-only and must not be fed "
                    "back into the live robot."
                ),
            }
        )
    return rows


def candidate_rows(run: dict[str, Any]) -> list[dict[str, Any]]:
    path = artifact_path(run, "perception_candidates")
    rows: list[dict[str, Any]] = []
    for row in load_jsonl_if_exists(path):
        candidate = row.get("candidate") if isinstance(row.get("candidate"), dict) else {}
        rows.append(
            {
                **run_identity(run),
                "row_type": "candidate",
                "frontier_id": row.get("frontier_id"),
                "candidate_id": candidate.get("candidate_id"),
                "candidate_label": candidate.get("label"),
                "candidate_category": candidate.get("category"),
                "candidate_model": candidate.get("model"),
                "candidate_confidence": candidate.get("confidence"),
                "candidate_source": candidate_source(candidate),
                "bbox_xyxy": candidate.get("bbox_xyxy"),
                "image_crop_ref": candidate.get("image_crop_ref"),
                "map_pose": candidate.get("map_pose"),
                "verification_status": (candidate.get("verification") or {}).get("status"),
                "attributes": candidate.get("attributes") or {},
            }
        )
    return rows


def verification_rows(run: dict[str, Any]) -> list[dict[str, Any]]:
    path = artifact_path(run, "vlm_calls")
    rows: list[dict[str, Any]] = []
    for event in load_jsonl_if_exists(path):
        candidate = event.get("candidate") if isinstance(event.get("candidate"), dict) else {}
        verification = (
            candidate.get("verification") if isinstance(candidate.get("verification"), dict) else {}
        )
        answer = (
            verification.get("vlm_answer")
            if isinstance(verification.get("vlm_answer"), dict)
            else {}
        )
        rows.append(
            {
                **run_identity(run),
                "row_type": "verification",
                "candidate_id": candidate.get("candidate_id"),
                "candidate_label": candidate.get("label"),
                "candidate_category": candidate.get("category"),
                "candidate_model": candidate.get("model"),
                "candidate_source": candidate_source(candidate),
                "image_crop_ref": candidate.get("image_crop_ref"),
                "verified": verification.get("status") == "verified",
                "vlm_is_target": answer.get("is_target"),
                "vlm_confidence": answer.get("confidence"),
                "vlm_object_label": answer.get("object_label"),
                "vlm_reason": answer.get("reason"),
                "vlm_model": answer.get("model"),
            }
        )
    return rows


def summarize_dataset(
    frames: list[dict[str, Any]],
    candidates: list[dict[str, Any]],
    verifications: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "frame_count": len(frames),
        "candidate_count": len(candidates),
        "verification_count": len(verifications),
        "targets": dict(sorted(Counter(row.get("target_text") for row in frames).items())),
        "candidate_sources": dict(
            sorted(Counter(row.get("candidate_source") for row in candidates).items())
        ),
        "verified_sources": dict(
            sorted(
                Counter(
                    row.get("candidate_source") for row in verifications if row.get("verified")
                ).items()
            )
        ),
        "runs": len(
            {
                (
                    row.get("source_report_dir"),
                    row.get("stack_id"),
                    row.get("task_id"),
                    row.get("repeat_index"),
                )
                for row in frames + candidates + verifications
            }
        ),
        "annotation_required": True,
        "note": (
            "This is a perception-only dataset scaffold from robot camera/crop artifacts. "
            "Frame-level target visibility must be manually annotated or generated by a "
            "separate offline labeling workflow before reporting detector precision/recall."
        ),
    }


def run_identity(run: dict[str, Any]) -> dict[str, Any]:
    return {
        "source_report_dir": run.get("source_report_dir"),
        "task_id": run.get("task_id"),
        "stack_id": run.get("stack_id"),
        "runtime_profile": run.get("runtime_profile"),
        "repeat_index": run.get("repeat_index"),
        "mission_id": run.get("mission_id"),
        "target_text": run.get("target_text"),
        "expected_result": run.get("expected_result"),
        "run_result": run.get("result"),
        "run_success": run.get("success"),
        "found_object_id": run.get("found_object_id"),
    }


def run_data_dir(run: dict[str, Any]) -> Path | None:
    artifacts = run.get("artifacts") if isinstance(run.get("artifacts"), dict) else {}
    raw = artifacts.get("events") or artifacts.get("metadata") or artifacts.get("mission")
    if not raw:
        return None
    path = Path(str(raw))
    if path.name in {"events.jsonl", "metadata.json", "mission.json", "metrics.json"}:
        return path.parent
    return path


def artifact_path(run: dict[str, Any], key: str) -> Path | None:
    artifacts = run.get("artifacts") if isinstance(run.get("artifacts"), dict) else {}
    raw = artifacts.get(key)
    return Path(str(raw)) if raw else None


def candidate_source(candidate: dict[str, Any]) -> str:
    model = str(candidate.get("model") or "unknown")
    return model.split(":", 1)[0].strip() or "unknown"


def sample_evenly(paths: list[Path], limit: int) -> list[tuple[int, Path]]:
    if limit <= 0 or len(paths) <= limit:
        return list(enumerate(paths))
    selected_indices: list[int] = []
    for i in range(limit):
        index = round(i * (len(paths) - 1) / max(1, limit - 1))
        if index not in selected_indices:
            selected_indices.append(index)
    return [(index, paths[index]) for index in selected_indices]


def load_jsonl_if_exists(path: Path | None) -> list[dict[str, Any]]:
    if path is None or not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")


def render_readme(summary: dict[str, Any]) -> str:
    return (
        "# Perception Dataset Scaffold\n\n"
        "This directory contains frame, candidate, and verification rows extracted from "
        "object-find benchmark artifacts.\n\n"
        f"- Frames: `{summary['frame_count']}`\n"
        f"- Candidates: `{summary['candidate_count']}`\n"
        f"- VLM verifications: `{summary['verification_count']}`\n"
        f"- Candidate sources: `{summary['candidate_sources']}`\n"
        f"- Verified sources: `{summary['verified_sources']}`\n\n"
        "Frame rows intentionally require manual visibility labels before detector "
        "precision/recall is reported. This prevents conflating search/viewpoint "
        "coverage with detector quality.\n"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a perception-only dataset scaffold from benchmark reports."
    )
    parser.add_argument("report_dir", nargs="+", type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--max-frames-per-run", type=int, default=48)
    return parser.parse_args()


if __name__ == "__main__":
    main()
