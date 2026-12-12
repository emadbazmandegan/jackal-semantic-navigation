from __future__ import annotations

import json
import sys
from pathlib import Path

from PIL import Image

sys.path.append(str(Path(__file__).resolve().parents[1] / "experiments" / "object_find"))

from build_perception_dataset import (  # noqa: E402
    candidate_rows,
    frame_rows,
    sample_evenly,
    summarize_dataset,
    verification_rows,
)
from run_experiment import _scenario_reset_target_label  # noqa: E402


def test_scenario_reset_target_label_supports_absent_controls():
    assert _scenario_reset_target_label({"target_text": "red backpack"}) == "red backpack"
    assert (
        _scenario_reset_target_label(
            {
                "target_text": "purple umbrella",
                "expected_result": "not_found",
                "absent_target_replacement": "blue suitcase",
            }
        )
        == "blue suitcase"
    )
    assert (
        _scenario_reset_target_label(
            {
                "target_text": "purple umbrella",
                "expected_result": "not_found",
                "scenario_target_label": "potted plant",
            }
        )
        == "potted plant"
    )


def test_sample_evenly_keeps_first_and_last():
    paths = [Path(f"frame_{index}.jpg") for index in range(10)]
    sampled = sample_evenly(paths, 4)

    assert sampled[0] == (0, paths[0])
    assert sampled[-1] == (9, paths[9])
    assert len(sampled) == 4


def test_build_perception_dataset_rows(tmp_path):
    run_dir = tmp_path / "report" / "data" / "stack" / "task" / "0"
    frames_dir = run_dir / "perception" / "frames"
    crops_dir = run_dir / "perception" / "crops"
    frames_dir.mkdir(parents=True)
    crops_dir.mkdir(parents=True)
    for index in range(3):
        Image.new("RGB", (8, 8), (index, 0, 0)).save(frames_dir / f"frame_{index}.jpg")
    crop_path = crops_dir / "cand_1_stop_sign.jpg"
    Image.new("RGB", (8, 8), (255, 0, 0)).save(crop_path)
    candidates_path = run_dir / "perception_candidates.jsonl"
    candidates_path.write_text(
        json.dumps(
            {
                "frontier_id": "frontier_1",
                "candidate": {
                    "candidate_id": "cand_1",
                    "label": "stop sign",
                    "category": "stop sign",
                    "model": "yolo:yolov8n.pt",
                    "confidence": 0.42,
                    "bbox_xyxy": [1, 2, 3, 4],
                    "image_crop_ref": str(crop_path),
                    "verification": {"status": "unverified"},
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )
    vlm_path = run_dir / "vlm_calls.jsonl"
    vlm_path.write_text(
        json.dumps(
            {
                "type": "candidate_verified",
                "candidate": {
                    "candidate_id": "cand_1",
                    "label": "stop sign",
                    "category": "stop sign",
                    "model": "yolo:yolov8n.pt",
                    "image_crop_ref": str(crop_path),
                    "verification": {
                        "status": "verified",
                        "vlm_answer": {
                            "is_target": True,
                            "confidence": 0.95,
                            "object_label": "stop sign",
                            "model": "gemma",
                        },
                    },
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )
    run = {
        "source_report_dir": str(tmp_path / "report"),
        "task_id": "task",
        "stack_id": "stack",
        "runtime_profile": "gazebo",
        "repeat_index": 0,
        "mission_id": "mission",
        "target_text": "stop sign",
        "expected_result": "found",
        "result": "found",
        "success": True,
        "found_object_id": "object_stop_sign_001",
        "artifacts": {
            "events": str(run_dir / "events.jsonl"),
            "perception_candidates": str(candidates_path),
            "vlm_calls": str(vlm_path),
        },
    }

    frames = frame_rows(run, max_frames_per_run=2)
    candidates = candidate_rows(run)
    verifications = verification_rows(run)
    summary = summarize_dataset(frames, candidates, verifications)

    assert len(frames) == 2
    assert frames[0]["requires_manual_visibility_label"] is True
    assert candidates[0]["candidate_source"] == "yolo"
    assert verifications[0]["verified"] is True
    assert summary["candidate_sources"] == {"yolo": 1}
    assert summary["verified_sources"] == {"yolo": 1}
