from __future__ import annotations

import argparse
import json
import threading
import time
import traceback
from pathlib import Path

from jackal_kg_agent.external_models import Gemma4Verifier
from jackal_kg_agent.models import ObjectCandidate, Pose


def main() -> int:
    parser = argparse.ArgumentParser(description="Measure one local Gemma crop verification call.")
    parser.add_argument("--image", required=True, help="Crop or frame image to verify.")
    parser.add_argument("--query", default="red backpack")
    parser.add_argument("--model", default="gemma-4-E2B")
    parser.add_argument("--hf-model-id", default="google/gemma-4-E2B-it")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--torch-dtype", default="bfloat16")
    parser.add_argument(
        "--quantization",
        default=None,
        help="Optional quantization mode such as q4. Omit for bf16/fp16 resident load.",
    )
    parser.add_argument("--max-new-tokens", type=int, default=48)
    parser.add_argument("--label", default="red backpack")
    parser.add_argument("--category", default="backpack")
    parser.add_argument("--heartbeat-s", type=float, default=0.0)
    args = parser.parse_args()

    started = time.perf_counter()
    stop_heartbeat = threading.Event()
    if args.heartbeat_s > 0:

        def _heartbeat() -> None:
            while not stop_heartbeat.wait(args.heartbeat_s):
                print(
                    json.dumps(
                        {
                            "event": "heartbeat",
                            "elapsed_s": round(time.perf_counter() - started, 3),
                        }
                    ),
                    flush=True,
                )

        threading.Thread(target=_heartbeat, daemon=True).start()
    image = Path(args.image)
    candidate = ObjectCandidate(
        label=args.label,
        category=args.category,
        bbox_xyxy=[0, 0, 0, 0],
        confidence=0.96,
        model="probe_crop",
        image_crop_ref=str(image),
        map_pose=Pose(x=0.0, y=0.0, yaw=0.0),
        attributes={"color": "red"} if "red" in args.query.lower() else {},
    )
    verifier = Gemma4Verifier(
        model=args.model,
        hf_model_id=args.hf_model_id,
        device=args.device,
        max_new_tokens=args.max_new_tokens,
        torch_dtype=args.torch_dtype,
        quantization=args.quantization,
    )
    try:
        load_start = time.perf_counter()
        verifier.load()
        print(
            json.dumps(
                {
                    "event": "loaded",
                    "model": verifier.model_id,
                    "device": args.device,
                    "torch_dtype": args.torch_dtype,
                    "load_s": round(time.perf_counter() - load_start, 3),
                }
            ),
            flush=True,
        )
        verify_start = time.perf_counter()
        verified = verifier.verify(args.query, candidate, str(image))
        print(
            json.dumps(
                {
                    "event": "verified",
                    "verify_s": round(time.perf_counter() - verify_start, 3),
                    "total_s": round(time.perf_counter() - started, 3),
                    "confidence": verified.confidence,
                    "verification": verified.verification,
                },
                indent=2,
            ),
            flush=True,
        )
        return 0
    except BaseException as exc:
        print(
            json.dumps(
                {
                    "event": "error",
                    "total_s": round(time.perf_counter() - started, 3),
                    "error": repr(exc),
                }
            ),
            flush=True,
        )
        traceback.print_exc()
        return 1
    finally:
        stop_heartbeat.set()


if __name__ == "__main__":
    raise SystemExit(main())
