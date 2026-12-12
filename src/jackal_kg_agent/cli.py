from __future__ import annotations

import argparse
import asyncio
import json

from jackal_kg_agent.runtime import AppRuntime


async def _run(target: str) -> dict:
    runtime = AppRuntime()
    try:
        mission = await runtime.run_demo(target)
        return {
            "mission": mission.model_dump(mode="json"),
            "last_seen": runtime.kg.last_seen(target),
            "event_count": len(runtime.event_bus.history),
            "notification": mission.notification,
            "tts_audio_url": mission.tts_audio_url,
        }
    finally:
        runtime.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", default="red backpack")
    args = parser.parse_args()
    result = asyncio.run(_run(args.target))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
