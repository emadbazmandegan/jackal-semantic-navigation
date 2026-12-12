import asyncio

from jackal_kg_agent.runtime import AppRuntime


def test_e2e_find_object_mission_updates_kg_and_tts(tmp_path):
    asyncio.run(_assert_e2e_find_object_mission_updates_kg_and_tts(tmp_path))


async def _assert_e2e_find_object_mission_updates_kg_and_tts(tmp_path):
    runtime = AppRuntime(data_dir=tmp_path)

    mission = await runtime.run_demo("red backpack")

    assert mission.result == "found"
    assert mission.found_object_id == "object_red_backpack_001"
    assert mission.notification == "I found the red backpack in lab room."
    assert mission.tts_audio_url is not None
    assert runtime.kg.last_seen("red backpack")
    assert any(event["type"] == "target_found" for event in runtime.event_bus.history)
