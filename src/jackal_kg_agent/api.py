from __future__ import annotations

import asyncio
import json
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse, Response
from fastapi.staticfiles import StaticFiles

from jackal_kg_agent.models import (
    JoystickCommand,
    MissionStartRequest,
    MissionStartResponse,
    MissionState,
    ObjectCandidate,
    PerceptionDetectRequest,
    Pose,
    TTSRequest,
)
from jackal_kg_agent.runtime import AppRuntime


def create_app() -> FastAPI:
    runtime = AppRuntime()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        _ = app
        try:
            await runtime.semantic_map.start()
            yield
        finally:
            await runtime.semantic_map.stop()
            runtime.close()

    app = FastAPI(
        title="Jackal KG-Memory Object-Find Agent",
        version="0.1.0",
        description="Local-first web/mission/KG/perception API with simulated default adapters.",
        lifespan=lifespan,
    )
    app.state.runtime = runtime
    replay = runtime.repo_root / "replay"
    if replay.is_dir():
        app.mount("/replay", StaticFiles(directory=replay, html=True), name="replay")

    @app.get("/", response_class=HTMLResponse)
    async def index():
        return """
        <!doctype html>
        <html lang="en">
          <head>
            <meta name="viewport" content="width=device-width, initial-scale=1">
            <title>Jackal KG Agent</title>
          </head>
          <body style="font: 18px/1.6 system-ui; max-width: 36rem; margin: 10vh auto; padding: 1rem">
            <h1>Jackal KG Agent</h1>
            <p><a href="/replay/">Explore the recorded warehouse missions</a></p>
            <p><a href="/docs">Browse the development API</a></p>
          </body>
        </html>
        """

    @app.get("/health")
    async def health() -> dict:
        perception_status = getattr(runtime.perception, "status", lambda: {"mode": "unknown"})()
        gazebo_status_value = await asyncio.to_thread(runtime.gazebo.status)
        return {
            "ok": True,
            "robot": _robot_state_payload(runtime.robot, runtime.kg.missions.values()),
            "missions": len(runtime.kg.missions),
            "adapter_profile": runtime.profile,
            "perception": perception_status,
            "kg_provider": runtime.kg.__class__.__name__,
            "semantic_map": runtime.semantic_map.status(),
            "gazebo": gazebo_status_value,
        }

    @app.get("/events/recent")
    async def recent_events(limit: int = 80, event_type: str | None = None) -> dict:
        limit = max(1, min(limit, 500))
        events = runtime.event_bus.history
        if event_type:
            events = [event for event in events if event.get("type") == event_type]
        return {"events": events[-limit:]}

    @app.get("/sim/gazebo/status")
    async def gazebo_status() -> dict:
        return await asyncio.to_thread(runtime.gazebo.status)

    @app.post("/sim/world/select")
    async def select_world(profile_id: str) -> dict:
        try:
            return await asyncio.to_thread(runtime.gazebo.select_world_profile, profile_id)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"World selection failed: {exc}") from exc

    @app.post("/sim/scenario/reset")
    async def reset_scenario(
        target_text: str = "red backpack",
        seed: int | None = None,
        min_distance_m: float | None = None,
        clean_navigation: bool | None = None,
    ) -> dict:
        clean_navigation_enabled = _clean_navigation_reset_enabled(runtime, clean_navigation)
        clean_slate = clean_navigation_enabled
        semantic_paused = False
        if clean_slate and runtime.semantic_map.enabled:
            await runtime.semantic_map.stop()
            semantic_paused = True
        aborted_missions = await runtime.missions.abort_running_missions(
            result="scenario_reset",
            notification="Mission aborted by scenario reset.",
        )
        await runtime.robot.cancel_navigation()
        navigation_reset: dict = {
            "enabled": clean_navigation_enabled,
            "started": False,
            "mode": (
                "restart_navigation_stack"
                if clean_navigation_enabled
                else "preserve_navigation_and_refresh_streams"
            ),
        }
        memory_reset: dict = {"enabled": clean_slate}
        mapping_reset: dict = {"enabled": clean_slate, "started": False}
        if clean_navigation_enabled:
            navigation_reset["stopped"] = await asyncio.to_thread(
                runtime.gazebo.stop_navigation_stack,
                reason="scenario_reset",
            )
            mapping_reset["stopped"] = await asyncio.to_thread(
                runtime.gazebo.stop_3d_mapping_stack,
                reason="scenario_reset",
            )
        try:
            scenario = await asyncio.to_thread(
                runtime.gazebo.reset_object_find_scene,
                seed=seed,
                target_label=target_text,
                min_robot_target_distance_m=min_distance_m,
            )
        except Exception as exc:
            if clean_navigation_enabled:
                navigation_reset["restart_after_error"] = await asyncio.to_thread(
                    runtime.gazebo.start_navigation_stack,
                    reason="scenario_reset_error_recovery",
                )
                mapping_reset["restart_after_error"] = await asyncio.to_thread(
                    runtime.gazebo.start_3d_mapping_stack,
                    reason="scenario_reset_error_recovery",
                )
            if semantic_paused:
                await runtime.semantic_map.start()
            raise HTTPException(status_code=500, detail=f"Scenario reset failed: {exc}") from exc
        if clean_slate:
            memory_reset = await _clear_runtime_memory(runtime)
        robot_spawn_pose = Pose.model_validate(scenario["robot_spawn"]["pose"])
        prepare_reset = getattr(runtime.robot, "prepare_for_episode_reset", None)
        if prepare_reset:
            try:
                prepare_reset(robot_spawn_pose, clear_visual_cache=clean_slate)
            except TypeError:
                prepare_reset(robot_spawn_pose)
        else:
            set_pose = getattr(runtime.robot, "set_pose", None)
            if set_pose:
                set_pose(robot_spawn_pose)
            clear_scenario_frontiers = getattr(runtime.robot, "clear_scenario_frontiers", None)
            if clear_scenario_frontiers:
                clear_scenario_frontiers()
        await runtime.robot.publish_zero_velocity()
        if clean_navigation_enabled:
            navigation_reset.update(
                await asyncio.to_thread(
                    runtime.gazebo.start_navigation_stack, reason="scenario_reset"
                )
            )
            mapping_reset.update(
                await asyncio.to_thread(
                    runtime.gazebo.start_3d_mapping_stack, reason="scenario_reset"
                )
            )
            wait_timeout_s = float(os.getenv("JACKAL_CLEAN_RESET_WAIT_READY_S", "45.0"))
            wait_ready = getattr(runtime.robot, "wait_for_navigation_ready", None)
            if wait_ready:
                navigation_reset["ready"] = await asyncio.to_thread(wait_ready, wait_timeout_s)
                navigation_reset["wait_timeout_s"] = wait_timeout_s
            if prepare_reset:
                try:
                    prepare_reset(robot_spawn_pose, clear_visual_cache=False)
                    navigation_reset["initialpose_reapplied_after_ready"] = True
                except TypeError:
                    prepare_reset(robot_spawn_pose)
                    navigation_reset["initialpose_reapplied_after_ready"] = True
            else:
                set_pose = getattr(runtime.robot, "set_pose", None)
                if set_pose:
                    set_pose(robot_spawn_pose)
                    navigation_reset["initialpose_reapplied_after_ready"] = True
        reset_stream_wait = getattr(runtime.robot, "wait_for_reset_streams", None)
        if reset_stream_wait:
            stream_timeout_s = float(os.getenv("JACKAL_RESET_STREAM_WAIT_S", "18.0"))
            navigation_reset["streams"] = await asyncio.to_thread(
                reset_stream_wait,
                stream_timeout_s,
            )
        if semantic_paused:
            await runtime.semantic_map.start()
        await runtime.event_bus.publish(
            {
                "type": "scenario_reset",
                "scenario_id": scenario["scenario_id"],
                "clean_slate": clean_slate,
                "evaluation_only": True,
                "truth_used_by_robot": False,
                "target": scenario["target_text"],
                "robot_spawn": scenario["robot_spawn"],
                "target_aisle_id": scenario["target_aisle_id"],
                "constraints": scenario["constraints"],
                "objects": scenario["objects"],
                "navigation_reset": navigation_reset,
                "mapping_reset": mapping_reset,
                "memory_reset": memory_reset,
                "reset_streams": navigation_reset.get("streams"),
                "aborted_missions": [mission.id for mission in aborted_missions],
            }
        )
        scenario["navigation_reset"] = navigation_reset
        scenario["mapping_reset"] = mapping_reset
        scenario["memory_reset"] = memory_reset
        scenario["clean_slate"] = clean_slate
        scenario["aborted_missions"] = [mission.id for mission in aborted_missions]
        return scenario

    @app.get("/sim/map/warehouse.pgm")
    async def warehouse_map() -> FileResponse:
        path = Path("/opt/ros/humble/share/clearpath_nav2_demos/maps/warehouse.pgm")
        if not path.exists():
            raise HTTPException(status_code=404, detail="Clearpath warehouse map is not installed.")
        return FileResponse(path, media_type="image/x-portable-graymap")

    @app.get("/sim/map/current.pgm")
    async def current_map() -> FileResponse:
        path = runtime.gazebo.current_map_image_path()
        if path is None:
            raise HTTPException(
                status_code=404, detail="No active occupancy map image is available."
            )
        return FileResponse(path, media_type="image/x-portable-graymap")

    @app.get("/map/live")
    async def live_map() -> dict:
        latest_map = getattr(runtime.robot, "latest_occupancy_grid", lambda: None)()
        if latest_map is None:
            raise HTTPException(
                status_code=404, detail="No live occupancy grid has been received yet."
            )
        return {
            "map": latest_map,
            "frontiers": [item.model_dump(mode="json") for item in runtime.robot.frontiers()],
        }

    @app.get("/map/pointcloud")
    async def live_point_cloud() -> dict:
        latest_cloud = getattr(runtime.robot, "latest_point_cloud", lambda: None)()
        if latest_cloud is None:
            raise HTTPException(
                status_code=404, detail="No live 3D point cloud has been received yet."
            )
        return {"cloud": latest_cloud}

    @app.get("/semantic-map")
    async def semantic_map() -> dict:
        return runtime.semantic_map.snapshot()

    @app.get("/semantic-map/status")
    async def semantic_map_status() -> dict:
        return runtime.semantic_map.status()

    @app.post("/semantic-map/scan")
    async def semantic_map_scan(
        target_text: str = "semantic map",
        mission_id: str = "semantic_map",
        force: bool = True,
    ) -> dict:
        return await runtime.semantic_map.run_once(
            reason="api",
            mission_id=mission_id,
            target_text=target_text,
            force=force,
        )

    @app.get("/camera/latest.jpg")
    async def latest_camera() -> Response:
        image = runtime.robot.latest_camera_jpeg()
        if image is None:
            raise HTTPException(status_code=404, detail="No camera frame has been received yet.")
        return Response(
            content=image,
            media_type="image/jpeg",
            headers={"Cache-Control": "no-store, max-age=0"},
        )

    @app.post("/audio/transcribe")
    async def transcribe(
        audio: Annotated[UploadFile | None, File()] = None,
        transcript_hint: Annotated[str | None, Form()] = None,
    ) -> dict:
        audio_bytes = await audio.read() if audio else None
        return runtime.asr.transcribe(audio_bytes, transcript_hint).model_dump(mode="json")

    @app.get("/audio/status")
    async def audio_status() -> dict:
        return {
            "asr": runtime.asr.status(),
            "tts": runtime.tts.status(),
        }

    @app.post("/mission/start", response_model=MissionStartResponse)
    async def start_mission(request: MissionStartRequest) -> MissionStartResponse:
        if request.intent != "find_object":
            raise HTTPException(status_code=400, detail="Only find_object missions are supported.")
        parsed = runtime.command_parser.parse(request.transcript or f"find {request.target_text}")
        if not parsed.supported or parsed.intent is None:
            raise HTTPException(status_code=400, detail=parsed.reason)
        mission = await runtime.missions.start_find_object(
            parsed.intent,
            source=request.source,
            transcript=request.transcript,
            run_background=True,
        )
        return MissionStartResponse(mission_id=mission.id, state=mission.state)

    @app.get("/mission/{mission_id}")
    async def get_mission(mission_id: str) -> dict:
        mission = runtime.kg.missions.get(mission_id)
        if not mission:
            raise HTTPException(status_code=404, detail="Mission not found.")
        return mission.model_dump(mode="json")

    @app.post("/mission/{mission_id}/cancel")
    async def cancel_mission(mission_id: str) -> dict:
        return (await runtime.missions.cancel(mission_id)).model_dump(mode="json")

    @app.post("/mission/{mission_id}/pause")
    async def pause_mission(mission_id: str) -> dict:
        return (await runtime.missions.pause(mission_id)).model_dump(mode="json")

    @app.post("/mission/{mission_id}/resume")
    async def resume_mission(mission_id: str) -> dict:
        return (await runtime.missions.resume(mission_id)).model_dump(mode="json")

    @app.post("/joystick")
    async def joystick(command: JoystickCommand) -> dict:
        return (await runtime.robot.joystick(command)).model_dump(mode="json")

    @app.post("/estop/{active}")
    async def estop(active: bool) -> dict:
        return (await runtime.robot.estop(active)).model_dump(mode="json")

    @app.get("/kg")
    async def kg_snapshot() -> dict:
        return runtime.kg.snapshot()

    @app.post("/kg/events")
    async def kg_events(payload: dict) -> dict:
        if payload.get("event_type") != "object_observed":
            raise HTTPException(
                status_code=400, detail="Only object_observed events are supported."
            )
        from jackal_kg_agent.models import ObjectObservationEvent

        return runtime.kg.ingest_object_observation(ObjectObservationEvent.model_validate(payload))

    @app.get("/kg/search/last_seen")
    async def last_seen(target: str) -> dict:
        return {"results": runtime.kg.last_seen(target)}

    @app.get("/kg/mission/{mission_id}")
    async def kg_mission(mission_id: str) -> dict:
        if mission_id not in runtime.kg.missions:
            raise HTTPException(status_code=404, detail="Mission not found.")
        return runtime.kg.explain_mission(mission_id)

    @app.get("/kg/places")
    async def kg_places() -> dict:
        nodes = [
            node for node in runtime.kg.snapshot()["nodes"] if "Place" in node.get("labels", [])
        ]
        return {"places": nodes}

    @app.get("/kg/frontiers")
    async def kg_frontiers() -> dict:
        return {"frontiers": [item.model_dump(mode="json") for item in runtime.robot.frontiers()]}

    @app.get("/kg/explain/{mission_id}")
    async def kg_explain(mission_id: str) -> dict:
        if mission_id not in runtime.kg.missions:
            raise HTTPException(status_code=404, detail="Mission not found.")
        return runtime.kg.explain_mission(mission_id)

    @app.post("/perception/detect")
    async def detect(request: PerceptionDetectRequest) -> dict:
        return runtime.perception.detect_response(
            request.query,
            request.robot_pose_map or runtime.robot.state().pose,
            rgb_image_ref=request.rgb_image_ref,
        ).model_dump(mode="json")

    @app.post("/perception/verify")
    async def verify(payload: dict) -> dict:
        query = str(payload.get("query") or "").strip()
        candidate_payload = payload.get("candidate")
        if not query or not isinstance(candidate_payload, dict):
            raise HTTPException(status_code=400, detail="Expected query and candidate object.")
        candidate = ObjectCandidate.model_validate(candidate_payload)
        verified = await asyncio.to_thread(runtime.perception.verify_candidate, query, candidate)
        return verified.model_dump(mode="json")

    @app.get("/perception/status")
    async def perception_status() -> dict:
        status = getattr(runtime.perception, "status", lambda: {"mode": "unknown"})
        return status()

    @app.get("/vlm/status")
    async def vlm_status() -> dict:
        if runtime.vlm is None:
            return {"enabled": False, "mode": "none"}
        return {"enabled": True, **runtime.vlm.status()}

    @app.post("/vlm/warmup")
    async def vlm_warmup(wait: bool = False) -> dict:
        if runtime.vlm is None:
            raise HTTPException(status_code=404, detail="Persistent VLM service is not enabled.")
        return runtime.vlm.start_warmup(block=wait)

    @app.post("/tts/speak")
    async def tts(request: TTSRequest) -> dict:
        return runtime.tts.speak(request.text, request.voice).model_dump(mode="json")

    @app.get("/tts/audio/{audio_file}")
    async def tts_audio(audio_file: str) -> FileResponse:
        path = runtime.tts.audio_path(audio_file)
        if not path.exists():
            raise HTTPException(status_code=404, detail="Audio file not found.")
        return FileResponse(path, media_type="audio/wav", filename=audio_file)

    @app.post("/demo/run_find_object")
    async def demo_run(target_text: str = "red backpack") -> dict:
        mission = await runtime.run_demo(target_text)
        return {
            "mission": mission.model_dump(mode="json"),
            "kg": runtime.kg.snapshot(),
            "events": runtime.event_bus.history,
        }

    @app.websocket("/ws/events")
    async def ws_events(websocket: WebSocket) -> None:
        await websocket.accept()
        try:
            async for event in runtime.event_bus.subscribe():
                await websocket.send_text(json.dumps(event))
        except WebSocketDisconnect:
            return

    @app.websocket("/ws/state")
    async def ws_state(websocket: WebSocket) -> None:
        await websocket.accept()
        interval_s = max(0.05, float(os.getenv("JACKAL_WS_STATE_INTERVAL_S", "0.10")))
        try:
            while True:
                await websocket.send_json(
                    _robot_state_payload(runtime.robot, runtime.kg.missions.values())
                )
                await asyncio.sleep(interval_s)
        except WebSocketDisconnect:
            return

    return app


def _robot_state_payload(robot, missions) -> dict:
    state = robot.state().model_dump(mode="json")
    payload = {
        "type": "robot_state",
        **state,
        "missions": [
            mission.model_dump(mode="json")
            for mission in missions
            if mission.state not in {MissionState.FOUND, MissionState.FAILED}
        ],
    }
    scan_points = getattr(robot, "_latest_scan_points", None)
    if scan_points:
        payload["scan_points"] = scan_points
    pose_source = getattr(robot, "_authoritative_pose_source", None)
    if pose_source:
        payload["pose_source"] = pose_source
    odom_topic = getattr(robot, "_last_accepted_odom_topic", None)
    if odom_topic:
        payload["odom_topic"] = odom_topic
    return payload


def _clean_navigation_reset_enabled(runtime: AppRuntime, requested: bool | None) -> bool:
    # Resetting entire ROS services by process name is reserved for dedicated hosts.
    if runtime.profile != "gazebo" or requested is False:
        return False
    enabled = os.getenv("JACKAL_CLEAN_SCENARIO_RESET", "0").strip().lower()
    return enabled in {"1", "true", "yes", "on"}


async def _clear_runtime_memory(runtime: AppRuntime) -> dict:
    memory_reset: dict = {"enabled": True}
    clear_history = getattr(runtime.event_bus, "clear_history", None)
    if clear_history:
        clear_history()
        memory_reset["event_history"] = True
    reset_semantic = getattr(runtime.semantic_map, "reset", None)
    if reset_semantic:
        reset_semantic()
        memory_reset["semantic_map"] = True
    clear_kg = getattr(runtime.kg, "clear", None)
    if clear_kg:
        memory_reset["kg"] = await asyncio.to_thread(clear_kg)
    else:
        memory_reset["kg"] = None
    return memory_reset


def project_root() -> Path:
    return Path(__file__).resolve().parents[2]
