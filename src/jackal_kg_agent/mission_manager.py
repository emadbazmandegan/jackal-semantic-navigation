from __future__ import annotations

import asyncio
import os
import time
from contextlib import suppress
from dataclasses import dataclass
from typing import Any

from jackal_kg_agent.audio import PiperTTSService
from jackal_kg_agent.events import EventBus
from jackal_kg_agent.kg_memory import InMemoryKnowledgeGraph
from jackal_kg_agent.models import (
    Frontier,
    FrontierStatus,
    Mission,
    MissionIntent,
    MissionState,
    ObjectCandidate,
    ObjectObservationEvent,
    Pose,
)
from jackal_kg_agent.perception import PerceptionEngine
from jackal_kg_agent.planner import FrontierPlanner
from jackal_kg_agent.robot import SimulatedRobotAdapter
from jackal_kg_agent.time_utils import utc_now


@dataclass
class MissionRuntime:
    kg: InMemoryKnowledgeGraph
    robot: SimulatedRobotAdapter
    planner: FrontierPlanner
    perception: PerceptionEngine
    tts: PiperTTSService
    event_bus: EventBus
    semantic_map: Any | None = None


@dataclass(frozen=True)
class _NavigationResult:
    reached: bool
    found: ObjectCandidate | None = None


_TERMINAL_MISSION_STATES = {
    MissionState.FOUND,
    MissionState.FAILED,
    MissionState.ABORTED,
    MissionState.ERROR,
}


class MissionManager:
    def __init__(self, runtime: MissionRuntime) -> None:
        self.runtime = runtime
        self._mission_start_lock = asyncio.Lock()
        self._tasks: dict[str, asyncio.Task[Mission]] = {}
        self._cancel_requested: set[str] = set()
        self._vlm_planning_tasks: dict[str, asyncio.Task[dict[str, Any]]] = {}
        self._vlm_planning_inputs: dict[str, dict[str, Any]] = {}
        self._vlm_planning_operation_ids: dict[str, str] = {}
        self._vlm_planning_started_s: dict[str, float] = {}
        self._vlm_planning_last_result: dict[str, dict[str, Any]] = {}
        self._vlm_planning_last_notice_s: dict[str, float] = {}
        self._vlm_planning_call_counts: dict[str, int] = {}
        self._semantic_map_tasks: set[asyncio.Task[None]] = set()

    async def start_find_object(
        self,
        intent: MissionIntent,
        *,
        source: str = "api",
        transcript: str | None = None,
        run_background: bool = True,
    ) -> Mission:
        async with self._mission_start_lock:
            await self._abort_running_missions_for_new_start()
            mission = Mission(
                intent=intent.intent,
                target_text=intent.target_text,
                source=source,
                transcript=transcript,
                started_at=utc_now(),
            )
            self.runtime.kg.create_mission(mission)
            await self._set_state(mission.id, MissionState.MISSION_ACCEPTED)
            if run_background:
                self._tasks[mission.id] = asyncio.create_task(self._run_find_object(mission.id))
                return mission
        return await self._run_find_object(mission.id)

    async def wait(self, mission_id: str) -> Mission:
        task = self._tasks.get(mission_id)
        if not task:
            return self.runtime.kg.missions[mission_id]
        return await task

    async def stop_background_tasks(self) -> None:
        for task in list(self._semantic_map_tasks):
            task.cancel()
        if self._semantic_map_tasks:
            await asyncio.gather(*self._semantic_map_tasks, return_exceptions=True)
            self._semantic_map_tasks.clear()
        for task in list(self._vlm_planning_tasks.values()):
            if not task.done():
                task.cancel()
        if self._vlm_planning_tasks:
            await asyncio.gather(*self._vlm_planning_tasks.values(), return_exceptions=True)
            self._vlm_planning_tasks.clear()

    async def cancel(self, mission_id: str) -> Mission:
        self._cancel_requested.add(mission_id)
        await self.runtime.robot.cancel_navigation()
        task = self._tasks.get(mission_id)
        current_task = asyncio.current_task()
        if task is not None and task is not current_task and not task.done():
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task
        return await self._finish(
            mission_id,
            MissionState.ABORTED,
            result="aborted",
            notification="Mission aborted.",
        )

    async def pause(self, mission_id: str) -> Mission:
        await self.runtime.robot.cancel_navigation()
        return await self._set_state(mission_id, MissionState.PAUSED)

    async def resume(self, mission_id: str) -> Mission:
        mission = await self._set_state(mission_id, MissionState.EXPLORING)
        if mission_id not in self._tasks or self._tasks[mission_id].done():
            self._tasks[mission_id] = asyncio.create_task(self._run_find_object(mission_id))
        return mission

    async def abort_running_missions(
        self,
        *,
        result: str = "aborted",
        notification: str = "Mission aborted.",
    ) -> list[Mission]:
        aborted: list[Mission] = []
        active_tasks: list[tuple[str, asyncio.Task[Mission]]] = []
        for mission_id, task in list(self._tasks.items()):
            if task.done():
                self._tasks.pop(mission_id, None)
                continue
            active_tasks.append((mission_id, task))

        for mission_id, task in active_tasks:
            self._cancel_requested.add(mission_id)
            task.cancel()
            vlm_task = self._vlm_planning_tasks.pop(mission_id, None)
            if vlm_task is not None and not vlm_task.done():
                vlm_task.cancel()

        await self.runtime.robot.cancel_navigation()

        for mission_id, task in active_tasks:
            with suppress(asyncio.CancelledError):
                await task
            mission = self.runtime.kg.missions.get(mission_id)
            if mission and mission.state not in _TERMINAL_MISSION_STATES:
                aborted.append(
                    await self._finish(
                        mission_id,
                        MissionState.ABORTED,
                        result=result,
                        notification=notification,
                    )
                )
            self._tasks.pop(mission_id, None)
        return aborted

    async def _run_find_object(self, mission_id: str) -> Mission:
        mission = self.runtime.kg.missions[mission_id]
        deadline = time.monotonic() + float(os.getenv("JACKAL_MAX_MISSION_DURATION_S", "900"))
        start_pose = self.runtime.robot.state().pose
        max_distance_from_start = float(os.getenv("JACKAL_MAX_DISTANCE_FROM_START_M", "30"))
        try:
            await self._set_state(mission_id, MissionState.MAPPING_OR_LOCALIZING)
            await asyncio.sleep(0)
            await self._set_state(mission_id, MissionState.EXPLORING)
            await self._trigger_semantic_map_sample(
                mission_id,
                mission.target_text,
                reason="mission_initial_view",
                force=True,
            )

            initial_place_id = "current_view"
            initial_candidates = await self._detect_candidates(
                mission_id,
                mission.target_text,
                initial_place_id,
                phase="initial_view",
            )
            for candidate in initial_candidates:
                kg_update = self.runtime.kg.record_candidate(
                    mission_id=mission_id,
                    target_text=mission.target_text,
                    candidate=candidate,
                    place_id=initial_place_id,
                )
                await self._publish({"type": "kg_update", **kg_update})
            found = await self._verify_candidates(
                mission_id,
                mission.target_text,
                initial_candidates,
            )
            if found:
                self.runtime.kg.mark_place_searched(mission_id, initial_place_id)
                return await self._target_found(mission_id, found, initial_place_id)

            max_frontiers = int(os.getenv("JACKAL_MISSION_MAX_FRONTIERS", "12"))
            frontier_progress_retries: dict[str, int] = {}
            for _ in range(max_frontiers):
                if time.monotonic() > deadline:
                    await self.runtime.robot.cancel_navigation()
                    return await self._finish(
                        mission_id,
                        MissionState.FAILED,
                        result="timeout",
                        notification=f"I timed out while searching for the {mission.target_text}.",
                    )
                if mission_id in self._cancel_requested:
                    await self.runtime.robot.cancel_navigation()
                    return await self._finish(
                        mission_id,
                        MissionState.ABORTED,
                        result="aborted",
                        notification="Mission aborted.",
                    )

                candidate_frontiers = self.runtime.robot.frontiers()
                candidate_frontiers = await _estimate_frontier_costs(
                    self.runtime.robot,
                    candidate_frontiers,
                )
                candidate_frontiers = await self._filter_candidate_frontiers(
                    mission_id=mission_id,
                    target_text=mission.target_text,
                    frontiers=candidate_frontiers,
                    start_pose=start_pose,
                    max_distance_from_start=max_distance_from_start,
                )
                candidate_frontiers = _dedupe_coverage_regions(
                    candidate_frontiers,
                    self.runtime.robot.state().pose,
                )
                candidate_frontiers = _prioritize_coverage_sweep(
                    candidate_frontiers,
                    self.runtime.kg,
                    mission_id,
                )
                await self._publish(
                    {
                        "type": "frontier_candidates",
                        "mission_id": mission_id,
                        "count": len(candidate_frontiers),
                        "frontiers": [item.model_dump(mode="json") for item in candidate_frontiers],
                    }
                )
                frontier = self.runtime.planner.choose_frontier(
                    mission_id=mission_id,
                    target_text=mission.target_text,
                    robot_pose=self.runtime.robot.state().pose,
                    frontiers=candidate_frontiers,
                )
                frontier = await self._apply_vlm_planning_advice(
                    mission_id=mission_id,
                    target_text=mission.target_text,
                    frontier=frontier,
                    frontiers=candidate_frontiers,
                )
                if frontier is None:
                    break
                if start_pose.distance_xy(frontier.pose_map) > max_distance_from_start:
                    self.runtime.kg.mark_frontier(frontier.id, FrontierStatus.REJECTED)
                    self.runtime.kg.record_frontier_decision(
                        mission_id=mission_id,
                        frontier=frontier,
                        action="rejected",
                        target_text=mission.target_text,
                        robot_pose=self.runtime.robot.state().pose,
                        reason="outside max distance from mission start",
                    )
                    _mark_robot_frontier_status(
                        self.runtime.robot, frontier.id, FrontierStatus.REJECTED
                    )
                    await self._publish(
                        {
                            "type": "planner_decision",
                            "mission_id": mission_id,
                            "action": "reject_frontier_distance_limit",
                            "frontier_id": frontier.id,
                            "max_distance_from_start_m": max_distance_from_start,
                        }
                    )
                    continue

                await self._publish(
                    {
                        "type": "planner_decision",
                        "mission_id": mission_id,
                        "action": "navigate_to_frontier",
                        "frontier_id": frontier.id,
                        "score": frontier.last_score,
                        "score_breakdown": frontier.score_breakdown,
                        "frontier_type": frontier.frontier_type,
                        "path_cost": frontier.path_cost,
                        "nav2_reachable": frontier.nav2_reachable,
                        "safety_risk": frontier.safety_risk,
                        "semantic_novelty": frontier.semantic_novelty,
                        "kg_relevance": frontier.kg_relevance,
                        "target_prior": frontier.target_prior,
                        "viewpoint_quality": frontier.viewpoint_quality,
                    }
                )
                robot_pose = self.runtime.robot.state().pose
                if _is_near_frontier(robot_pose, frontier.pose_map):
                    await self._publish(
                        {
                            "type": "planner_decision",
                            "mission_id": mission_id,
                            "action": "scan_near_frontier",
                            "frontier_id": frontier.id,
                            "distance_m": round(robot_pose.distance_xy(frontier.pose_map), 3),
                        }
                    )
                    reached = True
                else:
                    navigation_start_pose = self.runtime.robot.state().pose
                    navigation_result = await self._navigate_to_frontier_with_recovery(
                        mission_id,
                        frontier,
                        deadline_s=deadline,
                    )
                    navigation_end_pose = self.runtime.robot.state().pose
                    if navigation_result.found is not None:
                        place_id = frontier.place_id or frontier.id
                        self.runtime.kg.mark_place_searched(mission_id, place_id)
                        self.runtime.kg.mark_frontier(frontier.id, FrontierStatus.VISITED)
                        self.runtime.kg.record_frontier_decision(
                            mission_id=mission_id,
                            frontier=frontier,
                            action="visited",
                            target_text=mission.target_text,
                            robot_pose=self.runtime.robot.state().pose,
                            reason="target candidate found during navigation",
                        )
                        _mark_robot_frontier_status(
                            self.runtime.robot,
                            frontier.id,
                            FrontierStatus.VISITED,
                        )
                        return await self._target_found(
                            mission_id,
                            navigation_result.found,
                            place_id or "unknown_place",
                        )
                    reached = navigation_result.reached
                if not reached:
                    unreachable_reason = (
                        "Nav2 or local navigation could not reach the selected goal"
                    )
                    if _should_retry_frontier_after_progress(
                        frontier,
                        navigation_start_pose,
                        navigation_end_pose,
                    ):
                        retry_count = frontier_progress_retries.get(frontier.id, 0) + 1
                        frontier_progress_retries[frontier.id] = retry_count
                        retry_limit = max(
                            0,
                            int(os.getenv("JACKAL_FRONTIER_PROGRESS_RETRY_LIMIT", "1")),
                        )
                        await self._publish(
                            {
                                "type": "planner_decision",
                                "mission_id": mission_id,
                                "action": "retry_frontier_after_progress",
                                "frontier_id": frontier.id,
                                "retry_count": retry_count,
                                "retry_limit": retry_limit,
                                "start_distance_m": round(
                                    navigation_start_pose.distance_xy(frontier.pose_map),
                                    3,
                                ),
                                "end_distance_m": round(
                                    navigation_end_pose.distance_xy(frontier.pose_map),
                                    3,
                                ),
                                "progress_m": round(
                                    navigation_start_pose.distance_xy(frontier.pose_map)
                                    - navigation_end_pose.distance_xy(frontier.pose_map),
                                    3,
                                ),
                            }
                        )
                        if retry_count <= retry_limit:
                            continue
                        unreachable_reason = (
                            "Frontier made partial progress but exceeded the progress retry limit"
                        )
                        await self._publish(
                            {
                                "type": "planner_decision",
                                "mission_id": mission_id,
                                "action": "frontier_progress_retry_limit_reached",
                                "frontier_id": frontier.id,
                                "retry_count": retry_count,
                                "retry_limit": retry_limit,
                            }
                        )
                    self.runtime.kg.mark_frontier(frontier.id, FrontierStatus.UNREACHABLE)
                    self.runtime.kg.record_frontier_decision(
                        mission_id=mission_id,
                        frontier=frontier,
                        action="unreachable",
                        target_text=mission.target_text,
                        robot_pose=self.runtime.robot.state().pose,
                        reason=unreachable_reason,
                    )
                    _mark_robot_frontier_status(
                        self.runtime.robot, frontier.id, FrontierStatus.UNREACHABLE
                    )
                    continue

                place_id = frontier.place_id or frontier.id
                await self._trigger_semantic_map_sample(
                    mission_id,
                    mission.target_text,
                    reason=f"frontier_reached:{frontier.id}",
                    force=True,
                )
                pre_scan_candidates = await self._detect_candidates(
                    mission_id,
                    mission.target_text,
                    frontier.id,
                    phase="pre_scan",
                )
                for candidate in pre_scan_candidates:
                    kg_update = self.runtime.kg.record_candidate(
                        mission_id=mission_id,
                        target_text=mission.target_text,
                        candidate=candidate,
                        place_id=place_id,
                    )
                    await self._publish({"type": "kg_update", **kg_update})
                found = await self._verify_candidates(
                    mission_id,
                    mission.target_text,
                    pre_scan_candidates,
                )
                if found:
                    self.runtime.kg.mark_place_searched(mission_id, place_id)
                    self.runtime.kg.mark_frontier(frontier.id, FrontierStatus.VISITED)
                    self.runtime.kg.record_frontier_decision(
                        mission_id=mission_id,
                        frontier=frontier,
                        action="visited",
                        target_text=mission.target_text,
                        robot_pose=self.runtime.robot.state().pose,
                        reason="target candidate found before active scan",
                    )
                    _mark_robot_frontier_status(
                        self.runtime.robot, frontier.id, FrontierStatus.VISITED
                    )
                    return await self._target_found(mission_id, found, place_id or "unknown_place")

                await self._set_state(mission_id, MissionState.SCANNING)
                scan_start = time.perf_counter()
                scan_degrees = _scan_degrees_for_frontier(frontier.id)
                if scan_degrees > 0:
                    await self.runtime.robot.active_scan(degrees=scan_degrees)
                scan_duration_s = time.perf_counter() - scan_start
                await self._publish(
                    {
                        "type": "active_scan",
                        "mission_id": mission_id,
                        "frontier_id": frontier.id,
                        "degrees": scan_degrees,
                        "duration_s": round(scan_duration_s, 3),
                    }
                )
                await self._trigger_semantic_map_sample(
                    mission_id,
                    mission.target_text,
                    reason=f"frontier_post_scan:{frontier.id}",
                    force=True,
                )
                candidates = await self._detect_candidates(
                    mission_id,
                    mission.target_text,
                    frontier.id,
                    phase="post_scan",
                )
                for candidate in candidates:
                    kg_update = self.runtime.kg.record_candidate(
                        mission_id=mission_id,
                        target_text=mission.target_text,
                        candidate=candidate,
                        place_id=place_id,
                    )
                    await self._publish({"type": "kg_update", **kg_update})
                found = await self._verify_candidates(mission_id, mission.target_text, candidates)
                self.runtime.kg.mark_place_searched(mission_id, place_id)
                self.runtime.kg.mark_frontier(frontier.id, FrontierStatus.VISITED)
                self.runtime.kg.record_frontier_decision(
                    mission_id=mission_id,
                    frontier=frontier,
                    action="visited",
                    target_text=mission.target_text,
                    robot_pose=self.runtime.robot.state().pose,
                    reason="frontier searched after active scan",
                )
                _mark_robot_frontier_status(self.runtime.robot, frontier.id, FrontierStatus.VISITED)
                if found:
                    return await self._target_found(mission_id, found, place_id or "unknown_place")

                await self._set_state(mission_id, MissionState.EXPLORING)

            return await self._finish(
                mission_id,
                MissionState.FAILED,
                result="not_found",
                notification=f"I could not find the {mission.target_text}.",
            )
        except Exception as exc:  # pragma: no cover - defensive mission boundary
            return await self._finish(
                mission_id,
                MissionState.ERROR,
                result="error",
                notification=f"Mission failed with error: {exc}",
                error=str(exc),
            )

    async def _navigate_to_frontier_with_recovery(
        self,
        mission_id: str,
        frontier: Frontier,
        *,
        deadline_s: float,
    ) -> _NavigationResult:
        await self._set_state(mission_id, MissionState.NAVIGATING_TO_FRONTIER)
        for attempt_index, goal_pose in enumerate(_frontier_recovery_goals(frontier.pose_map)):
            remaining_s = deadline_s - time.monotonic()
            if remaining_s <= 0:
                await self.runtime.robot.cancel_navigation()
                await self._publish(
                    {
                        "type": "planner_decision",
                        "mission_id": mission_id,
                        "action": "navigation_skipped_deadline",
                        "frontier_id": frontier.id,
                    }
                )
                return _NavigationResult(reached=False)
            action = "navigate_to_frontier"
            if attempt_index > 0:
                action = "navigate_to_frontier_recovery"
            await self._publish(
                {
                    "type": "planner_decision",
                    "mission_id": mission_id,
                    "action": action,
                    "frontier_id": frontier.id,
                    "attempt": attempt_index + 1,
                    "goal_pose": goal_pose.model_dump(mode="json"),
                    "remaining_mission_s": round(remaining_s, 3),
                }
            )
            nav_timeout_s = min(
                remaining_s,
                float(os.getenv("JACKAL_FRONTIER_NAVIGATION_TIMEOUT_S", str(remaining_s))),
            )
            reached = False
            found: ObjectCandidate | None = None
            nav_task = asyncio.create_task(
                self.runtime.robot.navigate_to_pose(
                    goal_pose,
                    f"{frontier.id}_attempt_{attempt_index + 1}",
                )
            )
            attempt_deadline_s = time.monotonic() + max(0.1, nav_timeout_s)
            perception_interval_s = float(
                os.getenv("JACKAL_NAVIGATION_PERCEPTION_INTERVAL_S", "4.0")
            )
            perception_enabled = _env_bool("JACKAL_NAVIGATION_PERCEPTION_ENABLED", default=True)
            next_perception_s = time.monotonic() + max(0.1, perception_interval_s)
            while not nav_task.done():
                now_s = time.monotonic()
                if now_s >= attempt_deadline_s:
                    break
                if perception_enabled and perception_interval_s > 0 and now_s >= next_perception_s:
                    found = await self._detect_and_verify_navigation_view(
                        mission_id=mission_id,
                        target_text=self.runtime.kg.missions[mission_id].target_text,
                        frontier=frontier,
                        attempt=attempt_index + 1,
                        phase="navigation",
                    )
                    if found is not None:
                        await self.runtime.robot.cancel_navigation()
                        nav_task.cancel()
                        with suppress(asyncio.CancelledError):
                            await nav_task
                        return _NavigationResult(reached=False, found=found)
                    await self._set_state(mission_id, MissionState.NAVIGATING_TO_FRONTIER)
                    next_perception_s = time.monotonic() + max(0.1, perception_interval_s)
                    continue
                wait_s = 0.2
                if perception_enabled and perception_interval_s > 0:
                    wait_s = min(wait_s, max(0.0, next_perception_s - now_s))
                wait_s = min(wait_s, max(0.0, attempt_deadline_s - now_s))
                await asyncio.wait({nav_task}, timeout=max(0.01, wait_s))

            if nav_task.done():
                try:
                    reached = bool(await nav_task)
                except asyncio.CancelledError:
                    reached = False
            else:
                await self.runtime.robot.cancel_navigation()
                nav_task.cancel()
                with suppress(asyncio.CancelledError):
                    await nav_task
                await self._publish(
                    {
                        "type": "planner_decision",
                        "mission_id": mission_id,
                        "action": "navigation_attempt_timeout",
                        "frontier_id": frontier.id,
                        "attempt": attempt_index + 1,
                        "timeout_s": round(nav_timeout_s, 3),
                    }
                )
                reached = False
            if reached:
                return _NavigationResult(reached=True)

            robot_pose = self.runtime.robot.state().pose
            if _is_near_frontier(robot_pose, frontier.pose_map):
                await self._publish(
                    {
                        "type": "planner_decision",
                        "mission_id": mission_id,
                        "action": "accept_recovery_near_frontier",
                        "frontier_id": frontier.id,
                        "distance_m": round(robot_pose.distance_xy(frontier.pose_map), 3),
                    }
                )
                return _NavigationResult(reached=True)

            if perception_enabled and perception_interval_s > 0:
                found = await self._detect_and_verify_navigation_view(
                    mission_id=mission_id,
                    target_text=self.runtime.kg.missions[mission_id].target_text,
                    frontier=frontier,
                    attempt=attempt_index + 1,
                    phase="navigation_failed_view",
                )
                if found is not None:
                    return _NavigationResult(reached=False, found=found)
                await self._set_state(mission_id, MissionState.NAVIGATING_TO_FRONTIER)

        return _NavigationResult(reached=False)

    async def _detect_and_verify_navigation_view(
        self,
        *,
        mission_id: str,
        target_text: str,
        frontier: Frontier,
        attempt: int,
        phase: str,
    ) -> ObjectCandidate | None:
        place_id = frontier.place_id or frontier.id
        candidates = await self._detect_candidates(
            mission_id,
            target_text,
            frontier.id,
            phase=f"{phase}_attempt_{attempt}",
        )
        for candidate in candidates:
            kg_update = self.runtime.kg.record_candidate(
                mission_id=mission_id,
                target_text=target_text,
                candidate=candidate,
                place_id=place_id,
            )
            await self._publish({"type": "kg_update", **kg_update})
        return await self._verify_candidates(mission_id, target_text, candidates)

    async def _filter_candidate_frontiers(
        self,
        *,
        mission_id: str,
        target_text: str,
        frontiers: list[Frontier],
        start_pose: Pose,
        max_distance_from_start: float,
    ) -> list[Frontier]:
        filtered: list[Frontier] = []
        robot_pose = self.runtime.robot.state().pose
        skip_unreachable = _env_bool("JACKAL_SKIP_NAV2_UNREACHABLE_FRONTIERS", default=True)
        require_nav2_reachable = _env_bool(
            "JACKAL_REQUIRE_NAV2_REACHABLE_FRONTIERS",
            default=True,
        ) and any(frontier.nav2_reachable is not None for frontier in frontiers)
        max_goal_distance = float(
            os.getenv(
                "JACKAL_MAX_FRONTIER_GOAL_DISTANCE_M",
                os.getenv("JACKAL_MAX_DISTANCE_FROM_START_M", "45.0"),
            )
        )
        for frontier in frontiers:
            distance_from_start = start_pose.distance_xy(frontier.pose_map)
            distance_from_robot = robot_pose.distance_xy(frontier.pose_map)
            if distance_from_start > max_distance_from_start:
                self.runtime.kg.upsert_frontier(frontier)
                self.runtime.kg.mark_frontier(frontier.id, FrontierStatus.REJECTED)
                self.runtime.kg.record_frontier_decision(
                    mission_id=mission_id,
                    frontier=frontier,
                    action="rejected",
                    target_text=target_text,
                    robot_pose=self.runtime.robot.state().pose,
                    reason="outside max distance from mission start",
                )
                _mark_robot_frontier_status(
                    self.runtime.robot, frontier.id, FrontierStatus.REJECTED
                )
                await self._publish(
                    {
                        "type": "planner_decision",
                        "mission_id": mission_id,
                        "action": "reject_frontier_distance_limit",
                        "frontier_id": frontier.id,
                        "distance_from_start_m": round(distance_from_start, 3),
                        "max_distance_from_start_m": max_distance_from_start,
                    }
                )
                continue
            if max_goal_distance > 0 and distance_from_robot > max_goal_distance:
                self.runtime.kg.upsert_frontier(frontier)
                self.runtime.kg.mark_frontier(frontier.id, FrontierStatus.REJECTED)
                self.runtime.kg.record_frontier_decision(
                    mission_id=mission_id,
                    frontier=frontier,
                    action="rejected",
                    target_text=target_text,
                    robot_pose=robot_pose,
                    reason="outside max distance from current robot pose",
                )
                _mark_robot_frontier_status(
                    self.runtime.robot, frontier.id, FrontierStatus.REJECTED
                )
                await self._publish(
                    {
                        "type": "planner_decision",
                        "mission_id": mission_id,
                        "action": "reject_frontier_goal_distance_limit",
                        "frontier_id": frontier.id,
                        "distance_from_robot_m": round(distance_from_robot, 3),
                        "max_goal_distance_m": max_goal_distance,
                    }
                )
                continue
            if skip_unreachable and frontier.nav2_reachable is False:
                self.runtime.kg.upsert_frontier(frontier)
                self.runtime.kg.mark_frontier(frontier.id, FrontierStatus.UNREACHABLE)
                self.runtime.kg.record_frontier_decision(
                    mission_id=mission_id,
                    frontier=frontier,
                    action="unreachable",
                    target_text=target_text,
                    robot_pose=self.runtime.robot.state().pose,
                    reason="Nav2 ComputePathToPose reported no path during frontier scoring",
                )
                _mark_robot_frontier_status(
                    self.runtime.robot,
                    frontier.id,
                    FrontierStatus.UNREACHABLE,
                )
                await self._publish(
                    {
                        "type": "planner_decision",
                        "mission_id": mission_id,
                        "action": "reject_frontier_nav2_unreachable",
                        "frontier_id": frontier.id,
                        "path_cost": frontier.path_cost,
                    }
                )
                continue
            if require_nav2_reachable and frontier.nav2_reachable is not True:
                self.runtime.kg.upsert_frontier(frontier)
                self.runtime.kg.mark_frontier(frontier.id, FrontierStatus.REJECTED)
                self.runtime.kg.record_frontier_decision(
                    mission_id=mission_id,
                    frontier=frontier,
                    action="rejected",
                    target_text=target_text,
                    robot_pose=robot_pose,
                    reason="frontier was not validated by Nav2 path scoring",
                )
                _mark_robot_frontier_status(
                    self.runtime.robot, frontier.id, FrontierStatus.REJECTED
                )
                await self._publish(
                    {
                        "type": "planner_decision",
                        "mission_id": mission_id,
                        "action": "reject_frontier_nav2_unvalidated",
                        "frontier_id": frontier.id,
                        "path_cost": frontier.path_cost,
                    }
                )
                continue
            filtered.append(frontier)
        if not filtered and _env_bool("JACKAL_FRONTIER_SENSOR_RECOVERY_ENABLED", default=True):
            filtered = await self._sensor_recovery_frontiers(
                mission_id=mission_id,
                target_text=target_text,
                start_pose=start_pose,
                max_distance_from_start=max_distance_from_start,
                max_goal_distance=max_goal_distance,
            )
        return filtered

    async def _sensor_recovery_frontiers(
        self,
        *,
        mission_id: str,
        target_text: str,
        start_pose: Pose,
        max_distance_from_start: float,
        max_goal_distance: float,
    ) -> list[Frontier]:
        recovery_provider = getattr(self.runtime.robot, "recovery_frontiers", None)
        if recovery_provider is None:
            return []
        recovery_frontiers = recovery_provider()
        if not recovery_frontiers:
            return []
        recovery_frontiers = await _estimate_frontier_costs(self.runtime.robot, recovery_frontiers)
        robot_pose = self.runtime.robot.state().pose
        filtered: list[Frontier] = []
        allow_local_control = _env_bool("JACKAL_SENSOR_RECOVERY_ALLOW_LOCAL_CONTROL", default=True)
        max_local_control_m = float(os.getenv("JACKAL_SENSOR_RECOVERY_MAX_LOCAL_CONTROL_M", "2.0"))
        for frontier in recovery_frontiers:
            if start_pose.distance_xy(frontier.pose_map) > max_distance_from_start:
                continue
            if (
                max_goal_distance > 0
                and robot_pose.distance_xy(frontier.pose_map) > max_goal_distance
            ):
                continue
            distance_from_robot = robot_pose.distance_xy(frontier.pose_map)
            local_control_allowed = (
                allow_local_control
                and frontier.nav2_reachable is False
                and distance_from_robot <= max_local_control_m
                and frontier.frontier_type in {"lidar_viewpoint", "fallback_local_spoke"}
            )
            if frontier.nav2_reachable is False and not local_control_allowed:
                continue
            copy = frontier.model_copy(deep=True)
            copy.id = f"sensor_recovery_{copy.id}"
            copy.frontier_type = f"sensor_recovery_{copy.frontier_type}"
            copy.metadata = {
                **copy.metadata,
                "source": copy.metadata.get("source", "sensor_recovery"),
                "recovery_reason": "all SLAM/costmap frontiers failed filtering",
                "local_control_allowed": local_control_allowed,
            }
            filtered.append(copy)
        await self._publish(
            {
                "type": "planner_decision",
                "mission_id": mission_id,
                "action": "sensor_recovery_frontiers",
                "target_text": target_text,
                "count": len(filtered),
                "frontiers": [item.model_dump(mode="json") for item in filtered],
            }
        )
        return filtered

    async def _apply_vlm_planning_advice(
        self,
        *,
        mission_id: str,
        target_text: str,
        frontier: Frontier | None,
        frontiers: list[Frontier],
    ) -> Frontier | None:
        if not _env_bool("JACKAL_VLM_PLANNING_ENABLED", default=False):
            return frontier
        advisor = getattr(self.runtime.perception, "plan_next_frontier", None)
        if advisor is None:
            return frontier

        robot_pose = self.runtime.robot.state().pose
        open_frontiers = [item for item in frontiers if item.status == FrontierStatus.OPEN]
        for candidate in open_frontiers:
            self.runtime.planner.score_frontier(
                mission_id,
                target_text,
                robot_pose,
                candidate,
            )
        open_frontiers.sort(key=lambda item: item.last_score or 0.0, reverse=True)
        bounded_frontiers = open_frontiers[
            : int(os.getenv("JACKAL_VLM_PLANNING_MAX_FRONTIERS", "8"))
        ]
        if not bounded_frontiers:
            return frontier

        max_calls = int(os.getenv("JACKAL_VLM_PLANNING_MAX_CALLS_PER_MISSION", "0"))
        call_count = self._vlm_planning_call_counts.get(mission_id, 0)
        if max_calls > 0 and call_count >= max_calls:
            return frontier

        timeout_s = float(os.getenv("JACKAL_VLM_PLANNING_TIMEOUT_S", "8.0"))
        signature = _vlm_planning_signature(target_text, robot_pose, bounded_frontiers)
        cache_ttl_s = float(os.getenv("JACKAL_VLM_PLANNING_CACHE_TTL_S", "20.0"))
        cached = self._vlm_planning_last_result.get(mission_id)
        if (
            cached
            and cached.get("signature") == signature
            and time.monotonic() - float(cached.get("completed_at_s", 0.0)) <= cache_ttl_s
        ):
            advice = dict(cached.get("advice") or {})
            if advice.get("status") == "ok":
                return await self._apply_vlm_frontier_choice(
                    mission_id=mission_id,
                    target_text=target_text,
                    frontier=frontier,
                    bounded_frontiers=bounded_frontiers,
                    robot_pose=robot_pose,
                    advice=advice,
                )
            return frontier

        task = self._vlm_planning_tasks.get(mission_id)
        if task is not None:
            if not task.done():
                await self._publish_vlm_planning_in_flight_notice(
                    mission_id=mission_id,
                    frontier=frontier,
                    timeout_s=timeout_s,
                )
                return frontier

            planner_input = self._vlm_planning_inputs.get(mission_id, {})
            operation_id = self._vlm_planning_operation_ids.get(mission_id)
            advice = self._consume_vlm_planning_task(mission_id, signature)
            await self._publish_vlm_planning_result(
                mission_id=mission_id,
                frontier=frontier,
                advice=advice,
                planner_input=planner_input,
                operation_id=operation_id,
            )
            return await self._apply_vlm_frontier_choice(
                mission_id=mission_id,
                target_text=target_text,
                frontier=frontier,
                bounded_frontiers=bounded_frontiers,
                robot_pose=robot_pose,
                advice=advice,
            )

        operation_id = f"{mission_id}:planner:{int(time.time() * 1000)}"
        planner_input = {
            "target_text": target_text,
            "robot_pose": robot_pose.model_dump(mode="json"),
            "heuristic_frontier_id": frontier.id if frontier else None,
            "frontiers": [_frontier_debug_payload(item) for item in bounded_frontiers],
            "timeout_s": timeout_s,
            "single_flight": True,
        }
        vlm_start_s = time.monotonic()
        self._vlm_planning_inputs[mission_id] = planner_input
        self._vlm_planning_operation_ids[mission_id] = operation_id
        self._vlm_planning_started_s[mission_id] = vlm_start_s
        self._vlm_planning_last_notice_s[mission_id] = vlm_start_s
        self._vlm_planning_call_counts[mission_id] = call_count + 1
        await self._publish(
            {
                "type": "vlm_debug",
                "operation_id": operation_id,
                "operation": "planner",
                "status": "running",
                "mission_id": mission_id,
                "timestamp": utc_now(),
                "input": planner_input,
            }
        )
        if _env_bool("JACKAL_VLM_PLANNING_SYNC", default=False):
            try:
                advice = advisor(
                    query=target_text,
                    robot_pose=robot_pose,
                    frontiers=bounded_frontiers,
                )
            except Exception as exc:  # pragma: no cover - model runtime boundary
                advice = {"status": "error", "reason": f"Gemma planner failed: {exc}"}
            self._vlm_planning_last_result[mission_id] = {
                "signature": signature,
                "advice": advice,
                "completed_at_s": time.monotonic(),
            }
            await self._publish_vlm_planning_result(
                mission_id=mission_id,
                frontier=frontier,
                advice=advice,
                planner_input=planner_input,
                operation_id=operation_id,
            )
            return await self._apply_vlm_frontier_choice(
                mission_id=mission_id,
                target_text=target_text,
                frontier=frontier,
                bounded_frontiers=bounded_frontiers,
                robot_pose=robot_pose,
                advice=advice,
            )
        task = asyncio.create_task(
            asyncio.to_thread(
                advisor,
                query=target_text,
                robot_pose=robot_pose,
                frontiers=bounded_frontiers,
            )
        )
        self._vlm_planning_tasks[mission_id] = task

        done, _pending = await asyncio.wait({task}, timeout=timeout_s)
        if not done:
            advice = {
                "status": "in_flight",
                "reason": (
                    f"Gemma planner is still running after {timeout_s:.1f}s; "
                    "continuing with heuristic frontier and suppressing duplicate planner calls."
                ),
                "operation_id": operation_id,
            }
            self._vlm_planning_last_notice_s[mission_id] = time.monotonic()
            await self._publish_vlm_planning_result(
                mission_id=mission_id,
                frontier=frontier,
                advice=advice,
            )
            return frontier

        planner_input = self._vlm_planning_inputs.get(mission_id, {})
        operation_id = self._vlm_planning_operation_ids.get(mission_id)
        advice = self._consume_vlm_planning_task(mission_id, signature)
        await self._publish_vlm_planning_result(
            mission_id=mission_id,
            frontier=frontier,
            advice=advice,
            planner_input=planner_input,
            operation_id=operation_id,
        )
        return await self._apply_vlm_frontier_choice(
            mission_id=mission_id,
            target_text=target_text,
            frontier=frontier,
            bounded_frontiers=bounded_frontiers,
            robot_pose=robot_pose,
            advice=advice,
        )

    async def _apply_vlm_frontier_choice(
        self,
        *,
        mission_id: str,
        target_text: str,
        frontier: Frontier | None,
        bounded_frontiers: list[Frontier],
        robot_pose: Pose,
        advice: dict[str, Any],
    ) -> Frontier | None:
        if advice.get("status") != "ok":
            return frontier
        semantic_labels = advice.get("semantic_labels")
        if isinstance(semantic_labels, dict):
            kg_update = self.runtime.kg.record_semantic_observation(
                mission_id=mission_id,
                viewpoint_id=f"vp_{mission_id}_planner",
                robot_pose=robot_pose,
                labels=semantic_labels,
                source=str(advice.get("model", "vlm_planner")),
                confidence=float(advice.get("confidence", 0.0) or 0.0),
            )
            await self._publish({"type": "kg_update", **kg_update})
        min_confidence = float(os.getenv("JACKAL_VLM_PLANNING_MIN_CONFIDENCE", "0.55"))
        if float(advice.get("confidence", 0.0) or 0.0) < min_confidence:
            return frontier
        chosen_id = advice.get("frontier_id")
        chosen = next((item for item in bounded_frontiers if item.id == chosen_id), None)
        if chosen is not None:
            chosen.semantic_novelty = max(
                chosen.semantic_novelty,
                float(advice.get("semantic_novelty", 0.0) or 0.0),
            )
            chosen.kg_relevance = max(
                chosen.kg_relevance,
                float(advice.get("kg_relevance", 0.0) or 0.0),
            )
            chosen.decision_reason = str(
                advice.get("reason", chosen.decision_reason or "VLM planner advice")
            )
            self.runtime.planner.score_frontier(
                mission_id,
                target_text,
                robot_pose,
                chosen,
            )
            kg_update = self.runtime.kg.record_frontier_decision(
                mission_id=mission_id,
                frontier=chosen,
                action="selected",
                target_text=target_text,
                robot_pose=robot_pose,
                reason=f"VLM planner advice: {chosen.decision_reason}",
            )
            await self._publish({"type": "kg_update", **kg_update})
        return chosen or frontier

    def _consume_vlm_planning_task(self, mission_id: str, signature: str) -> dict[str, Any]:
        task = self._vlm_planning_tasks.pop(mission_id, None)
        started_s = self._vlm_planning_started_s.pop(mission_id, time.monotonic())
        self._vlm_planning_inputs.pop(mission_id, None)
        operation_id = self._vlm_planning_operation_ids.pop(mission_id, None)
        self._vlm_planning_last_notice_s.pop(mission_id, None)
        try:
            if task is None:
                advice = {"status": "error", "reason": "No VLM planner task was available."}
            else:
                advice = task.result()
                if not isinstance(advice, dict):
                    advice = {
                        "status": "error",
                        "reason": f"VLM planner returned non-dict response: {type(advice).__name__}",
                    }
        except asyncio.CancelledError:
            advice = {"status": "cancelled", "reason": "VLM planner task was cancelled."}
        except Exception as exc:  # pragma: no cover - local model runtime boundary
            advice = {"status": "error", "reason": str(exc)}
        advice = dict(advice)
        if operation_id:
            advice.setdefault("operation_id", operation_id)
        advice.setdefault("latency_ms", round((time.monotonic() - started_s) * 1000, 3))
        self._vlm_planning_last_result[mission_id] = {
            "signature": signature,
            "completed_at_s": time.monotonic(),
            "advice": advice,
        }
        return advice

    async def _publish_vlm_planning_in_flight_notice(
        self,
        *,
        mission_id: str,
        frontier: Frontier | None,
        timeout_s: float,
    ) -> None:
        now_s = time.monotonic()
        notice_interval_s = float(os.getenv("JACKAL_VLM_PLANNING_BUSY_NOTICE_INTERVAL_S", "5.0"))
        last_notice_s = self._vlm_planning_last_notice_s.get(mission_id, 0.0)
        if now_s - last_notice_s < notice_interval_s:
            return
        self._vlm_planning_last_notice_s[mission_id] = now_s
        started_s = self._vlm_planning_started_s.get(mission_id, now_s)
        operation_id = self._vlm_planning_operation_ids.get(mission_id, f"{mission_id}:planner")
        planner_input = self._vlm_planning_inputs.get(mission_id, {})
        advice = {
            "status": "in_flight",
            "reason": "VLM planner request already in flight; using heuristic frontier for this cycle.",
            "operation_id": operation_id,
            "elapsed_s": round(now_s - started_s, 3),
            "timeout_s": timeout_s,
        }
        await self._publish_vlm_planning_result(
            mission_id=mission_id,
            frontier=frontier,
            advice=advice,
            planner_input=planner_input,
            operation_id=operation_id,
        )

    async def _publish_vlm_planning_result(
        self,
        *,
        mission_id: str,
        frontier: Frontier | None,
        advice: dict[str, Any],
        planner_input: dict[str, Any] | None = None,
        operation_id: str | None = None,
    ) -> None:
        operation_id = operation_id or self._vlm_planning_operation_ids.get(
            mission_id,
            str(advice.get("operation_id") or f"{mission_id}:planner"),
        )
        planner_input = (
            planner_input
            if planner_input is not None
            else self._vlm_planning_inputs.get(mission_id, {})
        )
        latency_ms = advice.get("latency_ms")
        await self._publish(
            {
                "type": "vlm_debug",
                "operation_id": operation_id,
                "operation": "planner",
                "status": str(advice.get("status", "done")),
                "mission_id": mission_id,
                "timestamp": utc_now(),
                "latency_ms": latency_ms,
                "input": planner_input,
                "output": advice,
            }
        )
        await self._publish(
            {
                "type": "vlm_planner_advice",
                "mission_id": mission_id,
                "advice": advice,
                "heuristic_frontier_id": frontier.id if frontier else None,
            }
        )

    async def _detect_candidates(
        self,
        mission_id: str,
        target_text: str,
        frontier_id: str,
        *,
        phase: str,
    ) -> list[ObjectCandidate]:
        perception_start = time.perf_counter()
        candidates = await asyncio.to_thread(
            self.runtime.perception.detect,
            target_text,
            self.runtime.robot.state().pose,
        )
        perception_latency_ms = (time.perf_counter() - perception_start) * 1000
        await self._publish(
            {
                "type": "perception_latency",
                "mission_id": mission_id,
                "frontier_id": frontier_id,
                "phase": phase,
                "latency_ms": round(perception_latency_ms, 3),
            }
        )
        await self._publish(
            {
                "type": "candidate_detections",
                "mission_id": mission_id,
                "frontier_id": frontier_id,
                "phase": phase,
                "count": len(candidates),
                "candidates": [item.model_dump(mode="json") for item in candidates],
            }
        )
        return candidates

    async def _verify_candidates(
        self,
        mission_id: str,
        target_text: str,
        candidates: list[ObjectCandidate],
    ) -> ObjectCandidate | None:
        if not candidates:
            return None
        await self._set_state(mission_id, MissionState.VERIFYING_CANDIDATE)
        max_candidates = int(getattr(self.runtime.perception, "max_candidates_per_scan", 3))
        verify_timeout_s = float(os.getenv("JACKAL_VLM_VERIFY_TIMEOUT_S", "35"))
        min_vlm_candidate_confidence = float(
            os.getenv("JACKAL_VLM_VERIFY_MIN_CANDIDATE_CONFIDENCE", "0.0")
        )
        for candidate in candidates[:max_candidates]:
            if mission_id in self._cancel_requested:
                return None
            verified = None
            if not _found_policy_requires_vlm():
                verified = _fast_accept_candidate(target_text, candidate)
            if verified is not None:
                kg_update = self.runtime.kg.record_candidate_verification(
                    mission_id=mission_id,
                    candidate=verified,
                )
                await self._publish({"type": "kg_update", **kg_update})
                await self._publish(
                    {
                        "type": "candidate_verified",
                        "mission_id": mission_id,
                        "candidate": verified.model_dump(mode="json"),
                    }
                )
                if _candidate_meets_found_policy(verified):
                    return verified
                continue
            if candidate.confidence < min_vlm_candidate_confidence:
                verified = _skipped_low_confidence_candidate(
                    candidate,
                    min_confidence=min_vlm_candidate_confidence,
                )
                kg_update = self.runtime.kg.record_candidate_verification(
                    mission_id=mission_id,
                    candidate=verified,
                )
                await self._publish({"type": "kg_update", **kg_update})
                await self._publish(
                    {
                        "type": "candidate_verified",
                        "mission_id": mission_id,
                        "candidate": verified.model_dump(mode="json"),
                    }
                )
                continue
            candidate_for_vlm = candidate.model_copy(deep=True)
            operation_id = f"{mission_id}:verify:{candidate.candidate_id}:{int(time.time() * 1000)}"
            verifier_input = {
                "target_text": target_text,
                "candidate": _candidate_debug_payload(candidate_for_vlm),
                "timeout_s": verify_timeout_s,
            }
            await self._publish(
                {
                    "type": "vlm_debug",
                    "operation_id": operation_id,
                    "operation": "verifier",
                    "status": "running",
                    "mission_id": mission_id,
                    "timestamp": utc_now(),
                    "input": verifier_input,
                }
            )
            vlm_start = time.perf_counter()
            verify_task = asyncio.create_task(
                asyncio.to_thread(
                    self.runtime.perception.verify_candidate,
                    target_text,
                    candidate_for_vlm,
                )
            )
            try:
                if verify_timeout_s > 0:
                    verified = await asyncio.wait_for(
                        asyncio.shield(verify_task),
                        timeout=verify_timeout_s,
                    )
                else:
                    verified = await verify_task
            except asyncio.TimeoutError:
                if _env_bool("JACKAL_VLM_VERIFY_WAIT_ON_TIMEOUT", default=True):
                    await self._publish(
                        {
                            "type": "vlm_debug",
                            "operation_id": operation_id,
                            "operation": "verifier",
                            "status": "soft_timeout_waiting",
                            "mission_id": mission_id,
                            "timestamp": utc_now(),
                            "latency_ms": round((time.perf_counter() - vlm_start) * 1000, 3),
                            "input": verifier_input,
                            "message": (
                                "Gemma verification exceeded the soft timeout; waiting for "
                                "the resident model result to avoid orphaned VLM work."
                            ),
                        }
                    )
                    verified = await verify_task
                else:
                    verified = _vlm_timeout_candidate(target_text, candidate, verify_timeout_s)
            vlm_latency_ms = (time.perf_counter() - vlm_start) * 1000
            await self._publish(
                {
                    "type": "vlm_debug",
                    "operation_id": operation_id,
                    "operation": "verifier",
                    "status": str(verified.verification.get("status", "done")),
                    "mission_id": mission_id,
                    "timestamp": utc_now(),
                    "latency_ms": round(vlm_latency_ms, 3),
                    "input": verifier_input,
                    "output": _verification_debug_payload(verified),
                }
            )
            kg_update = self.runtime.kg.record_candidate_verification(
                mission_id=mission_id,
                candidate=verified,
            )
            await self._publish({"type": "kg_update", **kg_update})
            await self._publish(
                {
                    "type": "candidate_verified",
                    "mission_id": mission_id,
                    "candidate": verified.model_dump(mode="json"),
                }
            )
            if _candidate_meets_found_policy(verified):
                return verified
        return None

    async def _target_found(
        self,
        mission_id: str,
        candidate: ObjectCandidate,
        place_id: str,
    ) -> Mission:
        mission = self.runtime.kg.missions[mission_id]
        await self.runtime.robot.cancel_navigation()
        await self.runtime.robot.publish_zero_velocity()
        pose = candidate.map_pose or self.runtime.robot.state().pose
        pose_quality = str(candidate.attributes.get("pose_quality", "approximate"))
        event = ObjectObservationEvent(
            timestamp=utc_now(),
            mission_id=mission_id,
            robot_id=self.runtime.robot.state().robot_id,
            place_id=place_id,
            viewpoint_id=f"vp_{mission_id}",
            sensor_id="camera_0",
            robot_pose_map=self.runtime.robot.state().pose,
            object={
                "object_id": _canonical_object_id(mission.target_text, candidate),
                "label": candidate.label,
                "category": candidate.category,
                "confidence": candidate.confidence,
                "pose_map": pose.model_dump(mode="json"),
                "pose_quality": (
                    "depth_projected"
                    if candidate.map_pose and pose_quality == "depth_projected"
                    else "approximate"
                ),
                "attributes": candidate.attributes,
            },
            evidence={
                "candidate_id": candidate.candidate_id,
                "detector": candidate.model,
                "image_ref": candidate.image_crop_ref,
                "vlm_reason": candidate.verification.get("vlm_answer", {}).get("reason"),
            },
        )
        kg_update = self.runtime.kg.ingest_object_observation(event)
        await self._publish({"type": "kg_update", **kg_update})

        message = f"I found the {mission.target_text} in {place_id.replace('_', ' ')}."
        await self._set_state(mission_id, MissionState.NOTIFYING_USER)
        tts = self.runtime.tts.speak(message)
        await self._publish(
            {
                "type": "target_found",
                "target": mission.target_text,
                "object_id": event.object["object_id"],
                "confidence": candidate.confidence,
                "place_id": place_id,
                "pose": pose.model_dump(mode="json"),
                "message": message,
                "audio_url": tts.audio_url,
            }
        )
        return await self._finish(
            mission_id,
            MissionState.FOUND,
            result="found",
            found_object_id=event.object["object_id"],
            notification=message,
            tts_audio_url=tts.audio_url,
        )

    async def _set_state(self, mission_id: str, state: MissionState) -> Mission:
        mission = self.runtime.kg.update_mission(mission_id, state)
        await self._publish(
            {
                "type": "mission_state",
                "mission_id": mission_id,
                "state": state.value,
                "target": mission.target_text,
            }
        )
        return mission

    async def _finish(
        self,
        mission_id: str,
        state: MissionState,
        *,
        result: str,
        notification: str,
        found_object_id: str | None = None,
        tts_audio_url: str | None = None,
        error: str | None = None,
    ) -> Mission:
        self._tasks.pop(mission_id, None)
        self._cancel_requested.discard(mission_id)
        task = self._vlm_planning_tasks.pop(mission_id, None)
        if task is not None and not task.done():
            task.cancel()
        for semantic_task in list(self._semantic_map_tasks):
            if not semantic_task.done():
                semantic_task.cancel()
        self._semantic_map_tasks.clear()
        self._vlm_planning_inputs.pop(mission_id, None)
        self._vlm_planning_operation_ids.pop(mission_id, None)
        self._vlm_planning_started_s.pop(mission_id, None)
        self._vlm_planning_last_notice_s.pop(mission_id, None)
        mission = self.runtime.kg.update_mission(
            mission_id,
            state,
            result=result,
            found_object_id=found_object_id,
            notification=notification,
            tts_audio_url=tts_audio_url,
            error=error,
            ended_at=utc_now(),
        )
        await self._publish(
            {
                "type": "mission_state",
                "mission_id": mission_id,
                "state": state.value,
                "target": mission.target_text,
                "result": result,
                "message": notification,
            }
        )
        return mission

    async def _abort_running_missions_for_new_start(self) -> None:
        active_tasks: list[tuple[str, asyncio.Task[Mission]]] = []
        for mission_id, task in list(self._tasks.items()):
            if task.done():
                self._tasks.pop(mission_id, None)
                continue
            active_tasks.append((mission_id, task))
        if not active_tasks:
            return

        for mission_id, task in active_tasks:
            self._cancel_requested.add(mission_id)
            task.cancel()
            vlm_task = self._vlm_planning_tasks.pop(mission_id, None)
            if vlm_task is not None and not vlm_task.done():
                vlm_task.cancel()
        await self.runtime.robot.cancel_navigation()

        for mission_id, task in active_tasks:
            with suppress(asyncio.CancelledError):
                await task
            mission = self.runtime.kg.missions.get(mission_id)
            if mission and mission.state not in _TERMINAL_MISSION_STATES:
                await self._finish(
                    mission_id,
                    MissionState.ABORTED,
                    result="superseded",
                    notification="Mission superseded by a new command.",
                )
            self._tasks.pop(mission_id, None)

    async def _publish(self, event: dict) -> None:
        await self.runtime.event_bus.publish(event)

    async def _trigger_semantic_map_sample(
        self,
        mission_id: str,
        target_text: str,
        *,
        reason: str,
        force: bool = False,
    ) -> None:
        service = getattr(self.runtime, "semantic_map", None)
        if service is None or not getattr(service, "enabled", False):
            return
        if force and not _env_bool("JACKAL_SEMANTIC_MAP_FORCE_TRIGGER_ENABLED", default=True):
            return

        async def run_sample() -> None:
            try:
                result = await service.run_once(
                    reason=reason,
                    mission_id=mission_id,
                    target_text=target_text,
                    force=force,
                )
                await self._publish(
                    {
                        "type": "semantic_map_trigger_result",
                        "mission_id": mission_id,
                        "reason": reason,
                        "result": result,
                    }
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # pragma: no cover - runtime safety boundary
                await self._publish(
                    {
                        "type": "semantic_map_trigger_result",
                        "mission_id": mission_id,
                        "reason": reason,
                        "result": {"status": "error", "reason": str(exc)},
                    }
                )

        if _env_bool("JACKAL_SEMANTIC_MAP_MISSION_TRIGGERED_ASYNC", default=True):
            task = asyncio.create_task(run_sample(), name=f"semantic-map-{mission_id}-{reason}")
            self._semantic_map_tasks.add(task)
            task.add_done_callback(self._semantic_map_tasks.discard)
            return
        await run_sample()


def _vlm_planning_signature(target_text: str, robot_pose: Pose, frontiers: list[Frontier]) -> str:
    pose_bucket = (round(robot_pose.x, 1), round(robot_pose.y, 1), round(robot_pose.yaw, 1))
    frontier_bucket = tuple(
        (
            item.id,
            round(item.pose_map.x, 1),
            round(item.pose_map.y, 1),
            round(item.last_score or 0.0, 2),
            item.status.value,
        )
        for item in frontiers
    )
    return repr((target_text.lower().strip(), pose_bucket, frontier_bucket))


def _frontier_debug_payload(frontier: Frontier) -> dict:
    return {
        "frontier_id": frontier.id,
        "frontier_type": frontier.frontier_type,
        "pose_map": frontier.pose_map.model_dump(mode="json"),
        "information_gain": round(frontier.information_gain, 4),
        "last_score": round(frontier.last_score, 4) if frontier.last_score is not None else None,
        "path_cost": round(frontier.path_cost, 4) if frontier.path_cost is not None else None,
        "nav2_reachable": frontier.nav2_reachable,
        "safety_risk": round(frontier.safety_risk, 4),
        "semantic_novelty": round(frontier.semantic_novelty, 4),
        "kg_relevance": round(frontier.kg_relevance, 4),
        "target_prior": round(frontier.target_prior, 4),
        "viewpoint_quality": round(frontier.viewpoint_quality, 4),
        "score_breakdown": frontier.score_breakdown,
        "decision_reason": frontier.decision_reason,
        "metadata": frontier.metadata,
    }


def _candidate_debug_payload(candidate: ObjectCandidate) -> dict:
    return {
        "candidate_id": candidate.candidate_id,
        "label": candidate.label,
        "category": candidate.category,
        "confidence": candidate.confidence,
        "model": candidate.model,
        "bbox_xyxy": candidate.bbox_xyxy,
        "map_pose": candidate.map_pose.model_dump(mode="json") if candidate.map_pose else None,
        "attributes": candidate.attributes,
        "image_crop_ref": candidate.image_crop_ref,
    }


def _verification_debug_payload(candidate: ObjectCandidate) -> dict:
    payload = _candidate_debug_payload(candidate)
    payload["confirmed"] = candidate.confirmed
    payload["verification"] = candidate.verification
    return payload


def _vlm_timeout_candidate(
    target_text: str,
    candidate: ObjectCandidate,
    timeout_s: float,
) -> ObjectCandidate:
    allow_fallback = os.getenv("JACKAL_ACCEPT_HIGH_CONFIDENCE_ON_VLM_TIMEOUT", "false").lower() in {
        "1",
        "true",
        "yes",
        "on",
    }
    if _candidate_requires_vlm(candidate):
        allow_fallback = allow_fallback and _env_bool(
            "JACKAL_VLM_TIMEOUT_ACCEPT_COLOR_BLOB",
            default=False,
        )
    min_confidence = float(os.getenv("JACKAL_VLM_TIMEOUT_FALLBACK_CONFIDENCE", "0.80"))
    is_target = (
        allow_fallback
        and candidate.confidence >= min_confidence
        and _candidate_matches_query(
            target_text,
            candidate,
        )
    )
    candidate.verification = {
        "status": "verified" if is_target else "timeout",
        "vlm_answer": {
            "is_target": is_target,
            "confidence": candidate.confidence if is_target else 0.0,
            "object_label": candidate.label,
            "attributes": candidate.attributes,
            "reason": (
                f"Gemma verification exceeded {timeout_s:.1f}s; accepted by high-confidence "
                "local perception fallback after attempting VLM."
                if is_target
                else f"Gemma verification exceeded {timeout_s:.1f}s."
            ),
            "model": "vlm_timeout_fallback",
        },
    }
    return candidate


def _skipped_low_confidence_candidate(
    candidate: ObjectCandidate,
    *,
    min_confidence: float,
) -> ObjectCandidate:
    skipped = candidate.model_copy(deep=True)
    skipped.verification = {
        "status": "skipped_low_confidence",
        "vlm_answer": {
            "is_target": False,
            "confidence": 0.0,
            "object_label": skipped.label,
            "attributes": skipped.attributes,
            "reason": (
                f"Skipped VLM verification because local confidence "
                f"{skipped.confidence:.3f} is below {min_confidence:.3f}."
            ),
            "model": "local_candidate_filter",
        },
    }
    return skipped


def _fast_accept_candidate(target_text: str, candidate: ObjectCandidate) -> ObjectCandidate | None:
    if not _env_bool("JACKAL_FAST_ACCEPT_LOCAL_CANDIDATES", default=False):
        return None
    if _candidate_requires_vlm(candidate) and not _env_bool(
        "JACKAL_FAST_ACCEPT_COLOR_BLOB_CANDIDATES",
        default=False,
    ):
        return None
    min_confidence = float(os.getenv("JACKAL_FAST_ACCEPT_MIN_CONFIDENCE", "0.65"))
    if candidate.confidence < min_confidence or not _candidate_matches_query(
        target_text, candidate
    ):
        return None
    verified = candidate.model_copy(deep=True)
    verified.confidence = max(
        verified.confidence, float(os.getenv("JACKAL_FAST_ACCEPT_OUTPUT_CONFIDENCE", "0.82"))
    )
    verified.verification = {
        "status": "verified",
        "vlm_answer": {
            "is_target": True,
            "confidence": verified.confidence,
            "object_label": verified.label,
            "attributes": verified.attributes,
            "reason": "Accepted by query-matching local detector threshold; VLM verification reserved for ambiguous candidates.",
            "model": "local_fast_accept",
        },
    }
    return verified


def _candidate_meets_found_policy(candidate: ObjectCandidate) -> bool:
    if not candidate.confirmed:
        return False
    min_confidence = float(os.getenv("JACKAL_FOUND_MIN_CONFIDENCE", "0.80"))
    if candidate.confidence < min_confidence:
        return False
    if not _found_policy_requires_vlm():
        return True
    answer = candidate.verification.get("vlm_answer")
    if not isinstance(answer, dict):
        return False
    model = str(answer.get("model", "")).strip().lower()
    if not model:
        return False
    local_only_models = {
        "local_fast_accept",
        "local_candidate_filter",
        "detector_threshold",
        "color_blob_sanity",
        "color_blob_cluster_sanity",
    }
    return model not in local_only_models and not model.startswith("local_")


def _found_policy_requires_vlm() -> bool:
    return _env_bool("JACKAL_REQUIRE_VLM_FOR_FOUND", default=False)


def _candidate_requires_vlm(candidate: ObjectCandidate) -> bool:
    model = str(candidate.model).lower()
    return model == "color_blob" or model.startswith("color_blob_")


def _candidate_matches_query(target_text: str, candidate: ObjectCandidate) -> bool:
    target = target_text.lower()
    color = str(candidate.attributes.get("color", "")).lower()
    label = candidate.label.lower()
    category = candidate.category.lower()
    if label in target or target in label:
        return True
    if category and category in target:
        return not color or color in target
    return bool(color and color in target and category in target)


def _is_near_frontier(robot_pose, frontier_pose) -> bool:
    tolerance_m = float(os.getenv("JACKAL_FRONTIER_REACHED_TOLERANCE_M", "0.35"))
    return robot_pose.distance_xy(frontier_pose) <= tolerance_m


def _should_retry_frontier_after_progress(
    frontier: Frontier,
    start_pose: Pose,
    end_pose: Pose,
) -> bool:
    progress_threshold_m = float(os.getenv("JACKAL_FRONTIER_RETRY_PROGRESS_M", "0.75"))
    if progress_threshold_m <= 0:
        return False
    start_distance = start_pose.distance_xy(frontier.pose_map)
    end_distance = end_pose.distance_xy(frontier.pose_map)
    if start_distance - end_distance < progress_threshold_m:
        return False
    min_remaining_m = float(os.getenv("JACKAL_FRONTIER_RETRY_MIN_REMAINING_M", "2.0"))
    reached_tolerance_m = float(os.getenv("JACKAL_FRONTIER_REACHED_TOLERANCE_M", "0.35"))
    return end_distance > max(min_remaining_m, reached_tolerance_m)


def _dedupe_coverage_regions(frontiers: list[Frontier], robot_pose: Pose) -> list[Frontier]:
    if not _env_bool("JACKAL_COVERAGE_DEDUP_REGIONS", default=False):
        return frontiers
    grouped: dict[str, Frontier] = {}
    passthrough: list[Frontier] = []
    for frontier in frontiers:
        region = frontier.metadata.get("coverage_region")
        if not region:
            passthrough.append(frontier)
            continue
        key = str(region)
        current = grouped.get(key)
        if current is None or _coverage_region_representative_key(
            frontier,
            robot_pose,
        ) < _coverage_region_representative_key(current, robot_pose):
            grouped[key] = frontier
    return passthrough + list(grouped.values())


def _prioritize_coverage_sweep(
    frontiers: list[Frontier],
    kg,
    mission_id: str,
) -> list[Frontier]:
    if not _env_bool("JACKAL_COVERAGE_SWEEP_QUEUE_ENABLED", default=False):
        return frontiers
    closed_regions = _closed_coverage_regions(kg, mission_id)
    ranked: list[Frontier] = []
    passthrough: list[Frontier] = []
    for frontier in frontiers:
        rank = _coverage_sweep_rank_value(frontier)
        if rank is None:
            passthrough.append(frontier)
            continue
        region = _coverage_region(frontier)
        if region and region in closed_regions:
            continue
        ranked.append(frontier)
    if not ranked:
        return passthrough or frontiers

    min_rank = min(_coverage_sweep_rank_value(frontier) or 0 for frontier in ranked)
    rank_window = max(0, int(os.getenv("JACKAL_COVERAGE_SWEEP_RANK_WINDOW", "2")))
    eligible = [
        frontier
        for frontier in ranked
        if (_coverage_sweep_rank_value(frontier) or 0) <= min_rank + rank_window
    ]
    if not eligible:
        eligible = ranked

    region_limit = max(0, int(os.getenv("JACKAL_COVERAGE_SWEEP_REGION_LIMIT", "3")))
    if region_limit > 0:
        region_ranks: dict[str, int] = {}
        unregioned: list[Frontier] = []
        for frontier in eligible:
            region = _coverage_region(frontier)
            rank = _coverage_sweep_rank_value(frontier)
            if not region or rank is None:
                unregioned.append(frontier)
                continue
            region_ranks[region] = min(region_ranks.get(region, rank), rank)
        allowed_regions = {
            region
            for region, _rank in sorted(region_ranks.items(), key=lambda item: item[1])[
                :region_limit
            ]
        }
        eligible = [
            frontier
            for frontier in eligible
            if (_coverage_region(frontier) in allowed_regions) or _coverage_region(frontier) is None
        ]
        eligible.extend(unregioned)

    if _env_bool("JACKAL_COVERAGE_SWEEP_QUEUE_INCLUDE_NONCOVERAGE", default=False):
        eligible.extend(passthrough)
    return eligible or frontiers


def _closed_coverage_regions(kg, mission_id: str) -> set[str]:
    regions: set[str] = set()
    searched_places = getattr(kg, "searched_places", {}).get(mission_id, set())
    frontiers = getattr(kg, "frontiers", {})
    for place_id in searched_places:
        frontier = frontiers.get(place_id)
        if frontier is None:
            continue
        region = _coverage_region(frontier)
        if region:
            regions.add(region)
    for frontier in frontiers.values():
        if frontier.status not in {
            FrontierStatus.VISITED,
            FrontierStatus.UNREACHABLE,
            FrontierStatus.REJECTED,
        }:
            continue
        region = _coverage_region(frontier)
        if region:
            regions.add(region)
    return regions


def _coverage_region(frontier: Frontier) -> str | None:
    region = frontier.metadata.get("coverage_region")
    if not region:
        return None
    return str(region)


def _coverage_sweep_rank_value(frontier: Frontier) -> int | None:
    raw = frontier.metadata.get("coverage_sweep_rank")
    if raw is None:
        return None
    try:
        return int(raw)
    except (TypeError, ValueError):
        return None


def _coverage_region_representative_key(
    frontier: Frontier, robot_pose: Pose
) -> tuple[float, float]:
    path_cost = frontier.path_cost
    if path_cost is None:
        path_cost = robot_pose.distance_xy(frontier.pose_map)
    viewpoint_quality = frontier.viewpoint_quality or 0.0
    return float(path_cost), -float(viewpoint_quality)


def _scan_degrees_for_frontier(frontier_id: str) -> int:
    if "_approach_" in frontier_id:
        return int(float(os.getenv("JACKAL_APPROACH_SCAN_DEGREES", "0")))
    if frontier_id.startswith(("map_search_waypoint_", "map_file_search_waypoint_")):
        return int(float(os.getenv("JACKAL_MAP_WAYPOINT_SCAN_DEGREES", "90")))
    return int(float(os.getenv("JACKAL_TARGET_SCAN_DEGREES", "135")))


def _env_bool(name: str, *, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _canonical_object_id(target_text: str, candidate: ObjectCandidate) -> str:
    stopwords = {
        "find",
        "look",
        "locate",
        "for",
        "my",
        "the",
        "a",
        "an",
        "open",
    }
    target_words = [
        word
        for word in target_text.lower().replace("-", " ").split()
        if word and word not in stopwords
    ]
    if target_words:
        slug = "_".join(target_words)
    else:
        label = candidate.label or candidate.category or "object"
        slug = "_".join(label.lower().replace("-", " ").split())
    return f"object_{slug}_001"


def _frontier_recovery_goals(frontier_pose: Pose) -> list[Pose]:
    radius = float(os.getenv("JACKAL_NAV_RECOVERY_RADIUS_M", "0.0"))
    max_attempts = max(1, int(os.getenv("JACKAL_NAV_RECOVERY_ATTEMPTS", "1")))
    if radius <= 0:
        max_attempts = 1
    offsets = [
        (0.0, 0.0),
        (radius, 0.0),
        (-radius, 0.0),
        (0.0, radius),
        (0.0, -radius),
        (radius * 0.7, radius * 0.7),
        (radius * 0.7, -radius * 0.7),
        (-radius * 0.7, radius * 0.7),
        (-radius * 0.7, -radius * 0.7),
    ]
    return [
        Pose(
            x=frontier_pose.x + dx,
            y=frontier_pose.y + dy,
            z=frontier_pose.z,
            yaw=frontier_pose.yaw,
        )
        for dx, dy in offsets[:max_attempts]
    ]


def _mark_robot_frontier_status(robot, frontier_id: str, status: FrontierStatus) -> None:
    marker = getattr(robot, "mark_frontier_status", None)
    if marker:
        marker(frontier_id, status)


async def _estimate_frontier_costs(robot, frontiers: list[Frontier]) -> list[Frontier]:
    estimator = getattr(robot, "estimate_frontier_costs", None)
    if estimator is None:
        return frontiers
    return await estimator(frontiers)
