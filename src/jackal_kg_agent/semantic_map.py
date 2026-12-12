from __future__ import annotations

import asyncio
import math
import os
import time
from typing import Any

from jackal_kg_agent.events import EventBus
from jackal_kg_agent.kg_memory import InMemoryKnowledgeGraph
from jackal_kg_agent.models import Frontier, Pose
from jackal_kg_agent.robot import RobotAdapter


class SemanticMapService:
    """Maintains a map-anchored semantic layer from selected camera keyframes."""

    def __init__(
        self,
        *,
        kg: InMemoryKnowledgeGraph,
        robot: RobotAdapter,
        perception: Any,
        event_bus: EventBus,
        enabled: bool = False,
        interval_s: float = 18.0,
        min_distance_m: float = 0.8,
        min_yaw_delta_rad: float = 0.8,
    ) -> None:
        self.kg = kg
        self.robot = robot
        self.perception = perception
        self.event_bus = event_bus
        self.enabled = enabled
        self.interval_s = interval_s
        self.min_distance_m = min_distance_m
        self.min_yaw_delta_rad = min_yaw_delta_rad
        self._task: asyncio.Task | None = None
        self._stop = asyncio.Event()
        self._in_flight = False
        self._last_pose: Pose | None = None
        self._last_update_monotonic = 0.0
        self._last_result: dict[str, Any] | None = None
        self.start_delay_s = float(os.getenv("JACKAL_SEMANTIC_MAP_START_DELAY_S", "30"))

    def status(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "running": bool(self._task and not self._task.done()),
            "interval_s": self.interval_s,
            "min_distance_m": self.min_distance_m,
            "min_yaw_delta_rad": self.min_yaw_delta_rad,
            "in_flight": self._in_flight,
            "last_update_age_s": (
                round(time.monotonic() - self._last_update_monotonic, 3)
                if self._last_update_monotonic
                else None
            ),
            "last_result": self._last_result,
            "start_delay_s": self.start_delay_s,
        }

    def reset(self) -> None:
        self._last_pose = None
        self._last_update_monotonic = 0.0
        self._last_result = {"status": "reset", "reason": "scenario clean slate"}

    def snapshot(self) -> dict[str, Any]:
        graph = self.kg.snapshot()
        nodes = graph.get("nodes", [])
        observations = [node for node in nodes if "SemanticObservation" in node.get("labels", [])]
        observations.sort(key=lambda item: str(item.get("timestamp", "")), reverse=True)
        semantic_nodes = [
            node
            for node in nodes
            if any(
                label in node.get("labels", [])
                for label in (
                    "SemanticMap",
                    "Place",
                    "ObjectCandidate",
                    "Landmark",
                    "Hazard",
                    "SpatialRelation",
                )
            )
        ]
        edges = [
            edge
            for edge in graph.get("edges", [])
            if str(edge.get("type", "")).startswith("MENTIONS_")
            or edge.get("type")
            in {"HAS_SEMANTIC_OBSERVATION", "FROM_VIEWPOINT", "CONTEXT_FRONTIER"}
        ]
        return {
            "status": self.status(),
            "observations": observations[:100],
            "nodes": semantic_nodes,
            "edges": edges[-300:],
        }

    async def start(self) -> None:
        if not self.enabled or self._task:
            return
        self._stop.clear()
        self._task = asyncio.create_task(self._loop(), name="semantic-map-updater")
        await self.event_bus.publish({"type": "semantic_map_status", **self.status()})

    async def stop(self) -> None:
        self._stop.set()
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
        self._task = None

    async def run_once(
        self,
        *,
        reason: str = "manual",
        mission_id: str = "semantic_map",
        target_text: str = "semantic map",
        force: bool = False,
    ) -> dict[str, Any]:
        if self._in_flight:
            return {"status": "busy", "reason": "Semantic map VLM update already in flight."}
        if not force and not self._should_sample():
            return {
                "status": "skipped",
                "reason": "Pose/time gate did not request a new semantic sample.",
            }
        describe_scene = getattr(self.perception, "describe_scene", None)
        if describe_scene is None:
            return {
                "status": "unavailable",
                "reason": "Current perception engine has no scene IR interface.",
            }

        self._in_flight = True
        pose = self.robot.state().pose
        frontiers = await self._important_frontiers()
        map_summary = _summarize_occupancy_grid(self.robot.latest_occupancy_grid())
        point_cloud_summary = _summarize_point_cloud(self.robot.latest_point_cloud())
        viewpoint_id = f"semantic_vp_{int(time.time() * 1000)}"
        operation_id = f"{mission_id}:scene_ir:{viewpoint_id}"
        debug_input = {
            "target_text": target_text,
            "robot_pose": pose.model_dump(mode="json"),
            "frontiers": [_frontier_payload(frontier) for frontier in frontiers],
            "map_summary": map_summary,
            "point_cloud_summary": point_cloud_summary,
            "force": force,
        }
        await self.event_bus.publish(
            {
                "type": "semantic_map_update",
                "status": "running",
                "reason": reason,
                "viewpoint_id": viewpoint_id,
                "pose": pose.model_dump(mode="json"),
                "frontier_ids": [frontier.id for frontier in frontiers],
            }
        )
        await self.event_bus.publish(
            {
                "type": "vlm_debug",
                "operation_id": operation_id,
                "operation": "scene_ir",
                "status": "running",
                "mission_id": mission_id,
                "input": debug_input,
            }
        )
        start = time.perf_counter()
        timeout_s = float(os.getenv("JACKAL_SEMANTIC_MAP_TIMEOUT_S", "25.0"))
        scene_task = asyncio.create_task(
            asyncio.to_thread(
                describe_scene,
                query=target_text,
                robot_pose=pose,
                frontiers=frontiers,
                map_summary=map_summary,
                point_cloud_summary=point_cloud_summary,
            )
        )
        try:
            if timeout_s > 0:
                result = await asyncio.wait_for(asyncio.shield(scene_task), timeout=timeout_s)
            else:
                result = await scene_task
            result.setdefault("latency_ms", round((time.perf_counter() - start) * 1000, 3))
        except asyncio.TimeoutError:
            if _env_bool("JACKAL_SEMANTIC_MAP_WAIT_ON_TIMEOUT", default=True):
                await self.event_bus.publish(
                    {
                        "type": "vlm_debug",
                        "operation_id": operation_id,
                        "operation": "scene_ir",
                        "status": "soft_timeout_waiting",
                        "mission_id": mission_id,
                        "latency_ms": round((time.perf_counter() - start) * 1000, 3),
                        "input": debug_input,
                        "message": (
                            "Gemma scene IR exceeded the soft timeout; waiting for "
                            "the resident model result to avoid orphaned VLM work."
                        ),
                    }
                )
                result = await scene_task
                result.setdefault("latency_ms", round((time.perf_counter() - start) * 1000, 3))
            else:
                self._last_update_monotonic = time.monotonic()
                result = {
                    "status": "timeout",
                    "reason": f"Gemma scene IR exceeded {timeout_s:.1f}s.",
                    "scene_ir": {
                        "place_type": "unknown",
                        "places": [],
                        "objects": [],
                        "landmarks": [],
                        "hazards": [],
                        "openings": [],
                        "spatial_relations": [],
                        "target_relevance": 0.0,
                        "confidence": 0.0,
                        "summary": "Semantic map update timed out.",
                    },
                    "confidence": 0.0,
                    "latency_ms": round((time.perf_counter() - start) * 1000, 3),
                }
                await self.event_bus.publish(
                    {
                        "type": "vlm_debug",
                        "operation_id": operation_id,
                        "operation": "scene_ir",
                        "status": "timeout",
                        "mission_id": mission_id,
                        "latency_ms": result["latency_ms"],
                        "input": debug_input,
                        "output": result,
                    }
                )
                self._last_result = result
                await self.event_bus.publish({"type": "semantic_map_update", **result})
                self._in_flight = False
                return result
        except asyncio.CancelledError:
            self._in_flight = False
            raise
        except Exception:
            self._in_flight = False
            raise
        try:
            await self.event_bus.publish(
                {
                    "type": "vlm_debug",
                    "operation_id": operation_id,
                    "operation": "scene_ir",
                    "status": str(result.get("status", "done")),
                    "mission_id": mission_id,
                    "latency_ms": result.get("latency_ms"),
                    "input": debug_input,
                    "output": result,
                }
            )
            if result.get("status") != "ok":
                self._last_update_monotonic = time.monotonic()
                self._last_result = result
                await self.event_bus.publish(
                    {
                        "type": "semantic_map_update",
                        "status": result.get("status", "error"),
                        **result,
                    }
                )
                return result

            scene_ir = dict(result.get("scene_ir") or {})
            labels = _labels_from_scene_ir(scene_ir)
            confidence = float(result.get("confidence", scene_ir.get("confidence", 0.0)) or 0.0)
            kg_update = self.kg.record_semantic_observation(
                mission_id=mission_id,
                viewpoint_id=viewpoint_id,
                robot_pose=pose,
                labels=labels,
                source=str(result.get("model", "vlm_scene_ir")),
                confidence=confidence,
                image_ref=result.get("image_ref"),
                scene_ir=scene_ir,
                map_summary=map_summary,
                point_cloud_summary=point_cloud_summary,
                frontier_ids=[frontier.id for frontier in frontiers],
            )
            update = {
                "type": "semantic_map_update",
                "status": "ok",
                "reason": reason,
                "viewpoint_id": viewpoint_id,
                "pose": pose.model_dump(mode="json"),
                "scene_ir": scene_ir,
                "confidence": confidence,
                "latency_ms": result.get("latency_ms"),
                "image_ref": result.get("image_ref"),
                "map_summary": map_summary,
                "point_cloud_summary": point_cloud_summary,
                "frontier_ids": [frontier.id for frontier in frontiers],
                "kg_update": kg_update,
            }
            self._last_pose = pose
            self._last_update_monotonic = time.monotonic()
            self._last_result = {
                "status": "ok",
                "latency_ms": result.get("latency_ms"),
                "summary": scene_ir.get("summary"),
                "confidence": confidence,
            }
            await self.event_bus.publish(update)
            await self.event_bus.publish({"type": "kg_update", **kg_update})
            return update
        finally:
            self._in_flight = False

    async def _loop(self) -> None:
        try:
            if self.start_delay_s > 0:
                await asyncio.sleep(self.start_delay_s)
            while not self._stop.is_set():
                sleep_s = self.interval_s
                try:
                    result = await self.run_once(reason="periodic", force=False)
                    if result.get("status") in {"busy", "timeout"}:
                        sleep_s = float(os.getenv("JACKAL_SEMANTIC_MAP_BUSY_RETRY_S", "30.0"))
                except Exception as exc:  # pragma: no cover - long-running runtime guard
                    await self.event_bus.publish(
                        {"type": "semantic_map_update", "status": "error", "reason": str(exc)}
                    )
                    sleep_s = float(os.getenv("JACKAL_SEMANTIC_MAP_BUSY_RETRY_S", "30.0"))
                await asyncio.sleep(max(0.5, sleep_s))
        except asyncio.CancelledError:
            raise

    def _should_sample(self) -> bool:
        if not self._last_update_monotonic:
            return True
        if time.monotonic() - self._last_update_monotonic >= self.interval_s:
            return True
        pose = self.robot.state().pose
        return bool(
            self._last_pose
            and (
                pose.distance_xy(self._last_pose) >= self.min_distance_m
                or abs(_shortest_angle(pose.yaw - self._last_pose.yaw)) >= self.min_yaw_delta_rad
            )
        )

    async def _important_frontiers(self) -> list[Frontier]:
        frontiers = self.robot.frontiers()
        estimator = getattr(self.robot, "estimate_frontier_costs", None)
        if estimator:
            frontiers = await estimator(frontiers)
        frontiers.sort(
            key=lambda item: (
                item.nav2_reachable is False,
                -(item.information_gain + item.semantic_novelty + item.kg_relevance),
                item.path_cost if item.path_cost is not None else 999.0,
            )
        )
        limit = int(os.getenv("JACKAL_SEMANTIC_MAP_MAX_FRONTIERS", "4"))
        return frontiers[: max(0, limit)]


def _labels_from_scene_ir(scene_ir: dict[str, Any]) -> dict[str, Any]:
    return {
        "places": _string_list(scene_ir.get("places")) or _string_list(scene_ir.get("place_type")),
        "objects": _string_list(scene_ir.get("objects")),
        "landmarks": _dedupe_labels(
            _string_list(scene_ir.get("landmarks")) + _string_list(scene_ir.get("openings"))
        ),
        "hazards": _string_list(scene_ir.get("hazards")),
        "spatial_relations": _string_list(scene_ir.get("spatial_relations")),
        "summary": scene_ir.get("summary"),
        "target_relevance": scene_ir.get("target_relevance", 0.0),
    }


def _string_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value] if value.strip() else []
    if isinstance(value, list | tuple | set):
        return [str(item) for item in value if str(item).strip()]
    return [str(value)]


def _dedupe_labels(values: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        label = str(value).strip()
        key = label.lower()
        if not label or key in seen:
            continue
        seen.add(key)
        result.append(label)
    return result


def _summarize_occupancy_grid(grid: dict[str, Any] | None) -> dict[str, Any]:
    if not grid:
        return {"available": False, "source": "none"}
    data = list(grid.get("data") or [])
    total = max(len(data), 1)
    unknown = sum(1 for value in data if int(value) < 0)
    occupied = sum(1 for value in data if int(value) >= 65)
    free = total - unknown - occupied
    return {
        "available": True,
        "source": "slam_occupancy_grid",
        "frame_id": grid.get("frame_id"),
        "resolution": grid.get("resolution"),
        "size": [grid.get("width"), grid.get("height")],
        "coverage": _ratio_bucket(free / total),
        "unknown_space": _ratio_bucket(unknown / total),
        "occupied_space": _ratio_bucket(occupied / total),
    }


def _frontier_payload(frontier: Frontier) -> dict[str, Any]:
    return {
        "frontier_id": frontier.id,
        "frontier_type": frontier.frontier_type,
        "pose_map": frontier.pose_map.model_dump(mode="json"),
        "information_gain": round(frontier.information_gain, 4),
        "path_cost": frontier.path_cost,
        "nav2_reachable": frontier.nav2_reachable,
        "safety_risk": round(frontier.safety_risk, 4),
        "semantic_novelty": round(frontier.semantic_novelty, 4),
        "kg_relevance": round(frontier.kg_relevance, 4),
        "target_prior": round(frontier.target_prior, 4),
        "viewpoint_quality": frontier.viewpoint_quality,
    }


def _summarize_point_cloud(cloud: dict[str, Any] | None) -> dict[str, Any]:
    if not cloud:
        return {"available": False}
    sampled_count = int(cloud.get("sampled_count") or 0)
    return {
        "available": sampled_count > 0,
        "frame_id": cloud.get("frame_id"),
        "source_topic": cloud.get("source_topic"),
        "point_count": cloud.get("point_count"),
        "sampled_count": sampled_count,
        "density": _count_bucket(sampled_count),
    }


def _ratio_bucket(value: float) -> str:
    if value < 0.1:
        return "very_low"
    if value < 0.3:
        return "low"
    if value < 0.6:
        return "medium"
    return "high"


def _count_bucket(value: int) -> str:
    if value <= 0:
        return "none"
    if value < 500:
        return "sparse"
    if value < 3000:
        return "medium"
    return "dense"


def _shortest_angle(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


def _env_bool(name: str, *, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}
