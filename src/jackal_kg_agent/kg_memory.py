from __future__ import annotations

import re
from collections import defaultdict
from threading import RLock
from typing import Any

from jackal_kg_agent.models import (
    Frontier,
    FrontierStatus,
    Mission,
    MissionState,
    ObjectCandidate,
    ObjectObservationEvent,
    Pose,
)
from jackal_kg_agent.time_utils import utc_now


class InMemoryKnowledgeGraph:
    """Property-graph-shaped memory used for local runs and tests.

    The public methods mirror the Neo4j-backed API so the storage layer can be
    replaced without changing mission logic.
    """

    def __init__(self) -> None:
        self._lock = RLock()
        self.nodes: dict[str, dict[str, Any]] = {}
        self.edges: list[dict[str, Any]] = []
        self.missions: dict[str, Mission] = {}
        self.frontiers: dict[str, Frontier] = {}
        self.searched_places: dict[str, set[str]] = defaultdict(set)

    def clear(self) -> dict[str, int]:
        with self._lock:
            counts = {
                "nodes": len(self.nodes),
                "edges": len(self.edges),
                "missions": len(self.missions),
                "frontiers": len(self.frontiers),
                "searched_place_sets": len(self.searched_places),
            }
            self.nodes.clear()
            self.edges.clear()
            self.missions.clear()
            self.frontiers.clear()
            self.searched_places.clear()
            return counts

    def create_mission(self, mission: Mission) -> Mission:
        with self._lock:
            self.missions[mission.id] = mission
            self.nodes[mission.id] = {
                "id": mission.id,
                "labels": ["Mission"],
                "created_at": mission.started_at,
                "updated_at": mission.started_at,
                "source": mission.source,
                "intent": mission.intent,
                "target_text": mission.target_text,
                "state": mission.state.value,
            }
            return mission

    def update_mission(
        self,
        mission_id: str,
        state: MissionState,
        *,
        result: str | None = None,
        found_object_id: str | None = None,
        notification: str | None = None,
        tts_audio_url: str | None = None,
        error: str | None = None,
        ended_at: str | None = None,
    ) -> Mission:
        with self._lock:
            mission = self.missions[mission_id]
            mission.state = state
            mission.result = result if result is not None else mission.result
            mission.found_object_id = found_object_id or mission.found_object_id
            mission.notification = notification or mission.notification
            mission.tts_audio_url = tts_audio_url or mission.tts_audio_url
            mission.error = error or mission.error
            mission.ended_at = ended_at or mission.ended_at
            node = self.nodes[mission_id]
            node["state"] = state.value
            node["updated_at"] = utc_now()
            if result is not None:
                node["result"] = result
            return mission

    def upsert_place(
        self, place_id: str, name: str | None = None, pose: Pose | None = None
    ) -> None:
        with self._lock:
            now = utc_now()
            node = self.nodes.setdefault(
                place_id,
                {
                    "id": place_id,
                    "labels": ["Place"],
                    "created_at": now,
                    "updated_at": now,
                    "source": "runtime",
                    "visited_count": 0,
                    "search_coverage": 0.0,
                },
            )
            node["updated_at"] = now
            if name:
                node["name"] = name
            if pose:
                node["pose_map"] = pose.model_dump()

    def mark_place_searched(self, mission_id: str, place_id: str) -> None:
        with self._lock:
            self.searched_places[mission_id].add(place_id)
            now = utc_now()
            self.upsert_place(place_id)
            place = self.nodes[place_id]
            place["visited_count"] = int(place.get("visited_count", 0)) + 1
            place["last_visited_at"] = now
            place["search_coverage"] = min(1.0, float(place.get("search_coverage", 0.0)) + 0.35)
            self.edges.append(
                {
                    "from": mission_id,
                    "type": "SEARCHED_PLACE",
                    "to": place_id,
                    "timestamp": now,
                    "confidence": 1.0,
                    "mission_id": mission_id,
                }
            )

    def upsert_frontier(self, frontier: Frontier) -> None:
        with self._lock:
            self.frontiers[frontier.id] = frontier
            now = utc_now()
            self.nodes[frontier.id] = {
                "id": frontier.id,
                "labels": ["Frontier"],
                "created_at": self.nodes.get(frontier.id, {}).get("created_at", now),
                "updated_at": now,
                "source": "planner",
                "pose_map": frontier.pose_map.model_dump(),
                "information_gain": frontier.information_gain,
                "frontier_type": frontier.frontier_type,
                "cluster_size_cells": frontier.cluster_size_cells,
                "nav2_reachable": frontier.nav2_reachable,
                "path_cost": frontier.path_cost,
                "safety_risk": frontier.safety_risk,
                "semantic_novelty": frontier.semantic_novelty,
                "kg_relevance": frontier.kg_relevance,
                "target_prior": frontier.target_prior,
                "viewpoint_quality": frontier.viewpoint_quality,
                "status": frontier.status.value,
                "last_score": frontier.last_score,
                "score_breakdown": frontier.score_breakdown,
                "decision_reason": frontier.decision_reason,
                "metadata": frontier.metadata,
                "last_scored_at": now,
            }
            if frontier.place_id:
                self.upsert_place(frontier.place_id, pose=frontier.pose_map)
                self._append_edge_once(
                    {
                        "from": frontier.id,
                        "type": "NEAR_PLACE",
                        "to": frontier.place_id,
                        "timestamp": now,
                        "confidence": 0.7,
                    }
                )

    def record_frontier_decision(
        self,
        *,
        mission_id: str,
        frontier: Frontier,
        action: str,
        target_text: str | None = None,
        robot_pose: Pose | None = None,
        reason: str | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            now = utc_now()
            self.upsert_frontier(frontier)
            action_key = action.lower().strip()
            edge_type = {
                "considered": "CONSIDERED_FRONTIER",
                "selected": "SELECTED_FRONTIER",
                "rejected": "REJECTED_FRONTIER",
                "unreachable": "UNREACHABLE_FRONTIER",
                "visited": "VISITED_FRONTIER",
            }.get(action_key, f"{action_key.upper()}_FRONTIER")
            edge = {
                "from": mission_id,
                "type": edge_type,
                "to": frontier.id,
                "timestamp": now,
                "confidence": 1.0,
                "mission_id": mission_id,
                "target_text": target_text,
                "score": frontier.last_score,
                "score_breakdown": frontier.score_breakdown,
                "reason": reason or frontier.decision_reason,
                "robot_pose_map": robot_pose.model_dump(mode="json") if robot_pose else None,
            }
            self.edges.append(edge)
            return {"nodes": [self.nodes[frontier.id]], "edges": [edge]}

    def record_semantic_observation(
        self,
        *,
        mission_id: str,
        viewpoint_id: str,
        robot_pose: Pose,
        labels: dict[str, Any],
        source: str,
        confidence: float = 0.5,
        image_ref: str | None = None,
        scene_ir: dict[str, Any] | None = None,
        map_summary: dict[str, Any] | None = None,
        point_cloud_summary: dict[str, Any] | None = None,
        frontier_ids: list[str] | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            now = utc_now()
            observation_id = f"semantic_obs_{len([node for node in self.nodes if node.startswith('semantic_obs_')]):06d}"
            map_node_id = "semantic_map_live"
            self.nodes[viewpoint_id] = {
                "id": viewpoint_id,
                "labels": ["Viewpoint"],
                "created_at": self.nodes.get(viewpoint_id, {}).get("created_at", now),
                "updated_at": now,
                "source": "runtime",
                "pose_map": robot_pose.model_dump(mode="json"),
            }
            self.nodes[map_node_id] = {
                "id": map_node_id,
                "labels": ["SemanticMap"],
                "created_at": self.nodes.get(map_node_id, {}).get("created_at", now),
                "updated_at": now,
                "source": source,
                "frame_id": (map_summary or {}).get("frame_id", "map"),
                "map_summary": map_summary or {},
                "point_cloud_summary": point_cloud_summary or {},
            }
            self.nodes[observation_id] = {
                "id": observation_id,
                "labels": ["Observation", "SemanticObservation"],
                "created_at": now,
                "updated_at": now,
                "source": source,
                "timestamp": now,
                "mission_id": mission_id,
                "confidence": confidence,
                "semantic_labels": labels,
                "scene_ir": scene_ir or labels,
                "image_ref": image_ref,
                "pose_map": robot_pose.model_dump(mode="json"),
                "map_summary": map_summary or {},
                "point_cloud_summary": point_cloud_summary or {},
            }
            edge = {
                "from": observation_id,
                "type": "FROM_VIEWPOINT",
                "to": viewpoint_id,
                "timestamp": now,
                "mission_id": mission_id,
                "confidence": confidence,
            }
            map_edge = {
                "from": map_node_id,
                "type": "HAS_SEMANTIC_OBSERVATION",
                "to": observation_id,
                "timestamp": now,
                "mission_id": mission_id,
                "confidence": confidence,
            }
            mission_edge = {
                "from": mission_id,
                "type": "HAS_SEMANTIC_OBSERVATION",
                "to": observation_id,
                "timestamp": now,
                "mission_id": mission_id,
                "confidence": confidence,
            }
            self.edges.extend([edge, map_edge, mission_edge])
            for frontier_id in frontier_ids or []:
                self.edges.append(
                    {
                        "from": observation_id,
                        "type": "CONTEXT_FRONTIER",
                        "to": frontier_id,
                        "timestamp": now,
                        "mission_id": mission_id,
                        "confidence": confidence,
                    }
                )
            for key, node_label, edge_type in (
                ("places", "Place", "MENTIONS_PLACE"),
                ("objects", "ObjectCandidate", "MENTIONS_OBJECT"),
                ("landmarks", "Landmark", "MENTIONS_LANDMARK"),
                ("hazards", "Hazard", "MENTIONS_HAZARD"),
                ("spatial_relations", "SpatialRelation", "MENTIONS_RELATION"),
            ):
                for value in _as_label_list(labels.get(key)):
                    node_id = f"{node_label.lower()}_{_slug(value)}"
                    self.nodes[node_id] = {
                        "id": node_id,
                        "labels": [node_label],
                        "created_at": self.nodes.get(node_id, {}).get("created_at", now),
                        "updated_at": now,
                        "source": source,
                        "label": value,
                        "last_seen_pose_map": robot_pose.model_dump(mode="json"),
                        "last_seen_at": now,
                    }
                    self.edges.append(
                        {
                            "from": observation_id,
                            "type": edge_type,
                            "to": node_id,
                            "timestamp": now,
                            "mission_id": mission_id,
                            "confidence": confidence,
                        }
                    )
            return {
                "nodes": [
                    self.nodes[map_node_id],
                    self.nodes[viewpoint_id],
                    self.nodes[observation_id],
                ],
                "edges": self.edges[-10:],
            }

    def mark_frontier(self, frontier_id: str, status: FrontierStatus) -> None:
        with self._lock:
            frontier = self.frontiers[frontier_id]
            frontier.status = status
            self.nodes[frontier_id]["status"] = status.value
            self.nodes[frontier_id]["updated_at"] = utc_now()

    def _append_edge_once(self, edge: dict[str, Any]) -> None:
        edge_key = (edge.get("from"), edge.get("type"), edge.get("to"))
        if any(
            (item.get("from"), item.get("type"), item.get("to")) == edge_key for item in self.edges
        ):
            return
        self.edges.append(edge)

    def ingest_object_observation(self, event: ObjectObservationEvent) -> dict[str, Any]:
        with self._lock:
            now = event.timestamp
            object_id = event.object["object_id"]
            place_id = event.place_id
            observation_id = event.event_id.replace("evt_", "obs_")
            candidate_id = event.evidence.get("candidate_id")

            self.upsert_place(place_id, pose=event.robot_pose_map)
            self.nodes[object_id] = {
                "id": object_id,
                "labels": ["Object"],
                "created_at": self.nodes.get(object_id, {}).get("created_at", now),
                "updated_at": now,
                "source": "perception",
                "label": event.object["label"],
                "category": event.object["category"],
                "attributes": event.object.get("attributes", {}),
                "first_seen_at": self.nodes.get(object_id, {}).get("first_seen_at", now),
                "last_seen_at": now,
                "pose_map": event.object.get("pose_map"),
                "pose_quality": event.object.get("pose_quality", "approximate"),
                "confidence": event.object["confidence"],
            }
            self.nodes[observation_id] = {
                "id": observation_id,
                "labels": ["Observation"],
                "created_at": now,
                "updated_at": now,
                "source": "perception",
                "timestamp": now,
                "confidence": event.object["confidence"],
                "mission_id": event.mission_id,
                "sensor_id": event.sensor_id,
                "image_ref": event.evidence.get("image_ref"),
                "model_name": event.evidence.get("detector"),
            }
            if candidate_id:
                candidate_node = self.nodes.get(
                    candidate_id,
                    {
                        "id": candidate_id,
                        "labels": ["Candidate"],
                        "created_at": now,
                        "source": "perception",
                    },
                )
                candidate_node.update(
                    {
                        "updated_at": now,
                        "confidence": event.object["confidence"],
                        "image_ref": event.evidence.get("image_ref"),
                    }
                )
                self.nodes[candidate_id] = candidate_node

            self.edges.extend(
                [
                    {
                        "from": object_id,
                        "type": "OBSERVED_IN",
                        "to": observation_id,
                        "timestamp": now,
                    },
                    {"from": observation_id, "type": "AT_PLACE", "to": place_id, "timestamp": now},
                    {
                        "from": object_id,
                        "type": "LAST_SEEN_AT",
                        "to": place_id,
                        "timestamp": now,
                        "confidence": event.object["confidence"],
                        "pose_map": event.object.get("pose_map"),
                    },
                    {
                        "from": event.mission_id,
                        "type": "FOUND_OBJECT",
                        "to": object_id,
                        "timestamp": now,
                        "confidence": event.object["confidence"],
                    },
                ]
            )
            if candidate_id:
                self.edges.append(
                    {"from": candidate_id, "type": "VERIFIED_AS", "to": object_id, "timestamp": now}
                )
            nodes = [self.nodes[object_id], self.nodes[observation_id]]
            if candidate_id:
                nodes.append(self.nodes[candidate_id])
            return {"nodes": nodes, "edges": self.edges[-5:]}

    def record_candidate(
        self,
        *,
        mission_id: str,
        target_text: str,
        candidate: ObjectCandidate,
        place_id: str,
    ) -> dict[str, Any]:
        with self._lock:
            now = utc_now()
            self.upsert_place(place_id)
            node = {
                "id": candidate.candidate_id,
                "labels": ["Candidate"],
                "created_at": self.nodes.get(candidate.candidate_id, {}).get("created_at", now),
                "updated_at": now,
                "source": "perception",
                "mission_id": mission_id,
                "target_text": target_text,
                "label": candidate.label,
                "category": candidate.category,
                "confidence": candidate.confidence,
                "model_name": candidate.model,
                "bbox_xyxy": candidate.bbox_xyxy,
                "image_ref": candidate.image_crop_ref,
                "map_pose": candidate.map_pose.model_dump(mode="json")
                if candidate.map_pose
                else None,
                "attributes": candidate.attributes,
                "verification_status": candidate.verification.get("status", "unverified"),
            }
            self.nodes[candidate.candidate_id] = node
            edge = {
                "from": mission_id,
                "type": "PRODUCED_CANDIDATE",
                "to": candidate.candidate_id,
                "timestamp": now,
                "confidence": candidate.confidence,
                "mission_id": mission_id,
            }
            place_edge = {
                "from": candidate.candidate_id,
                "type": "CANDIDATE_AT_PLACE",
                "to": place_id,
                "timestamp": now,
                "mission_id": mission_id,
            }
            self.edges.extend([edge, place_edge])
            return {"nodes": [node], "edges": [edge, place_edge]}

    def record_candidate_verification(
        self,
        *,
        mission_id: str,
        candidate: ObjectCandidate,
    ) -> dict[str, Any]:
        with self._lock:
            now = utc_now()
            node = self.nodes.setdefault(
                candidate.candidate_id,
                {
                    "id": candidate.candidate_id,
                    "labels": ["Candidate"],
                    "created_at": now,
                    "source": "perception",
                    "mission_id": mission_id,
                },
            )
            node["updated_at"] = now
            node["confidence"] = candidate.confidence
            node["verification_status"] = candidate.verification.get("status", "unverified")
            node["verification"] = candidate.verification
            edge_type = "VERIFIED_CANDIDATE" if candidate.confirmed else "REJECTED_CANDIDATE"
            edge = {
                "from": mission_id,
                "type": edge_type,
                "to": candidate.candidate_id,
                "timestamp": now,
                "confidence": candidate.confidence,
                "mission_id": mission_id,
            }
            self.edges.append(edge)
            return {"nodes": [node], "edges": [edge]}

    def last_seen(self, target_text: str, limit: int = 5) -> list[dict[str, Any]]:
        target = target_text.lower()
        with self._lock:
            objects = [
                node
                for node in self.nodes.values()
                if "Object" in node.get("labels", [])
                and (
                    target in str(node.get("label", "")).lower()
                    or target in str(node.get("category", "")).lower()
                )
            ]
            objects.sort(
                key=lambda item: (item.get("last_seen_at", ""), item.get("confidence", 0.0)),
                reverse=True,
            )
            return objects[:limit]

    def unsearched_places(self, mission_id: str) -> list[dict[str, Any]]:
        searched = self.searched_places[mission_id]
        with self._lock:
            return [
                node
                for node in self.nodes.values()
                if "Place" in node.get("labels", []) and node["id"] not in searched
            ]

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "nodes": list(self.nodes.values()),
                "edges": list(self.edges),
                "missions": [mission.model_dump(mode="json") for mission in self.missions.values()],
                "frontiers": [
                    frontier.model_dump(mode="json") for frontier in self.frontiers.values()
                ],
            }

    def explain_mission(self, mission_id: str) -> dict[str, Any]:
        with self._lock:
            mission = self.missions[mission_id]
            searched = sorted(self.searched_places[mission_id])
            found = self.nodes.get(mission.found_object_id) if mission.found_object_id else None
            return {
                "mission": mission.model_dump(mode="json"),
                "searched_places": searched,
                "found_object": found,
                "summary": (
                    f"Searched {len(searched)} place(s) for {mission.target_text}. "
                    f"Result: {mission.result or mission.state.value}."
                ),
            }


class MirroredKnowledgeGraph(InMemoryKnowledgeGraph):
    """In-memory operational KG with optional durable graph write-through.

    Mission logic still reads from the fast in-process graph, while object
    observations are mirrored to Neo4j for persistent research artifacts.
    """

    def __init__(self, durable_backend) -> None:
        super().__init__()
        self.durable_backend = durable_backend
        self.mirror_errors: list[str] = []

    def clear(self) -> dict[str, Any]:
        update: dict[str, Any] = {"memory": super().clear()}
        clear = getattr(self.durable_backend, "clear", None)
        if clear:
            try:
                update["durable"] = clear()
            except Exception as exc:  # pragma: no cover - external DB boundary
                self.mirror_errors.append(str(exc))
                update["durable_error"] = str(exc)
        self.mirror_errors.clear()
        return update

    def ingest_object_observation(self, event: ObjectObservationEvent) -> dict[str, Any]:
        update = super().ingest_object_observation(event)
        try:
            durable_update = self.durable_backend.ingest_object_observation(event)
            update["durable"] = durable_update
        except Exception as exc:  # pragma: no cover - external DB boundary
            self.mirror_errors.append(str(exc))
            update["durable_error"] = str(exc)
        return update

    def record_candidate(
        self,
        *,
        mission_id: str,
        target_text: str,
        candidate: ObjectCandidate,
        place_id: str,
    ) -> dict[str, Any]:
        update = super().record_candidate(
            mission_id=mission_id,
            target_text=target_text,
            candidate=candidate,
            place_id=place_id,
        )
        mirror = getattr(self.durable_backend, "record_candidate", None)
        if mirror:
            try:
                update["durable"] = mirror(
                    mission_id=mission_id,
                    target_text=target_text,
                    candidate=candidate,
                    place_id=place_id,
                )
            except Exception as exc:  # pragma: no cover - external DB boundary
                self.mirror_errors.append(str(exc))
                update["durable_error"] = str(exc)
        return update

    def record_candidate_verification(
        self,
        *,
        mission_id: str,
        candidate: ObjectCandidate,
    ) -> dict[str, Any]:
        update = super().record_candidate_verification(mission_id=mission_id, candidate=candidate)
        mirror = getattr(self.durable_backend, "record_candidate_verification", None)
        if mirror:
            try:
                update["durable"] = mirror(mission_id=mission_id, candidate=candidate)
            except Exception as exc:  # pragma: no cover - external DB boundary
                self.mirror_errors.append(str(exc))
                update["durable_error"] = str(exc)
        return update

    def record_frontier_decision(
        self,
        *,
        mission_id: str,
        frontier: Frontier,
        action: str,
        target_text: str | None = None,
        robot_pose: Pose | None = None,
        reason: str | None = None,
    ) -> dict[str, Any]:
        return super().record_frontier_decision(
            mission_id=mission_id,
            frontier=frontier,
            action=action,
            target_text=target_text,
            robot_pose=robot_pose,
            reason=reason,
        )

    def record_semantic_observation(
        self,
        *,
        mission_id: str,
        viewpoint_id: str,
        robot_pose: Pose,
        labels: dict[str, Any],
        source: str,
        confidence: float = 0.5,
        image_ref: str | None = None,
        scene_ir: dict[str, Any] | None = None,
        map_summary: dict[str, Any] | None = None,
        point_cloud_summary: dict[str, Any] | None = None,
        frontier_ids: list[str] | None = None,
    ) -> dict[str, Any]:
        update = super().record_semantic_observation(
            mission_id=mission_id,
            viewpoint_id=viewpoint_id,
            robot_pose=robot_pose,
            labels=labels,
            source=source,
            confidence=confidence,
            image_ref=image_ref,
            scene_ir=scene_ir,
            map_summary=map_summary,
            point_cloud_summary=point_cloud_summary,
            frontier_ids=frontier_ids,
        )
        mirror = getattr(self.durable_backend, "record_semantic_observation", None)
        if mirror:
            try:
                update["durable"] = mirror(
                    mission_id=mission_id,
                    viewpoint_id=viewpoint_id,
                    robot_pose=robot_pose,
                    labels=labels,
                    source=source,
                    confidence=confidence,
                    image_ref=image_ref,
                    scene_ir=scene_ir,
                    map_summary=map_summary,
                    point_cloud_summary=point_cloud_summary,
                    frontier_ids=frontier_ids,
                )
            except Exception as exc:  # pragma: no cover - external DB boundary
                self.mirror_errors.append(str(exc))
                update["durable_error"] = str(exc)
        return update

    def close(self) -> None:
        close = getattr(self.durable_backend, "close", None)
        if close:
            close()


def _as_label_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value] if value.strip() else []
    if isinstance(value, dict):
        label = value.get("label") or value.get("name") or value.get("type")
        return [str(label)] if label else []
    if isinstance(value, list | tuple | set):
        labels: list[str] = []
        for item in value:
            labels.extend(_as_label_list(item))
        return labels
    return [str(value)]


def _slug(value: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")
    return slug or "unknown"
