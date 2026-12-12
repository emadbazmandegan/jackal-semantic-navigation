from __future__ import annotations

import json
import re
from typing import Any

from jackal_kg_agent.models import ObjectCandidate, ObjectObservationEvent, Pose


class Neo4jKnowledgeGraph:
    """Neo4j-backed KG adapter.

    This adapter is intentionally thin: mission logic depends on graph-shaped
    methods, not Neo4j-specific APIs. It is not used by the default simulation
    runtime unless explicitly wired with Neo4j credentials.
    """

    def __init__(self, uri: str, user: str, password: str, database: str = "neo4j") -> None:
        try:
            from neo4j import GraphDatabase
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise RuntimeError(
                "Install jackal-kg-agent[neo4j] to use Neo4jKnowledgeGraph."
            ) from exc
        self.database = database
        self.driver = GraphDatabase.driver(uri, auth=(user, password))

    def close(self) -> None:
        self.driver.close()

    def clear(self) -> dict[str, Any]:
        with self.driver.session(database=self.database) as session:
            summary = session.run("MATCH (n) DETACH DELETE n").consume()
        return {
            "nodes_deleted": summary.counters.nodes_deleted,
            "relationships_deleted": summary.counters.relationships_deleted,
        }

    def ingest_object_observation(self, event: ObjectObservationEvent) -> dict[str, Any]:
        query = """
        MERGE (o:Object {id: $object_id})
        SET o.label = $label,
            o.category = $category,
            o.attributes_json = $attributes_json,
            o.updated_at = $timestamp,
            o.last_seen_at = $timestamp,
            o.confidence = $confidence,
            o.pose_map_json = $pose_map_json,
            o.pose_quality = $pose_quality
        MERGE (p:Place {id: $place_id})
        SET p.updated_at = $timestamp
        CREATE (obs:Observation {
            id: $observation_id,
            timestamp: $timestamp,
            confidence: $confidence,
            source: 'perception',
            mission_id: $mission_id,
            image_ref: $image_ref,
            sensor_id: $sensor_id,
            model_name: $model_name
        })
        MERGE (o)-[:OBSERVED_IN]->(obs)
        MERGE (obs)-[:AT_PLACE]->(p)
        MERGE (o)-[r:LAST_SEEN_AT]->(p)
        SET r.timestamp = $timestamp,
            r.confidence = $confidence,
            r.pose_map_json = $pose_map_json
        RETURN o.id AS object_id, p.id AS place_id, obs.id AS observation_id
        """
        params = {
            "object_id": event.object["object_id"],
            "label": event.object["label"],
            "category": event.object["category"],
            "attributes_json": json.dumps(event.object.get("attributes", {})),
            "timestamp": event.timestamp,
            "confidence": event.object["confidence"],
            "pose_map_json": json.dumps(event.object.get("pose_map")),
            "pose_quality": event.object.get("pose_quality", "approximate"),
            "place_id": event.place_id,
            "observation_id": event.event_id.replace("evt_", "obs_"),
            "mission_id": event.mission_id,
            "image_ref": event.evidence.get("image_ref"),
            "sensor_id": event.sensor_id,
            "model_name": event.evidence.get("detector"),
        }
        with self.driver.session(database=self.database) as session:
            record = session.run(query, params).single()
        return dict(record) if record else {}

    def record_candidate(
        self,
        *,
        mission_id: str,
        target_text: str,
        candidate: ObjectCandidate,
        place_id: str,
    ) -> dict[str, Any]:
        query = """
        MERGE (m:Mission {id: $mission_id})
        SET m.updated_at = $timestamp
        MERGE (p:Place {id: $place_id})
        SET p.updated_at = $timestamp
        MERGE (c:Candidate {id: $candidate_id})
        SET c.updated_at = $timestamp,
            c.source = 'perception',
            c.target_text = $target_text,
            c.label = $label,
            c.category = $category,
            c.confidence = $confidence,
            c.model_name = $model_name,
            c.bbox_xyxy = $bbox_xyxy,
            c.image_ref = $image_ref,
            c.map_pose_json = $map_pose_json,
            c.attributes_json = $attributes_json,
            c.verification_status = $verification_status
        MERGE (m)-[r:PRODUCED_CANDIDATE]->(c)
        SET r.timestamp = $timestamp,
            r.confidence = $confidence
        MERGE (c)-[a:CANDIDATE_AT_PLACE]->(p)
        SET a.timestamp = $timestamp
        RETURN c.id AS candidate_id
        """
        params = self._candidate_params(
            mission_id=mission_id,
            target_text=target_text,
            candidate=candidate,
            place_id=place_id,
        )
        with self.driver.session(database=self.database) as session:
            record = session.run(query, params).single()
        return dict(record) if record else {}

    def record_candidate_verification(
        self,
        *,
        mission_id: str,
        candidate: ObjectCandidate,
    ) -> dict[str, Any]:
        edge_type = "VERIFIED_CANDIDATE" if candidate.confirmed else "REJECTED_CANDIDATE"
        query = f"""
        MERGE (m:Mission {{id: $mission_id}})
        MERGE (c:Candidate {{id: $candidate_id}})
        SET c.updated_at = $timestamp,
            c.confidence = $confidence,
            c.verification_status = $verification_status,
            c.verification_json = $verification_json
        MERGE (m)-[r:{edge_type}]->(c)
        SET r.timestamp = $timestamp,
            r.confidence = $confidence
        RETURN c.id AS candidate_id
        """
        params = {
            "mission_id": mission_id,
            "candidate_id": candidate.candidate_id,
            "timestamp": event_timestamp(),
            "confidence": candidate.confidence,
            "verification_status": candidate.verification.get("status", "unverified"),
            "verification_json": json.dumps(candidate.verification),
        }
        with self.driver.session(database=self.database) as session:
            record = session.run(query, params).single()
        return dict(record) if record else {}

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
        query = """
        MERGE (sm:SemanticMap {id: 'semantic_map_live'})
        SET sm.updated_at = $timestamp,
            sm.source = $source,
            sm.map_summary_json = $map_summary_json,
            sm.point_cloud_summary_json = $point_cloud_summary_json
        MERGE (m:Mission {id: $mission_id})
        MERGE (vp:Viewpoint {id: $viewpoint_id})
        SET vp.updated_at = $timestamp,
            vp.pose_map_json = $robot_pose_json,
            vp.source = $source
        CREATE (obs:SemanticObservation {
            id: $observation_id,
            timestamp: $timestamp,
            mission_id: $mission_id,
            source: $source,
            confidence: $confidence,
            image_ref: $image_ref,
            labels_json: $labels_json,
            scene_ir_json: $scene_ir_json,
            robot_pose_json: $robot_pose_json
        })
        MERGE (obs)-[:FROM_VIEWPOINT]->(vp)
        MERGE (sm)-[:HAS_SEMANTIC_OBSERVATION]->(obs)
        MERGE (m)-[:HAS_SEMANTIC_OBSERVATION]->(obs)
        FOREACH (frontier_id IN $frontier_ids |
            MERGE (f:Frontier {id: frontier_id})
            MERGE (obs)-[:CONTEXT_FRONTIER]->(f)
        )
        FOREACH (item IN $places |
            MERGE (p:Place {id: item.id})
            SET p.label = item.label,
                p.updated_at = $timestamp,
                p.last_seen_pose_map_json = $robot_pose_json,
                p.last_seen_at = $timestamp,
                p.source = $source
            MERGE (obs)-[:MENTIONS_PLACE]->(p)
        )
        FOREACH (item IN $objects |
            MERGE (o:ObjectCandidate {id: item.id})
            SET o.label = item.label,
                o.updated_at = $timestamp,
                o.last_seen_pose_map_json = $robot_pose_json,
                o.last_seen_at = $timestamp,
                o.source = $source
            MERGE (obs)-[:MENTIONS_OBJECT]->(o)
        )
        FOREACH (item IN $landmarks |
            MERGE (l:Landmark {id: item.id})
            SET l.label = item.label,
                l.updated_at = $timestamp,
                l.last_seen_pose_map_json = $robot_pose_json,
                l.last_seen_at = $timestamp,
                l.source = $source
            MERGE (obs)-[:MENTIONS_LANDMARK]->(l)
        )
        FOREACH (item IN $hazards |
            MERGE (h:Hazard {id: item.id})
            SET h.label = item.label,
                h.updated_at = $timestamp,
                h.last_seen_pose_map_json = $robot_pose_json,
                h.last_seen_at = $timestamp,
                h.source = $source
            MERGE (obs)-[:MENTIONS_HAZARD]->(h)
        )
        FOREACH (item IN $relations |
            MERGE (r:SpatialRelation {id: item.id})
            SET r.label = item.label,
                r.updated_at = $timestamp,
                r.last_seen_pose_map_json = $robot_pose_json,
                r.last_seen_at = $timestamp,
                r.source = $source
            MERGE (obs)-[:MENTIONS_RELATION]->(r)
        )
        RETURN obs.id AS observation_id,
               size($places) AS place_count,
               size($objects) AS object_count,
               size($landmarks) AS landmark_count,
               size($hazards) AS hazard_count,
               size($relations) AS relation_count
        """
        timestamp = event_timestamp()
        params = {
            "timestamp": timestamp,
            "source": source,
            "mission_id": mission_id,
            "viewpoint_id": viewpoint_id,
            "observation_id": f"semantic_obs_{timestamp.replace(':', '').replace('.', '')}",
            "confidence": confidence,
            "image_ref": image_ref,
            "labels_json": json.dumps(labels),
            "scene_ir_json": json.dumps(scene_ir or labels),
            "map_summary_json": json.dumps(map_summary or {}),
            "point_cloud_summary_json": json.dumps(point_cloud_summary or {}),
            "robot_pose_json": json.dumps(robot_pose.model_dump(mode="json")),
            "frontier_ids": frontier_ids or [],
            "places": _semantic_entities("place", labels.get("places")),
            "objects": _semantic_entities("object_candidate", labels.get("objects")),
            "landmarks": _semantic_entities("landmark", labels.get("landmarks")),
            "hazards": _semantic_entities("hazard", labels.get("hazards")),
            "relations": _semantic_entities("relation", labels.get("spatial_relations")),
        }
        with self.driver.session(database=self.database) as session:
            record = session.run(query, params).single()
        return dict(record) if record else {}

    def _candidate_params(
        self,
        *,
        mission_id: str,
        target_text: str,
        candidate: ObjectCandidate,
        place_id: str,
    ) -> dict[str, Any]:
        return {
            "mission_id": mission_id,
            "target_text": target_text,
            "place_id": place_id,
            "candidate_id": candidate.candidate_id,
            "timestamp": event_timestamp(),
            "label": candidate.label,
            "category": candidate.category,
            "confidence": candidate.confidence,
            "model_name": candidate.model,
            "bbox_xyxy": candidate.bbox_xyxy,
            "image_ref": candidate.image_crop_ref,
            "map_pose_json": json.dumps(
                candidate.map_pose.model_dump(mode="json") if candidate.map_pose else None
            ),
            "attributes_json": json.dumps(candidate.attributes),
            "verification_status": candidate.verification.get("status", "unverified"),
        }


def event_timestamp() -> str:
    from jackal_kg_agent.time_utils import utc_now

    return utc_now()


def _semantic_entities(prefix: str, value: Any) -> list[dict[str, str]]:
    return [{"id": f"{prefix}_{_slug(label)}", "label": label} for label in _as_label_list(value)]


def _as_label_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value] if value.strip() else []
    if isinstance(value, list | tuple | set):
        return [str(item) for item in value if str(item).strip()]
    return [str(value)]


def _slug(value: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")
    return slug or "unknown"
