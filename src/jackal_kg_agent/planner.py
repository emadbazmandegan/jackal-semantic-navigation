from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from jackal_kg_agent.kg_memory import InMemoryKnowledgeGraph
from jackal_kg_agent.models import Frontier, FrontierStatus, Pose


@dataclass(frozen=True)
class ExplorationWeights:
    information_gain_weight: float = 1.0
    target_prior_weight: float = 0.5
    kg_relevance_weight: float = 0.5
    topology_novelty_weight: float = 0.0
    coverage_sweep_weight: float = 0.0
    viewpoint_quality_weight: float = 0.5
    travel_cost_weight: float = 0.7
    revisit_penalty_weight: float = 1.0
    risk_weight: float = 2.0
    semantic_novelty_weight: float = 0.6


OBJECT_PRIORS: dict[str, list[str]] = {
    "backpack": ["office", "lab", "hallway", "entry"],
    "mug": ["kitchen", "office", "lab"],
    "cup": ["kitchen", "office", "lab"],
    "fire extinguisher": ["hallway", "door", "wall"],
    "extinguisher": ["hallway", "door", "wall"],
}


class FrontierPlanner:
    def __init__(
        self,
        kg: InMemoryKnowledgeGraph,
        weights: ExplorationWeights | None = None,
        object_priors: dict[str, Any] | None = None,
        kg_aware: bool = True,
    ) -> None:
        self.kg = kg
        self.weights = weights or ExplorationWeights()
        self.object_priors = _normalize_priors(object_priors) if object_priors else OBJECT_PRIORS
        self.kg_aware = kg_aware

    def choose_frontier(
        self,
        *,
        mission_id: str,
        target_text: str,
        robot_pose: Pose,
        frontiers: list[Frontier],
    ) -> Frontier | None:
        candidates = [frontier for frontier in frontiers if frontier.status == FrontierStatus.OPEN]
        if not candidates:
            return None
        scored = []
        for frontier in candidates:
            score = self.score_frontier(mission_id, target_text, robot_pose, frontier)
            self.kg.upsert_frontier(frontier)
            self.kg.record_frontier_decision(
                mission_id=mission_id,
                frontier=frontier,
                action="considered",
                target_text=target_text,
                robot_pose=robot_pose,
            )
            scored.append((score, frontier))
        scored.sort(key=lambda item: item[0], reverse=True)
        score, frontier = scored[0]
        frontier.last_score = score
        frontier.decision_reason = _decision_reason(frontier)
        self.kg.upsert_frontier(frontier)
        self.kg.record_frontier_decision(
            mission_id=mission_id,
            frontier=frontier,
            action="selected",
            target_text=target_text,
            robot_pose=robot_pose,
            reason=frontier.decision_reason,
        )
        return frontier

    def score_frontier(
        self,
        mission_id: str,
        target_text: str,
        robot_pose: Pose,
        frontier: Frontier,
    ) -> float:
        travel_cost = frontier.path_cost
        if travel_cost is None:
            travel_cost = robot_pose.distance_xy(frontier.pose_map)
        place_id = frontier.place_id or ""
        searched = self.kg_aware and place_id in self.kg.searched_places[mission_id]
        target_prior = self._target_prior_bonus(target_text, place_id) if self.kg_aware else 0.0
        kg_relevance = self._kg_relevance(target_text, place_id, frontier) if self.kg_aware else 0.0
        topology_novelty = self._topology_novelty(mission_id, frontier) if self.kg_aware else 0.0
        coverage_sweep_priority = _metadata_float(frontier, "coverage_sweep_priority")
        viewpoint_quality = frontier.viewpoint_quality
        if viewpoint_quality is None:
            viewpoint_quality = max(0.0, 1.0 - abs(frontier.pose_map.y) / 10.0)
        semantic_novelty = frontier.semantic_novelty
        risk = frontier.safety_risk
        unreachable_penalty = 3.0 if frontier.nav2_reachable is False else 0.0
        terms = {
            "information_gain": self.weights.information_gain_weight * frontier.information_gain,
            "semantic_novelty": self.weights.semantic_novelty_weight * semantic_novelty,
            "target_prior": self.weights.target_prior_weight * target_prior,
            "kg_relevance": self.weights.kg_relevance_weight * kg_relevance,
            "topology_novelty": self.weights.topology_novelty_weight * topology_novelty,
            "coverage_sweep": self.weights.coverage_sweep_weight * coverage_sweep_priority,
            "viewpoint_quality": self.weights.viewpoint_quality_weight * viewpoint_quality,
            "travel_cost": -self.weights.travel_cost_weight * travel_cost,
            "revisit_penalty": -self.weights.revisit_penalty_weight * (1.0 if searched else 0.0),
            "risk": -self.weights.risk_weight * risk - unreachable_penalty,
        }
        score = sum(terms.values())
        frontier.last_score = score
        frontier.score_breakdown = {key: round(value, 4) for key, value in terms.items()}
        frontier.kg_relevance = round(kg_relevance, 4)
        frontier.target_prior = round(target_prior, 4)
        frontier.viewpoint_quality = round(viewpoint_quality, 4)
        return score

    def _target_prior_bonus(self, target_text: str, place_id: str) -> float:
        target = target_text.lower()
        place = place_id.lower()
        for category, places in self.object_priors.items():
            if category in target and any(prior in place for prior in places):
                return 1.0
        return 0.0

    def _kg_relevance(self, target_text: str, place_id: str, frontier: Frontier) -> float:
        _ = place_id
        relevance = float(frontier.kg_relevance)
        target_terms = {
            term for term in target_text.lower().replace("-", " ").split() if len(term) > 2
        }
        if target_terms:
            for node in self.kg.nodes.values():
                labels = set(node.get("labels", []))
                if (
                    not {
                        "Object",
                        "Candidate",
                        "ObjectCandidate",
                        "Observation",
                        "SemanticObservation",
                        "Landmark",
                        "Hazard",
                        "Place",
                        "SpatialRelation",
                    }
                    & labels
                ):
                    continue
                text = " ".join(
                    str(node.get(key, "")).lower()
                    for key in (
                        "label",
                        "category",
                        "target_text",
                        "model_name",
                        "semantic_labels",
                        "scene_ir",
                    )
                )
                if any(term in text for term in target_terms):
                    pose = (
                        node.get("pose_map")
                        or node.get("map_pose")
                        or node.get("last_seen_pose_map")
                    )
                    if isinstance(pose, dict):
                        try:
                            distance = frontier.pose_map.distance_xy(
                                Pose(x=float(pose["x"]), y=float(pose["y"]))
                            )
                        except (KeyError, TypeError, ValueError):
                            continue
                        relevance = max(relevance, max(0.0, 1.0 - distance / 8.0))
        return min(1.0, relevance)

    def _topology_novelty(self, mission_id: str, frontier: Frontier) -> float:
        region = str(frontier.metadata.get("coverage_region") or "")
        if not region:
            return 0.0
        visited_regions = self._searched_coverage_regions(mission_id)
        if region in visited_regions:
            return -1.0
        novelty = 1.0
        frontier_region_xy = _metadata_region_xy(frontier)
        if frontier_region_xy is not None and visited_regions:
            visited_xy = [
                item
                for item in (
                    _metadata_region_xy(self.kg.frontiers[place_id])
                    for place_id in self.kg.searched_places[mission_id]
                    if place_id in self.kg.frontiers
                )
                if item is not None
            ]
            if visited_xy:
                nearest_hops = min(
                    abs(frontier_region_xy[0] - x) + abs(frontier_region_xy[1] - y)
                    for x, y in visited_xy
                )
                if nearest_hops == 1:
                    novelty += 0.6
                elif nearest_hops > 1:
                    novelty -= min(0.5, 0.12 * (nearest_hops - 1))
        return max(-1.0, min(1.6, novelty))

    def _searched_coverage_regions(self, mission_id: str) -> set[str]:
        regions: set[str] = set()
        for place_id in self.kg.searched_places[mission_id]:
            frontier = self.kg.frontiers.get(place_id)
            if frontier is None:
                continue
            region = frontier.metadata.get("coverage_region")
            if region:
                regions.add(str(region))
        for frontier in self.kg.frontiers.values():
            if frontier.status not in {
                FrontierStatus.VISITED,
                FrontierStatus.UNREACHABLE,
                FrontierStatus.REJECTED,
            }:
                continue
            region = frontier.metadata.get("coverage_region")
            if region:
                regions.add(str(region))
        return regions


def load_object_priors(path: Path) -> dict[str, list[str]]:
    if not path.exists():
        return OBJECT_PRIORS
    with path.open("r", encoding="utf-8") as handle:
        loaded = yaml.safe_load(handle) or {}
    return _normalize_priors(loaded.get("object_priors", loaded))


def _normalize_priors(raw: dict[str, Any]) -> dict[str, list[str]]:
    normalized: dict[str, list[str]] = {}
    for category, value in raw.items():
        if isinstance(value, dict):
            places = value.get("likely_places", [])
        else:
            places = value
        if isinstance(places, str):
            places = [places]
        normalized[str(category).lower()] = [str(place).lower() for place in places]
    return normalized


def _decision_reason(frontier: Frontier) -> str:
    parts = []
    if frontier.information_gain > 0:
        parts.append(f"information_gain={frontier.information_gain:.2f}")
    if frontier.kg_relevance > 0:
        parts.append(f"kg_relevance={frontier.kg_relevance:.2f}")
    if frontier.target_prior > 0:
        parts.append(f"target_prior={frontier.target_prior:.2f}")
    if frontier.score_breakdown.get("topology_novelty", 0.0):
        parts.append(f"topology_novelty={frontier.score_breakdown['topology_novelty']:.2f}")
    if frontier.score_breakdown.get("coverage_sweep", 0.0):
        parts.append(f"coverage_sweep={frontier.score_breakdown['coverage_sweep']:.2f}")
    if frontier.semantic_novelty > 0:
        parts.append(f"semantic_novelty={frontier.semantic_novelty:.2f}")
    if frontier.path_cost is not None:
        parts.append(f"path_cost={frontier.path_cost:.2f}")
    if frontier.safety_risk > 0:
        parts.append(f"safety_risk={frontier.safety_risk:.2f}")
    return ", ".join(parts) or "highest weighted frontier score"


def _metadata_float(frontier: Frontier, key: str) -> float:
    try:
        return float(frontier.metadata.get(key, 0.0) or 0.0)
    except (TypeError, ValueError):
        return 0.0


def _metadata_region_xy(frontier: Frontier) -> tuple[int, int] | None:
    raw = frontier.metadata.get("coverage_region_xy")
    if not isinstance(raw, list | tuple) or len(raw) != 2:
        return None
    try:
        return int(raw[0]), int(raw[1])
    except (TypeError, ValueError):
        return None
