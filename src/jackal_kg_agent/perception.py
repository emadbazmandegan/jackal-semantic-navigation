from __future__ import annotations

import os
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from jackal_kg_agent.external_models import (
    Gemma4Verifier,
    ModelUnavailableError,
    NanoOwlDetector,
    SiglipRetriever,
    YoloDetector,
)
from jackal_kg_agent.models import (
    Frontier,
    ObjectCandidate,
    PerceptionDetectResponse,
    Pose,
    WorldObject,
)
from jackal_kg_agent.simulation import SimulatedWorld


class PerceptionEngine(Protocol):
    def detect(self, query: str, robot_pose_map: Pose | None = None) -> list[ObjectCandidate]: ...
    def verify_candidate(self, query: str, candidate: ObjectCandidate) -> ObjectCandidate: ...


def _query_matches_object(query: str, world_object: WorldObject) -> bool:
    target = query.lower()
    if world_object.label.lower() in target or target in world_object.label.lower():
        return True
    if world_object.category.lower() in target:
        color = world_object.attributes.get("color")
        return color is None or color in target or len(target.split()) == 1
    return False


class SimulatedHybridPerceptionEngine:
    """Deterministic YOLO/SigLIP/Gemma-style cascade over the simulated world."""

    def __init__(self, world: SimulatedWorld) -> None:
        self.world = world
        self.max_candidates_per_scan = 3

    def detect(self, query: str, robot_pose_map: Pose | None = None) -> list[ObjectCandidate]:
        pose = robot_pose_map or self.world.start_pose
        candidates: list[ObjectCandidate] = []
        for world_object in self.world.objects:
            distance = pose.distance_xy(world_object.pose_map)
            if distance > world_object.visibility_radius_m:
                continue
            semantic_match = _query_matches_object(query, world_object)
            detector_score = max(0.05, 0.85 - distance * 0.12)
            embedding_bonus = 0.12 if semantic_match else -0.25
            confidence = max(0.01, min(0.99, detector_score + embedding_bonus))
            if confidence < 0.35:
                continue
            candidates.append(
                ObjectCandidate(
                    label=world_object.label,
                    category=world_object.category,
                    confidence=round(confidence, 3),
                    model="hybrid_yolo_siglip_sim",
                    image_crop_ref=f"/data/runs/sim/crops/{world_object.id}.jpg",
                    map_pose=world_object.pose_map,
                    attributes=world_object.attributes,
                )
            )
        candidates.sort(key=lambda item: item.confidence, reverse=True)
        return candidates

    def verify_candidate(self, query: str, candidate: ObjectCandidate) -> ObjectCandidate:
        is_target = _query_matches_candidate(query, candidate)
        vlm_confidence = min(0.98, candidate.confidence + (0.08 if is_target else -0.45))
        candidate.verification = {
            "status": "verified" if is_target and vlm_confidence >= 0.75 else "rejected",
            "vlm_answer": {
                "is_target": is_target,
                "confidence": round(vlm_confidence, 3),
                "object_label": candidate.label,
                "attributes": candidate.attributes,
                "reason": (
                    f"The crop matches the requested target '{query}'."
                    if is_target
                    else f"The crop does not clearly match '{query}'."
                ),
            },
        }
        candidate.confidence = round(vlm_confidence, 3)
        return candidate

    def detect_response(
        self,
        query: str,
        robot_pose_map: Pose | None = None,
        **_: Any,
    ) -> PerceptionDetectResponse:
        start = time.perf_counter()
        candidates = self.detect(query, robot_pose_map)
        latency_ms = (time.perf_counter() - start) * 1000
        return PerceptionDetectResponse(candidates=candidates, latency_ms=round(latency_ms, 3))

    def status(self) -> dict[str, Any]:
        return {
            "mode": "simulation",
            "real_models": False,
            "max_candidates_per_scan": self.max_candidates_per_scan,
            "description": "Deterministic simulation perception oracle.",
        }


@dataclass
class _Track:
    track_id: str
    label: str
    category: str
    bbox_xyxy: list[int]
    smoothed_confidence: float
    hits: int = 0
    age_frames: int = 0
    missed_frames: int = 0


class TemporalCandidateTracker:
    """Small IoU tracker used to smooth open-vocabulary proposal confidence."""

    def __init__(
        self,
        *,
        enabled: bool = True,
        iou_threshold: float = 0.25,
        max_age_frames: int = 10,
        min_hits: int = 2,
        smoothing_alpha: float = 0.55,
    ) -> None:
        self.enabled = enabled
        self.iou_threshold = iou_threshold
        self.max_age_frames = max_age_frames
        self.min_hits = max(1, min_hits)
        self.smoothing_alpha = max(0.0, min(1.0, smoothing_alpha))
        self._tracks: list[_Track] = []
        self._next_id = 1

    @property
    def track_count(self) -> int:
        return len(self._tracks)

    def update(self, query: str, candidates: list[ObjectCandidate]) -> list[ObjectCandidate]:
        if not self.enabled or not candidates:
            return candidates

        for track in self._tracks:
            track.age_frames += 1
            track.missed_frames += 1

        matched_tracks: set[str] = set()
        updated: list[ObjectCandidate] = []
        for candidate in sorted(candidates, key=lambda item: item.confidence, reverse=True):
            track = self._match_track(candidate, matched_tracks)
            raw_confidence = candidate.confidence
            if track is None:
                track = _Track(
                    track_id=f"trk_{self._next_id:04d}",
                    label=candidate.label,
                    category=candidate.category,
                    bbox_xyxy=list(candidate.bbox_xyxy),
                    smoothed_confidence=raw_confidence,
                    hits=0,
                )
                self._next_id += 1
                self._tracks.append(track)
            else:
                track.smoothed_confidence = (
                    self.smoothing_alpha * raw_confidence
                    + (1.0 - self.smoothing_alpha) * track.smoothed_confidence
                )
                track.label = candidate.label
                track.category = candidate.category
                track.bbox_xyxy = list(candidate.bbox_xyxy)
            track.hits += 1
            track.missed_frames = 0
            matched_tracks.add(track.track_id)

            candidate.confidence = round(track.smoothed_confidence, 4)
            candidate.attributes = {
                **candidate.attributes,
                "track_id": track.track_id,
                "track_hits": track.hits,
                "track_age_frames": track.age_frames,
            }
            candidate.verification = {
                **candidate.verification,
                "track_id": track.track_id,
                "track_hits": track.hits,
                "track_age_frames": track.age_frames,
                "track_confirmed": track.hits >= self.min_hits,
                "raw_confidence": round(raw_confidence, 4),
                "smoothed_confidence": candidate.confidence,
                "tracking_query": query,
            }
            updated.append(candidate)

        self._tracks = [
            track for track in self._tracks if track.missed_frames <= self.max_age_frames
        ]
        updated.sort(key=lambda item: item.confidence, reverse=True)
        return updated

    def _match_track(
        self,
        candidate: ObjectCandidate,
        matched_tracks: set[str],
    ) -> _Track | None:
        best_track: _Track | None = None
        best_iou = 0.0
        for track in self._tracks:
            if track.track_id in matched_tracks:
                continue
            if not _track_labels_compatible(track, candidate):
                continue
            iou = _candidate_bbox_iou(track.bbox_xyxy, candidate.bbox_xyxy)
            if iou > best_iou:
                best_iou = iou
                best_track = track
        if best_track is not None and best_iou >= self.iou_threshold:
            return best_track
        return None


class LocalHybridPerceptionEngine:
    """Real local YOLO/SigLIP/Gemma cascade over camera frames.

    The engine is configured through YAML/env and uses dependency-injected
    model adapters so tests can exercise the cascade without downloading large
    weights. In Gazebo/robot profiles this replaces the simulated object oracle:
    if no local models are installed, the result is an explicit empty detection
    rather than a fake success.
    """

    def __init__(
        self,
        *,
        data_dir: Path,
        config: dict[str, Any],
        frame_provider: Callable[[], bytes | None] | None = None,
        nanoowl: NanoOwlDetector | None = None,
        yolo: YoloDetector | None = None,
        retriever: SiglipRetriever | None = None,
        verifier: Gemma4Verifier | None = None,
    ) -> None:
        self.data_dir = data_dir
        self.config = config
        self.frame_provider = frame_provider
        self.frames_dir = self.data_dir / "perception" / "frames"
        self.crops_dir = self.data_dir / "perception" / "crops"
        self.frames_dir.mkdir(parents=True, exist_ok=True)
        self.crops_dir.mkdir(parents=True, exist_ok=True)
        engines = config.get("engines", {})
        nanoowl_cfg = engines.get("nanoowl", {})
        yolo_cfg = engines.get("yolo", {})
        siglip_cfg = engines.get("siglip", {})
        clip_cfg = engines.get("clip", {})
        gemma_cfg = engines.get("gemma4", {})
        color_blob_cfg = engines.get("color_blob", {})
        tracking_cfg = config.get("tracking", {})
        self.nanoowl_enabled = bool(nanoowl_cfg.get("enabled", False))
        self.nanoowl_query_color_check_enabled = _config_bool(
            nanoowl_cfg.get("query_color_check_enabled", False),
            env_name="JACKAL_NANOOWL_QUERY_COLOR_CHECK_ENABLED",
            default=False,
        )
        self.nanoowl_query_color_min_area_ratio = float(
            os.getenv(
                "JACKAL_NANOOWL_QUERY_COLOR_MIN_AREA_RATIO",
                str(nanoowl_cfg.get("query_color_min_area_ratio", 0.01)),
            )
        )
        self.yolo_enabled = bool(yolo_cfg.get("enabled", True))
        self.color_blob_enabled = bool(color_blob_cfg.get("enabled", False))
        self.color_blob_min_area_ratio = float(
            os.getenv(
                "JACKAL_COLOR_BLOB_MIN_AREA_RATIO",
                str(color_blob_cfg.get("min_area_ratio", 0.002)),
            )
        )
        self.color_blob_crop_padding = float(
            os.getenv(
                "JACKAL_COLOR_BLOB_CROP_PADDING",
                str(color_blob_cfg.get("crop_padding", 0.55)),
            )
        )
        self.color_blob_min_padding_px = int(
            os.getenv(
                "JACKAL_COLOR_BLOB_MIN_PADDING_PX",
                str(color_blob_cfg.get("min_padding_px", 56)),
            )
        )
        self.color_blob_max_components = int(
            os.getenv(
                "JACKAL_COLOR_BLOB_MAX_COMPONENTS",
                str(color_blob_cfg.get("max_components", 3)),
            )
        )
        self.color_blob_require_object_shape = _config_bool(
            color_blob_cfg.get("require_object_shape", True),
            env_name="JACKAL_COLOR_BLOB_REQUIRE_OBJECT_SHAPE",
            default=True,
        )
        self.color_blob_min_component_width_px = int(
            os.getenv(
                "JACKAL_COLOR_BLOB_MIN_COMPONENT_WIDTH_PX",
                str(color_blob_cfg.get("min_component_width_px", 6)),
            )
        )
        self.color_blob_min_component_height_px = int(
            os.getenv(
                "JACKAL_COLOR_BLOB_MIN_COMPONENT_HEIGHT_PX",
                str(color_blob_cfg.get("min_component_height_px", 8)),
            )
        )
        self.color_blob_reject_edge_strips = _config_bool(
            color_blob_cfg.get("reject_edge_strips", True),
            env_name="JACKAL_COLOR_BLOB_REJECT_EDGE_STRIPS",
            default=True,
        )
        self.color_blob_reject_sign_poles = _config_bool(
            color_blob_cfg.get("reject_sign_poles", True),
            env_name="JACKAL_COLOR_BLOB_REJECT_SIGN_POLES",
            default=True,
        )
        self.allow_color_query_full_frame_fallback = _config_bool(
            color_blob_cfg.get("allow_color_query_full_frame_fallback", False),
            env_name="JACKAL_ALLOW_COLOR_QUERY_FULL_FRAME_FALLBACK",
            default=False,
        )
        self.siglip_enabled = bool(siglip_cfg.get("enabled", True))
        self.clip_enabled = bool(clip_cfg.get("enabled", False))
        self.gemma_enabled = bool(gemma_cfg.get("enabled", True))
        self.confirmation = config.get("confirmation", {})
        self.max_candidates_per_scan = int(
            os.getenv(
                "JACKAL_MAX_CANDIDATES_PER_SCAN",
                str(gemma_cfg.get("max_candidates_per_scan", 3)),
            )
        )
        self.nanoowl = nanoowl or NanoOwlDetector(
            model=str(nanoowl_cfg.get("model", "google/owlvit-base-patch32")),
            device=nanoowl_cfg.get("device"),
            image_encoder_engine=nanoowl_cfg.get("image_encoder_engine"),
            min_confidence=float(nanoowl_cfg.get("min_confidence", 0.08)),
            max_candidates=int(nanoowl_cfg.get("max_candidates", 8)),
            build_engine_if_missing=_config_bool(
                nanoowl_cfg.get("build_engine_if_missing", False),
                env_name="JACKAL_NANOOWL_BUILD_ENGINE_IF_MISSING",
                default=False,
            ),
            fp16_mode=_config_bool(nanoowl_cfg.get("fp16_mode", True), default=True),
            onnx_opset=int(nanoowl_cfg.get("onnx_opset", 17)),
        )
        self.yolo = yolo or YoloDetector(
            model=str(yolo_cfg.get("model", "yolov8n.pt")),
            device=yolo_cfg.get("device"),
            min_confidence=float(yolo_cfg.get("min_confidence", 0.35)),
        )
        embedding_cfg = siglip_cfg if self.siglip_enabled else clip_cfg
        self.retriever = retriever or SiglipRetriever(
            model=str(embedding_cfg.get("model", "google/siglip-base-patch16-224")),
            device=embedding_cfg.get("device"),
        )
        self.verifier = verifier or Gemma4Verifier(
            model=str(gemma_cfg.get("model", "gemma-4-E2B")),
            hf_model_id=gemma_cfg.get("hf_model_id"),
            device=gemma_cfg.get("device"),
            max_new_tokens=int(gemma_cfg.get("max_new_tokens", 192)),
            torch_dtype=str(gemma_cfg.get("torch_dtype", "auto")),
            quantization=gemma_cfg.get("quantization"),
        )
        self._vlm_planning_lock = threading.Lock()
        self.tracker = TemporalCandidateTracker(
            enabled=_config_bool(tracking_cfg.get("enabled", False), default=False),
            iou_threshold=float(tracking_cfg.get("iou_threshold", 0.25)),
            max_age_frames=int(tracking_cfg.get("max_age_frames", 10)),
            min_hits=int(tracking_cfg.get("min_hits", 2)),
            smoothing_alpha=float(tracking_cfg.get("smoothing_alpha", 0.55)),
        )
        self.require_confirmed_tracks = _config_bool(
            tracking_cfg.get("require_confirmed_tracks", False),
            env_name="JACKAL_REQUIRE_CONFIRMED_TRACKS",
            default=False,
        )
        self.last_diagnostics: dict[str, Any] = {}

    def warmup(self) -> dict[str, Any]:
        """Load local proposal/retrieval models before the mission timer starts."""

        result: dict[str, Any] = {"status": "ok", "models": {}}
        if self.nanoowl_enabled:
            start = time.perf_counter()
            try:
                load = getattr(self.nanoowl, "load", None)
                if load is not None:
                    load()
                result["models"]["nanoowl"] = {
                    "loaded": True,
                    "latency_ms": round((time.perf_counter() - start) * 1000, 3),
                }
            except Exception as exc:  # pragma: no cover - local model runtime boundary
                result["status"] = "partial"
                result["models"]["nanoowl"] = {
                    "loaded": False,
                    "error": str(exc),
                    "latency_ms": round((time.perf_counter() - start) * 1000, 3),
                }
        if self.yolo_enabled:
            start = time.perf_counter()
            try:
                load = getattr(self.yolo, "load", None)
                if load is not None:
                    load()
                result["models"]["yolo"] = {
                    "loaded": True,
                    "latency_ms": round((time.perf_counter() - start) * 1000, 3),
                }
            except Exception as exc:  # pragma: no cover - local model runtime boundary
                result["status"] = "partial"
                result["models"]["yolo"] = {
                    "loaded": False,
                    "error": str(exc),
                    "latency_ms": round((time.perf_counter() - start) * 1000, 3),
                }
        if self.siglip_enabled or self.clip_enabled:
            start = time.perf_counter()
            try:
                load = getattr(self.retriever, "load", None)
                if load is not None:
                    load()
                result["models"]["embedding"] = {
                    "loaded": True,
                    "latency_ms": round((time.perf_counter() - start) * 1000, 3),
                }
            except Exception as exc:  # pragma: no cover - local model runtime boundary
                result["status"] = "partial"
                result["models"]["embedding"] = {
                    "loaded": False,
                    "error": str(exc),
                    "latency_ms": round((time.perf_counter() - start) * 1000, 3),
                }
        return result

    def detect(
        self,
        query: str,
        robot_pose_map: Pose | None = None,
        *,
        rgb_image_ref: str | Path | None = None,
    ) -> list[ObjectCandidate]:
        self.last_diagnostics = {
            "engine": "local_hybrid",
            "query": query,
            "nanoowl_enabled": self.nanoowl_enabled,
            "yolo_enabled": self.yolo_enabled,
            "embedding_enabled": self.siglip_enabled or self.clip_enabled,
            "gemma_enabled": self.gemma_enabled,
            "tracking_enabled": self.tracker.enabled,
            "errors": [],
        }
        image_ref = self._resolve_image_ref(rgb_image_ref)
        if image_ref is None:
            self.last_diagnostics["errors"].append("No camera frame or image_ref available.")
            return []

        candidates: list[ObjectCandidate] = []
        nanoowl_attempted = False
        if self.nanoowl_enabled:
            nanoowl_attempted = True
            try:
                candidates = self.nanoowl.detect(
                    image_ref,
                    query=query,
                    crop_dir=self.crops_dir,
                    robot_pose_map=robot_pose_map,
                )
                self.last_diagnostics["nanoowl_candidate_count"] = len(candidates)
                candidates = self._filter_nanoowl_candidates_by_query_color(query, candidates)
            except ModelUnavailableError as exc:
                self.last_diagnostics["errors"].append(str(exc))
            except Exception as exc:  # pragma: no cover - model runtime boundary
                self.last_diagnostics["errors"].append(f"NanoOWL failed: {exc}")

        if not candidates and self.yolo_enabled:
            try:
                candidates = self.yolo.detect(
                    image_ref,
                    query=query,
                    crop_dir=self.crops_dir,
                    robot_pose_map=robot_pose_map,
                )
                candidates = self._filter_yolo_candidates_by_query_color(query, candidates)
            except ModelUnavailableError as exc:
                self.last_diagnostics["errors"].append(str(exc))
            except Exception as exc:  # pragma: no cover - model runtime boundary
                self.last_diagnostics["errors"].append(f"YOLO failed: {exc}")

        color_blob_attempted = False
        if not candidates:
            if self.color_blob_enabled:
                color_blob_attempted = _proposal_color(query) is not None
                candidates = self._detect_color_blob(query, image_ref, robot_pose_map)
                if candidates and self.yolo_enabled:
                    self._refine_color_candidates_with_yolo(query, candidates)
                if candidates and _requires_yolo_refinement_for_color_candidates(query):
                    before_count = len(candidates)
                    candidates = [
                        candidate
                        for candidate in candidates
                        if not candidate.model.startswith("color_blob")
                        or "+yolo:" in candidate.model
                    ]
                    if len(candidates) != before_count:
                        self.last_diagnostics["color_blob_yolo_required_filter"] = {
                            "before": before_count,
                            "after": len(candidates),
                        }

        if not candidates:
            if nanoowl_attempted and not self.yolo_enabled and not self.color_blob_enabled:
                self.last_diagnostics["candidate_count"] = 0
                self.last_diagnostics["nanoowl_no_candidate_fallback"] = "skipped"
                return []
            if color_blob_attempted and not self.allow_color_query_full_frame_fallback:
                self.last_diagnostics["candidate_count"] = 0
                self.last_diagnostics["color_query_full_frame_fallback"] = "skipped"
                return []
            candidates = [self._full_frame_candidate(query, image_ref, robot_pose_map)]

        candidates = self._score_open_vocab(query, candidates)
        candidates = self._track_and_smooth(query, candidates)
        candidates = self._filter_candidates(candidates)
        candidates.sort(key=lambda item: item.confidence, reverse=True)
        self.last_diagnostics["candidate_count"] = len(candidates)
        return candidates

    def _refine_color_candidates_with_yolo(
        self,
        query: str,
        candidates: list[ObjectCandidate],
    ) -> None:
        """Run YOLO on proposal crops so small/oblique bags can still use YOLO.

        Full-frame YOLO often misses the target in the warehouse camera view
        because the backpack is small and partially side-on. The color proposal
        supplies an object crop; YOLO then contributes a bag-family class check
        before the mandatory VLM verifier makes the final decision.
        """

        diagnostics: list[dict[str, Any]] = []
        for candidate in candidates:
            if not candidate.image_crop_ref or not candidate.model.startswith("color_blob"):
                continue
            try:
                proposals = self.yolo.detect(
                    candidate.image_crop_ref,
                    query=query,
                    crop_dir=None,
                    robot_pose_map=candidate.map_pose,
                )
            except ModelUnavailableError as exc:
                self.last_diagnostics["errors"].append(str(exc))
                return
            except Exception as exc:  # pragma: no cover - model runtime boundary
                self.last_diagnostics["errors"].append(f"YOLO crop refinement failed: {exc}")
                continue
            if not proposals:
                diagnostics.append(
                    {
                        "candidate_id": candidate.candidate_id,
                        "status": "no_yolo_bag_family_match",
                    }
                )
                continue
            proposal = proposals[0]
            detector_score = candidate.confidence
            candidate.model = f"{candidate.model}+{proposal.model}"
            candidate.verification = {
                **candidate.verification,
                "yolo_refinement": {
                    "label": proposal.label,
                    "category": proposal.category,
                    "confidence": proposal.confidence,
                    "bbox_xyxy_in_crop": proposal.bbox_xyxy,
                    "model": proposal.model,
                },
                "detector_score": detector_score,
            }
            if candidate.category.lower() in {"unknown", "object", "proposal"}:
                target_category = _infer_category(query) or proposal.category
                candidate.category = target_category
            if candidate.label.lower().endswith("proposal"):
                candidate.label = f"{_query_color(query) or ''} {candidate.category}".strip()
            candidate.confidence = round(max(candidate.confidence, proposal.confidence), 4)
            diagnostics.append(
                {
                    "candidate_id": candidate.candidate_id,
                    "status": "yolo_bag_family_match",
                    "label": proposal.label,
                    "confidence": proposal.confidence,
                    "model": proposal.model,
                }
            )
        if diagnostics:
            self.last_diagnostics["yolo_crop_refinement"] = diagnostics

    def _filter_yolo_candidates_by_query_color(
        self,
        query: str,
        candidates: list[ObjectCandidate],
    ) -> list[ObjectCandidate]:
        color = _query_color(query)
        if color is None or not candidates:
            return candidates
        min_ratio = float(os.getenv("JACKAL_YOLO_COLOR_MIN_AREA_RATIO", "0.008"))
        kept: list[ObjectCandidate] = []
        rejected: list[dict[str, Any]] = []
        for candidate in candidates:
            if not candidate.model.startswith("yolo:") or not candidate.image_crop_ref:
                kept.append(candidate)
                continue
            ratio = _color_ratio_in_image(candidate.image_crop_ref, color)
            if ratio is None:
                candidate.verification = {
                    **candidate.verification,
                    "query_color_ratio": None,
                    "query_color_check": "unavailable",
                }
                kept.append(candidate)
                continue
            if ratio >= min_ratio:
                candidate.attributes.setdefault("color", color)
                candidate.verification = {
                    **candidate.verification,
                    "query_color_ratio": round(ratio, 5),
                }
                kept.append(candidate)
            else:
                rejected.append(
                    {
                        "candidate_id": candidate.candidate_id,
                        "label": candidate.label,
                        "model": candidate.model,
                        "color": color,
                        "ratio": round(ratio, 5),
                        "min_ratio": min_ratio,
                    }
                )
        if rejected:
            self.last_diagnostics["yolo_color_rejected"] = rejected
        return kept

    def _filter_nanoowl_candidates_by_query_color(
        self,
        query: str,
        candidates: list[ObjectCandidate],
    ) -> list[ObjectCandidate]:
        if not self.nanoowl_query_color_check_enabled:
            return candidates
        color = _query_color(query)
        if color is None or not candidates:
            return candidates
        kept: list[ObjectCandidate] = []
        rejected: list[dict[str, Any]] = []
        for candidate in candidates:
            if not candidate.model.startswith("nanoowl_trt:") or not candidate.image_crop_ref:
                kept.append(candidate)
                continue
            ratio = _color_ratio_in_image(candidate.image_crop_ref, color)
            if ratio is None:
                candidate.verification = {
                    **candidate.verification,
                    "query_color_ratio": None,
                    "query_color_check": "unavailable",
                }
                kept.append(candidate)
                continue
            candidate.verification = {
                **candidate.verification,
                "query_color_ratio": round(ratio, 5),
                "query_color_check": "passed"
                if ratio >= self.nanoowl_query_color_min_area_ratio
                else "rejected",
            }
            if ratio >= self.nanoowl_query_color_min_area_ratio:
                candidate.attributes["color"] = color
                kept.append(candidate)
            else:
                rejected.append(
                    {
                        "candidate_id": candidate.candidate_id,
                        "label": candidate.label,
                        "model": candidate.model,
                        "color": color,
                        "ratio": round(ratio, 5),
                        "min_ratio": self.nanoowl_query_color_min_area_ratio,
                    }
                )
        if rejected:
            self.last_diagnostics["nanoowl_color_rejected"] = rejected
        return kept

    def verify_candidate(self, query: str, candidate: ObjectCandidate) -> ObjectCandidate:
        if not self.gemma_enabled:
            return self._accept_without_vlm_if_allowed(query, candidate)
        require_warm = os.getenv("JACKAL_VLM_VERIFY_REQUIRE_WARM", "").strip().lower() in {
            "1",
            "true",
            "yes",
            "on",
        }
        if require_warm and not bool(getattr(self.verifier, "loaded", False)):
            candidate.verification = {
                "status": "skipped_cold_start",
                "vlm_answer": {
                    "is_target": False,
                    "confidence": 0.0,
                    "object_label": candidate.label,
                    "attributes": candidate.attributes,
                    "reason": (
                        "Skipped Gemma verification because the persistent VLM is still "
                        "warming; local search continues instead of blocking navigation."
                    ),
                    "model": getattr(self.verifier, "model_id", "gemma"),
                },
            }
            return candidate
        try:
            return self.verifier.verify(query, candidate, candidate.image_crop_ref)
        except ModelUnavailableError as exc:
            candidate.verification = {
                "status": "unavailable",
                "vlm_answer": {
                    "is_target": False,
                    "confidence": 0.0,
                    "object_label": candidate.label,
                    "attributes": candidate.attributes,
                    "reason": str(exc),
                },
            }
            return candidate
        except Exception as exc:  # pragma: no cover - model runtime boundary
            candidate.verification = {
                "status": "error",
                "vlm_answer": {
                    "is_target": False,
                    "confidence": 0.0,
                    "object_label": candidate.label,
                    "attributes": candidate.attributes,
                    "reason": f"Gemma verifier failed: {exc}",
                },
            }
            return candidate

    def plan_next_frontier(
        self,
        *,
        query: str,
        robot_pose: Pose,
        frontiers: list[Frontier],
    ) -> dict[str, Any]:
        if not self._vlm_planning_lock.acquire(blocking=False):
            return {
                "status": "busy",
                "reason": "Gemma frontier planner is already running.",
                "model": getattr(self.verifier, "model_id", None),
            }
        if not self.gemma_enabled:
            self._vlm_planning_lock.release()
            return {"status": "disabled", "reason": "Gemma planning requires the Gemma engine."}
        try:
            require_warm = os.getenv("JACKAL_VLM_PLANNING_REQUIRE_WARM", "").strip().lower() in {
                "1",
                "true",
                "yes",
                "on",
            }
            if require_warm and not getattr(self.verifier, "loaded", False):
                return {
                    "status": "skipped",
                    "reason": "Skipping cold-start Gemma planning; local frontier ranking remains active.",
                    "model": getattr(self.verifier, "model_id", None),
                }
            image_ref = self._resolve_image_ref(None)
            if image_ref is None:
                return {
                    "status": "unavailable",
                    "reason": "No camera frame is available for VLM planning.",
                }
            summaries = [
                {
                    "frontier_id": frontier.id,
                    "x": round(frontier.pose_map.x, 2),
                    "y": round(frontier.pose_map.y, 2),
                    "yaw": round(frontier.pose_map.yaw, 2),
                    "information_gain": round(frontier.information_gain, 3),
                    "place_id": frontier.place_id,
                    "frontier_type": frontier.frontier_type,
                    "path_cost": frontier.path_cost,
                    "nav2_reachable": frontier.nav2_reachable,
                    "safety_risk": round(frontier.safety_risk, 3),
                    "semantic_novelty": round(frontier.semantic_novelty, 3),
                    "kg_relevance": round(frontier.kg_relevance, 3),
                    "target_prior": round(frontier.target_prior, 3),
                    "viewpoint_quality": frontier.viewpoint_quality,
                    "score_breakdown": frontier.score_breakdown,
                }
                for frontier in frontiers
            ]
            try:
                return self.verifier.plan_frontier(
                    query=query,
                    robot_pose=robot_pose,
                    frontiers=summaries,
                    image_ref=image_ref,
                )
            except ModelUnavailableError as exc:
                return {"status": "unavailable", "reason": str(exc)}
            except Exception as exc:  # pragma: no cover - model runtime boundary
                return {"status": "error", "reason": f"Gemma planner failed: {exc}"}
        finally:
            if self._vlm_planning_lock.locked():
                self._vlm_planning_lock.release()

    def describe_scene(
        self,
        *,
        query: str,
        robot_pose: Pose,
        frontiers: list[Frontier],
        map_summary: dict[str, Any] | None = None,
        point_cloud_summary: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if not self.gemma_enabled:
            return {"status": "disabled", "reason": "Scene IR requires the Gemma engine."}
        require_warm = os.getenv("JACKAL_SEMANTIC_MAP_REQUIRE_WARM", "1").strip().lower() in {
            "1",
            "true",
            "yes",
            "on",
        }
        if require_warm and not getattr(self.verifier, "loaded", False):
            return {
                "status": "skipped",
                "reason": "Skipping cold-start Gemma scene IR; semantic map will run once the persistent VLM is warm.",
                "model": getattr(self.verifier, "model_id", None),
            }
        image_ref = self._resolve_image_ref(None)
        if image_ref is None:
            return {"status": "unavailable", "reason": "No camera frame is available for scene IR."}
        frontier_payloads = [
            {
                "frontier_id": frontier.id,
                "x": round(frontier.pose_map.x, 2),
                "y": round(frontier.pose_map.y, 2),
                "yaw": round(frontier.pose_map.yaw, 2),
                "information_gain": round(frontier.information_gain, 3),
                "frontier_type": frontier.frontier_type,
                "path_cost": frontier.path_cost,
                "nav2_reachable": frontier.nav2_reachable,
                "safety_risk": round(frontier.safety_risk, 3),
            }
            for frontier in frontiers
        ]
        start = time.perf_counter()
        try:
            result = self.verifier.describe_scene(
                query=query,
                robot_pose=robot_pose,
                frontiers=frontier_payloads,
                image_ref=image_ref,
                map_summary=map_summary,
                point_cloud_summary=point_cloud_summary,
            )
            result["image_ref"] = str(image_ref)
            result["latency_ms"] = round((time.perf_counter() - start) * 1000, 3)
            return result
        except ModelUnavailableError as exc:
            return {"status": "unavailable", "reason": str(exc), "image_ref": str(image_ref)}
        except Exception as exc:  # pragma: no cover - model runtime boundary
            return {
                "status": "error",
                "reason": f"Gemma scene IR failed: {exc}",
                "image_ref": str(image_ref),
            }

    def detect_response(
        self,
        query: str,
        robot_pose_map: Pose | None = None,
        *,
        rgb_image_ref: str | Path | None = None,
    ) -> PerceptionDetectResponse:
        start = time.perf_counter()
        candidates = self.detect(query, robot_pose_map, rgb_image_ref=rgb_image_ref)
        latency_ms = (time.perf_counter() - start) * 1000
        return PerceptionDetectResponse(candidates=candidates, latency_ms=round(latency_ms, 3))

    def status(self) -> dict[str, Any]:
        verifier_status = getattr(self.verifier, "status", lambda: None)()
        return {
            "mode": "local_hybrid",
            "real_models": True,
            "max_candidates_per_scan": self.max_candidates_per_scan,
            "nanoowl": {
                "enabled": self.nanoowl_enabled,
                "available": bool(getattr(self.nanoowl, "available", False)),
                "model": getattr(self.nanoowl, "model_name", None),
                "engine": str(getattr(self.nanoowl, "image_encoder_engine", "")),
                "query_color_check_enabled": self.nanoowl_query_color_check_enabled,
                "query_color_min_area_ratio": self.nanoowl_query_color_min_area_ratio,
            },
            "yolo": {
                "enabled": self.yolo_enabled,
                "available": self.yolo.available,
                "model": getattr(self.yolo, "model_name", None),
            },
            "color_blob": {
                "enabled": self.color_blob_enabled,
                "available": True,
                "model": "pil_numpy_color_blob_sanity",
                "reject_sign_poles": self.color_blob_reject_sign_poles,
                "allow_color_query_full_frame_fallback": self.allow_color_query_full_frame_fallback,
            },
            "embedding": {
                "enabled": self.siglip_enabled or self.clip_enabled,
                "available": self.retriever.available,
                "model": getattr(self.retriever, "model_name", None),
            },
            "gemma4": {
                "enabled": self.gemma_enabled,
                "available": bool(getattr(self.verifier, "available", True)),
                "model": getattr(self.verifier, "model_id", None),
                "quantization": getattr(self.verifier, "quantization", None),
                "loaded": bool(getattr(self.verifier, "loaded", False)),
                "persistent": bool(
                    isinstance(verifier_status, dict)
                    and verifier_status.get("mode") == "persistent_gemma"
                ),
                "service": verifier_status,
            },
            "vlm_planning": {
                "enabled": os.getenv("JACKAL_VLM_PLANNING_ENABLED", "").strip().lower()
                in {"1", "true", "yes", "on"},
                "model": getattr(self.verifier, "model_id", None),
            },
            "semantic_map": {
                "enabled": os.getenv("JACKAL_SEMANTIC_MAP_ENABLED", "").strip().lower()
                in {"1", "true", "yes", "on"},
                "model": getattr(self.verifier, "model_id", None),
            },
            "tracking": {
                "enabled": self.tracker.enabled,
                "track_count": self.tracker.track_count,
                "min_hits": self.tracker.min_hits,
                "require_confirmed_tracks": self.require_confirmed_tracks,
            },
            "last_diagnostics": self.last_diagnostics,
        }

    def _resolve_image_ref(self, rgb_image_ref: str | Path | None) -> Path | None:
        if rgb_image_ref:
            path = Path(rgb_image_ref)
            return path if path.exists() else None
        if self.frame_provider is None:
            return None
        frame = self.frame_provider()
        if not frame:
            return None
        path = self.frames_dir / f"frame_{time.time_ns()}.jpg"
        path.write_bytes(frame)
        return path

    def _full_frame_candidate(
        self,
        query: str,
        image_ref: Path,
        robot_pose_map: Pose | None,
    ) -> ObjectCandidate:
        return ObjectCandidate(
            label=query,
            category=_infer_category(query),
            bbox_xyxy=[0, 0, 0, 0],
            confidence=0.2,
            model="full_frame_open_vocab_proposal",
            image_crop_ref=str(image_ref),
            map_pose=robot_pose_map,
            attributes={},
        )

    def _detect_color_blob(
        self,
        query: str,
        image_ref: Path,
        robot_pose_map: Pose | None,
    ) -> list[ObjectCandidate]:
        color = _proposal_color(query)
        if color is None:
            return []
        explicit_color = _query_color(query) is not None
        try:
            import numpy as np
            from PIL import Image
        except ImportError as exc:
            self.last_diagnostics["errors"].append(f"Color blob detector unavailable: {exc}")
            return []

        image = Image.open(image_ref).convert("RGB")
        array = np.asarray(image).astype("int16")
        mask = _color_mask(array, color)
        total_area_ratio = float(mask.sum()) / float(mask.size)
        if total_area_ratio < self.color_blob_min_area_ratio:
            self.last_diagnostics["errors"].append(
                f"No {color} region above area threshold {self.color_blob_min_area_ratio}."
            )
            return []

        category = _infer_category(query)
        min_pixels = max(8, int(mask.size * self.color_blob_min_area_ratio))
        if category.lower() == "traffic cone" and color == "orange":
            min_pixels = max(4, int(min_pixels * 0.25))
        components = _color_components(mask, min_pixels=min_pixels)
        if not components and category.lower() == "traffic cone" and color == "orange":
            ys, xs = np.where(mask)
            if xs.size and ys.size:
                components = [
                    {
                        "x1": int(xs.min()),
                        "y1": int(ys.min()),
                        "x2": int(xs.max()) + 1,
                        "y2": int(ys.max()) + 1,
                        "area": int(xs.size),
                        "area_ratio": float(xs.size) / float(max(1, mask.size)),
                    }
                ]
        diagnostics: dict[str, Any] = {
            "color": color,
            "total_area_ratio": round(total_area_ratio, 5),
            "component_count": len(components),
            "max_components": self.color_blob_max_components,
            "crop_padding": self.color_blob_crop_padding,
            "min_padding_px": self.color_blob_min_padding_px,
            "require_object_shape": self.color_blob_require_object_shape,
            "accepted": [],
            "rejected": [],
        }

        candidates: list[ObjectCandidate] = []
        cluster_candidate = self._detect_color_blob_cluster(
            query=query,
            color=color,
            category=category,
            components=components,
            image=image,
            image_ref=image_ref,
            robot_pose_map=robot_pose_map,
            diagnostics=diagnostics,
        )
        if cluster_candidate is not None:
            self.last_diagnostics["color_blob"] = diagnostics
            return [cluster_candidate]

        for component in components:
            raw_bbox = [
                component["x1"],
                component["y1"],
                component["x2"],
                component["y2"],
            ]
            hard_reject_reason = _color_blob_hard_reject_reason(
                raw_bbox,
                image.width,
                image.height,
                min_width_px=self.color_blob_min_component_width_px,
                min_height_px=self.color_blob_min_component_height_px,
                reject_edge_strips=self.color_blob_reject_edge_strips,
                category=category,
                color=color,
            )
            if hard_reject_reason:
                diagnostics["rejected"].append(
                    {
                        "bbox_xyxy": raw_bbox,
                        "area_ratio": round(component["area_ratio"], 5),
                        "reason": hard_reject_reason,
                    }
                )
                continue
            category_reject_reason = _category_color_component_reject_reason(
                raw_bbox,
                image.width,
                image.height,
                category=category,
                color=color,
                area_ratio=float(component["area_ratio"]),
            )
            if category_reject_reason:
                diagnostics["rejected"].append(
                    {
                        "bbox_xyxy": raw_bbox,
                        "area_ratio": round(component["area_ratio"], 5),
                        "reason": category_reject_reason,
                    }
                )
                continue
            semantic_reject_reason = _target_color_blob_reject_reason(
                raw_bbox,
                components,
                image.width,
                image.height,
                color=color,
                category=category,
                reject_sign_poles=self.color_blob_reject_sign_poles,
            )
            if semantic_reject_reason:
                diagnostics["rejected"].append(
                    {
                        "bbox_xyxy": raw_bbox,
                        "area_ratio": round(component["area_ratio"], 5),
                        "reason": semantic_reject_reason,
                    }
                )
                continue
            shape = _object_shape_score(raw_bbox, image.width, image.height, category)
            if self.color_blob_require_object_shape and shape["rejected"]:
                diagnostics["rejected"].append(
                    {
                        "bbox_xyxy": raw_bbox,
                        "area_ratio": round(component["area_ratio"], 5),
                        "reason": shape["reason"],
                    }
                )
                continue
            bbox = _expand_bbox(
                raw_bbox,
                image.width,
                image.height,
                padding_ratio=self.color_blob_crop_padding,
                min_padding_px=self.color_blob_min_padding_px,
            )
            crop_ref = self._write_crop(image, image_ref, bbox)
            confidence = min(
                0.95,
                0.42 + component["area_ratio"] * 45.0 + float(shape["score"]) * 0.18,
            )
            if not explicit_color and category.lower() in {"potted plant", "plant", "laptop"}:
                confidence = max(confidence, 0.74 + min(0.08, float(shape["score"]) * 0.08))
            if category.lower() == "traffic cone" and color == "orange":
                confidence = max(confidence, 0.74 + min(0.12, float(shape["score"]) * 0.12))
            label, proposal_category = _color_blob_candidate_identity(
                color,
                category,
                vlm_required=self.gemma_enabled
                and bool(self.confirmation.get("require_vlm_verification", True)),
                explicit_color=explicit_color,
            )
            candidate = ObjectCandidate(
                label=label,
                category=proposal_category,
                bbox_xyxy=bbox,
                confidence=round(confidence, 4),
                model="color_blob_sanity",
                image_crop_ref=str(crop_ref),
                map_pose=robot_pose_map,
                attributes={"color": color},
            )
            candidates.append(candidate)
            diagnostics["accepted"].append(
                {
                    "raw_bbox_xyxy": raw_bbox,
                    "crop_bbox_xyxy": bbox,
                    "area_ratio": round(component["area_ratio"], 5),
                    "shape_score": round(float(shape["score"]), 4),
                    "confidence": candidate.confidence,
                }
            )
            if len(candidates) >= self.color_blob_max_components:
                break

        if not candidates:
            self.last_diagnostics["errors"].append(
                f"{color} regions were present but none matched object-shaped proposal constraints."
            )
        self.last_diagnostics["color_blob"] = diagnostics
        return candidates

    def _detect_color_blob_cluster(
        self,
        *,
        query: str,
        color: str,
        category: str,
        components: list[dict[str, Any]],
        image,
        image_ref: Path,
        robot_pose_map: Pose | None,
        diagnostics: dict[str, Any],
    ) -> ObjectCandidate | None:
        if not self.gemma_enabled:
            return None
        if color != "red" or category.lower() not in {"backpack", "bag", "knapsack"}:
            return None
        eligible: list[dict[str, Any]] = []
        for component in components:
            width = int(component["x2"]) - int(component["x1"])
            height = int(component["y2"]) - int(component["y1"])
            if width < self.color_blob_min_component_width_px:
                continue
            if height < self.color_blob_min_component_height_px:
                continue
            eligible.append(component)
        if len(eligible) < 2:
            return None
        cluster_bbox = [
            min(int(component["x1"]) for component in eligible),
            min(int(component["y1"]) for component in eligible),
            max(int(component["x2"]) for component in eligible),
            max(int(component["y2"]) for component in eligible),
        ]
        shape = _object_shape_score(cluster_bbox, image.width, image.height, category)
        red_area_ratio = sum(float(component["area_ratio"]) for component in eligible)
        if red_area_ratio < self.color_blob_min_area_ratio * 4:
            diagnostics["rejected"].append(
                {
                    "bbox_xyxy": cluster_bbox,
                    "area_ratio": round(red_area_ratio, 5),
                    "reason": "cluster_red_area_too_small",
                }
            )
            return None
        if shape["rejected"]:
            diagnostics["rejected"].append(
                {
                    "bbox_xyxy": cluster_bbox,
                    "area_ratio": round(red_area_ratio, 5),
                    "reason": f"cluster_{shape['reason']}",
                }
            )
            return None
        bbox = _expand_bbox(
            cluster_bbox,
            image.width,
            image.height,
            padding_ratio=self.color_blob_crop_padding,
            min_padding_px=self.color_blob_min_padding_px,
        )
        crop_ref = self._write_crop(image, image_ref, bbox)
        confidence = min(0.96, 0.46 + red_area_ratio * 8.0 + float(shape["score"]) * 0.18)
        label, proposal_category = _color_blob_candidate_identity(
            color,
            category,
            vlm_required=self.gemma_enabled
            and bool(self.confirmation.get("require_vlm_verification", True)),
            explicit_color=True,
        )
        candidate = ObjectCandidate(
            label=label,
            category=proposal_category,
            bbox_xyxy=bbox,
            confidence=round(confidence, 4),
            model="color_blob_cluster_sanity",
            image_crop_ref=str(crop_ref),
            map_pose=robot_pose_map,
            attributes={"color": color},
        )
        diagnostics["accepted"].append(
            {
                "raw_bbox_xyxy": cluster_bbox,
                "crop_bbox_xyxy": bbox,
                "area_ratio": round(red_area_ratio, 5),
                "shape_score": round(float(shape["score"]), 4),
                "confidence": candidate.confidence,
                "cluster_component_count": len(eligible),
                "query": query,
            }
        )
        return candidate

    def _write_crop(self, image, image_ref: Path, bbox: list[int]) -> Path:
        x1, y1, x2, y2 = bbox
        crop = image.crop((x1, y1, max(x1 + 1, x2), max(y1 + 1, y2)))
        crop_path = (
            self.crops_dir / f"{image_ref.stem}_crop_{len(list(self.crops_dir.glob('*')))}.jpg"
        )
        crop.save(crop_path, format="JPEG")
        return crop_path

    def _score_open_vocab(
        self,
        query: str,
        candidates: list[ObjectCandidate],
    ) -> list[ObjectCandidate]:
        if not (self.siglip_enabled or self.clip_enabled):
            return candidates
        refs = [candidate.image_crop_ref for candidate in candidates if candidate.image_crop_ref]
        if not refs:
            return candidates
        try:
            scores = dict(self.retriever.score(query, refs))
        except ModelUnavailableError as exc:
            self.last_diagnostics["errors"].append(str(exc))
            return candidates
        except Exception as exc:  # pragma: no cover - model runtime boundary
            self.last_diagnostics["errors"].append(f"Open-vocabulary scorer failed: {exc}")
            return candidates
        for candidate in candidates:
            if not candidate.image_crop_ref or candidate.image_crop_ref not in scores:
                continue
            embedding_score = scores[candidate.image_crop_ref]
            detector_score = candidate.confidence
            fused = detector_score * 0.55 + embedding_score * 0.45
            candidate.confidence = round(max(detector_score, fused), 4)
            candidate.model = f"{candidate.model}+siglip"
            candidate.verification = {
                **candidate.verification,
                "status": "unverified",
                "vlm_answer": None,
                "embedding_score": round(embedding_score, 4),
                "detector_score": round(detector_score, 4),
                "fused_score": candidate.confidence,
            }
        return candidates

    def _track_and_smooth(
        self,
        query: str,
        candidates: list[ObjectCandidate],
    ) -> list[ObjectCandidate]:
        candidates = self.tracker.update(query, candidates)
        if not self.tracker.enabled:
            return candidates
        before_count = len(candidates)
        if self.require_confirmed_tracks:
            candidates = [
                candidate
                for candidate in candidates
                if bool(candidate.verification.get("track_confirmed", False))
            ]
        self.last_diagnostics["tracking"] = {
            "before": before_count,
            "after": len(candidates),
            "track_count": self.tracker.track_count,
            "require_confirmed_tracks": self.require_confirmed_tracks,
        }
        return candidates

    def _filter_candidates(self, candidates: list[ObjectCandidate]) -> list[ObjectCandidate]:
        min_detector = float(self.confirmation.get("min_detector_score", 0.35))
        min_embedding = float(self.confirmation.get("min_embedding_score", 0.25))
        min_fused = float(self.confirmation.get("min_fused_confidence", 0.80))
        allow_full_frame_vlm = bool(self.confirmation.get("allow_full_frame_vlm", False)) or (
            os.getenv("JACKAL_ALLOW_FULL_FRAME_VLM", "").strip().lower()
            in {"1", "true", "yes", "on"}
        )
        filtered: list[ObjectCandidate] = []
        for candidate in candidates:
            embedding_score = candidate.verification.get("embedding_score")
            if candidate.model.startswith("full_frame"):
                if not allow_full_frame_vlm:
                    continue
            if not candidate.model.startswith("full_frame") and candidate.confidence < min_detector:
                continue
            if embedding_score is not None and embedding_score < min_embedding:
                continue
            if not self.gemma_enabled and candidate.confidence < min_fused:
                continue
            filtered.append(candidate)
        return filtered

    def _accept_without_vlm_if_allowed(
        self,
        query: str,
        candidate: ObjectCandidate,
    ) -> ObjectCandidate:
        require_vlm = bool(self.confirmation.get("require_vlm_verification", True))
        min_fused = float(self.confirmation.get("min_fused_confidence", 0.80))
        if require_vlm or candidate.confidence < min_fused:
            candidate.verification = {
                "status": "unavailable",
                "vlm_answer": {
                    "is_target": False,
                    "confidence": candidate.confidence,
                    "object_label": candidate.label,
                    "attributes": candidate.attributes,
                    "reason": "VLM verification is disabled but required by the active threshold policy.",
                },
            }
            return candidate
        candidate.verification = {
            "status": "verified",
            "vlm_answer": {
                "is_target": _query_matches_candidate(query, candidate),
                "confidence": candidate.confidence,
                "object_label": candidate.label,
                "attributes": candidate.attributes,
                "reason": "Accepted by detector/retriever thresholds with VLM disabled.",
            },
        }
        return candidate


def _query_matches_candidate(query: str, candidate: ObjectCandidate) -> bool:
    target = query.lower()
    color = str(candidate.attributes.get("color", "")).lower()
    if candidate.label.lower() in target or target in candidate.label.lower():
        return True
    if candidate.category.lower() in target:
        return not color or color in target or len(target.split()) == 1
    return False


def _track_labels_compatible(track: _Track, candidate: ObjectCandidate) -> bool:
    track_category = track.category.lower()
    candidate_category = candidate.category.lower()
    if track_category and candidate_category and track_category == candidate_category:
        return True
    track_label = track.label.lower()
    candidate_label = candidate.label.lower()
    return bool(track_label and candidate_label and track_label == candidate_label)


def _candidate_bbox_iou(a: list[int], b: list[int]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    inter_w = max(0, ix2 - ix1)
    inter_h = max(0, iy2 - iy1)
    intersection = inter_w * inter_h
    if intersection <= 0:
        return 0.0
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = area_a + area_b - intersection
    return float(intersection) / float(union) if union > 0 else 0.0


def _infer_category(query: str) -> str:
    normalized = " ".join(query.lower().replace("-", " ").split())
    aliases = {
        "backpack": {"backpack", "bag", "knapsack", "rucksack", "schoolbag", "bookbag"},
        "suitcase": {"suitcase", "luggage", "roller bag", "rolling bag"},
        "bottle": {"bottle", "water bottle"},
        "cup": {"cup", "mug", "coffee cup"},
        "potted plant": {"potted plant", "plant", "flower pot", "flowerpot"},
        "laptop": {"laptop", "computer", "notebook computer"},
        "hard hat": {"hard hat", "helmet", "construction helmet", "safety helmet"},
        "traffic cone": {"traffic cone", "cone", "safety cone"},
        "stop sign": {"stop sign"},
    }
    for category, category_aliases in aliases.items():
        if any(alias in normalized for alias in category_aliases):
            return category
    words = [word for word in query.lower().replace("-", " ").split() if word not in COLORS]
    if not words:
        return query.lower()
    stopwords = {"my", "a", "an", "the", "find", "look", "for"}
    words = [word for word in words if word not in stopwords]
    return words[-1] if words else query.lower()


def _color_blob_candidate_identity(
    color: str,
    category: str,
    *,
    vlm_required: bool,
    explicit_color: bool,
) -> tuple[str, str]:
    if not explicit_color and category.lower() not in {"unknown", "object", "proposal"}:
        return category, category
    if not vlm_required:
        return f"{color} {category}", category
    return f"{color} object proposal", "unknown"


def _requires_yolo_refinement_for_color_candidates(query: str) -> bool:
    if not _config_bool(
        None,
        env_name="JACKAL_REQUIRE_YOLO_REFINEMENT_FOR_COLOR_CANDIDATES",
        default=False,
    ):
        return False
    if _config_bool(
        None,
        env_name="JACKAL_REQUIRE_YOLO_REFINEMENT_FOR_ALL_COLOR_CANDIDATES",
        default=False,
    ):
        return True
    return _infer_category(query).lower() in {"backpack", "bag", "knapsack"}


def _config_bool(value: Any, *, env_name: str | None = None, default: bool) -> bool:
    if env_name is not None:
        env_value = os.getenv(env_name)
        if env_value is not None:
            return env_value.strip().lower() in {"1", "true", "yes", "on"}
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def _color_components(mask, *, min_pixels: int) -> list[dict[str, Any]]:
    try:
        import cv2  # type: ignore[import-not-found]

        count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype("uint8"), 8)
        components = []
        image_area = max(1, int(mask.size))
        for label in range(1, count):
            x, y, width, height, area = [int(value) for value in stats[label]]
            if area < min_pixels:
                continue
            components.append(
                {
                    "x1": x,
                    "y1": y,
                    "x2": x + width,
                    "y2": y + height,
                    "area": area,
                    "area_ratio": area / image_area,
                }
            )
        components.sort(key=lambda item: item["area"], reverse=True)
        return components
    except Exception:
        return _color_components_python(mask, min_pixels=min_pixels)


def _color_components_python(mask, *, min_pixels: int) -> list[dict[str, Any]]:
    try:
        import numpy as np
    except ImportError:
        return []
    height, width = mask.shape
    visited = np.zeros(mask.shape, dtype=bool)
    components: list[dict[str, Any]] = []
    ys, xs = np.where(mask)
    image_area = max(1, int(mask.size))
    for y0, x0 in zip(ys.tolist(), xs.tolist(), strict=False):
        if visited[y0, x0] or not mask[y0, x0]:
            continue
        stack = [(y0, x0)]
        visited[y0, x0] = True
        area = 0
        x_min = x_max = int(x0)
        y_min = y_max = int(y0)
        while stack:
            y, x = stack.pop()
            area += 1
            x_min = min(x_min, x)
            x_max = max(x_max, x)
            y_min = min(y_min, y)
            y_max = max(y_max, y)
            for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                if ny < 0 or nx < 0 or ny >= height or nx >= width:
                    continue
                if visited[ny, nx] or not mask[ny, nx]:
                    continue
                visited[ny, nx] = True
                stack.append((ny, nx))
        if area < min_pixels:
            continue
        components.append(
            {
                "x1": x_min,
                "y1": y_min,
                "x2": x_max + 1,
                "y2": y_max + 1,
                "area": area,
                "area_ratio": area / image_area,
            }
        )
    components.sort(key=lambda item: item["area"], reverse=True)
    return components


def _object_shape_score(
    bbox: list[int],
    image_width: int,
    image_height: int,
    category: str,
) -> dict[str, Any]:
    x1, y1, x2, y2 = bbox
    width = max(1, x2 - x1)
    height = max(1, y2 - y1)
    aspect = width / height
    width_fraction = width / max(1, image_width)
    height_fraction = height / max(1, image_height)
    area_fraction = (width * height) / max(1, image_width * image_height)
    reasons: list[str] = []

    normalized_category = category.lower()
    if normalized_category in {"backpack", "bag", "knapsack"}:
        if height_fraction > 0.78:
            reasons.append("too_tall_for_backpack")
        if width_fraction > 0.72:
            reasons.append("too_wide_for_backpack")
        if area_fraction > 0.32:
            reasons.append("too_large_for_single_backpack")
        if aspect < 0.22 or aspect > 1.95:
            reasons.append("bad_backpack_aspect_ratio")
        if y1 <= 2 and height_fraction > 0.32:
            reasons.append("touches_top_image_border_like_structure")
    elif normalized_category in {"hard hat", "helmet"}:
        if height_fraction > 0.42:
            reasons.append("too_tall_for_hard_hat")
        if width_fraction > 0.48:
            reasons.append("too_wide_for_hard_hat")
        if area_fraction > 0.20:
            reasons.append("too_large_for_single_hard_hat")
        if aspect < 0.45 or aspect > 4.8:
            reasons.append("bad_hard_hat_aspect_ratio")
        if y1 <= 2 and area_fraction > 0.008:
            reasons.append("touches_top_image_border_like_warehouse_rack")
    elif normalized_category in {"cup", "mug", "coffee cup"}:
        if height_fraction > 0.45:
            reasons.append("too_tall_for_cup")
        if width_fraction > 0.42:
            reasons.append("too_wide_for_cup")
        if area_fraction > 0.18:
            reasons.append("too_large_for_single_cup")
        if aspect < 0.35 or aspect > 3.2:
            reasons.append("bad_cup_aspect_ratio")
        if y1 <= 2 and area_fraction > 0.004:
            reasons.append("touches_top_image_border_like_label_or_rack")
    elif normalized_category in {"potted plant", "plant"}:
        if height_fraction > 0.62:
            reasons.append("too_tall_for_potted_plant")
        if width_fraction > 0.55:
            reasons.append("too_wide_for_potted_plant")
        if area_fraction > 0.28:
            reasons.append("too_large_for_single_potted_plant")
        if aspect < 0.35 or aspect > 2.4:
            reasons.append("bad_potted_plant_aspect_ratio")
    elif normalized_category == "laptop":
        if height_fraction > 0.42:
            reasons.append("too_tall_for_laptop")
        if width_fraction > 0.55:
            reasons.append("too_wide_for_laptop")
        if area_fraction > 0.16:
            reasons.append("too_large_for_single_laptop")
        if aspect < 1.15 or aspect > 5.5:
            reasons.append("bad_laptop_aspect_ratio")
    elif normalized_category == "traffic cone":
        if height_fraction > 0.65:
            reasons.append("too_tall_for_traffic_cone")
        if width_fraction > 0.45:
            reasons.append("too_wide_for_traffic_cone")
        if area_fraction > 0.20:
            reasons.append("too_large_for_single_traffic_cone")
        if aspect < 0.12 or aspect > 1.65:
            reasons.append("bad_traffic_cone_aspect_ratio")
    else:
        if height_fraction > 0.88 or width_fraction > 0.88:
            reasons.append("too_large_for_single_object")
        if area_fraction > 0.55:
            reasons.append("object_proposal_covers_too_much_image")

    if normalized_category in {"hard hat", "helmet"}:
        ideal_aspect = 1.65
        ideal_area = 0.018
        aspect_tolerance = 2.4
        area_tolerance = 0.06
    elif normalized_category in {"cup", "mug", "coffee cup"}:
        ideal_aspect = 1.15
        ideal_area = 0.003
        aspect_tolerance = 1.7
        area_tolerance = 0.018
    elif normalized_category in {"potted plant", "plant"}:
        ideal_aspect = 0.85
        ideal_area = 0.015
        aspect_tolerance = 1.4
        area_tolerance = 0.06
    elif normalized_category == "laptop":
        ideal_aspect = 1.75
        ideal_area = 0.012
        aspect_tolerance = 1.8
        area_tolerance = 0.04
    elif normalized_category == "traffic cone":
        ideal_aspect = 0.45
        ideal_area = 0.01
        aspect_tolerance = 0.8
        area_tolerance = 0.04
    else:
        ideal_aspect = 0.75
        ideal_area = 0.08
        aspect_tolerance = 1.4
        area_tolerance = 0.22
    aspect_score = 1.0 - min(1.0, abs(aspect - ideal_aspect) / aspect_tolerance)
    size_score = 1.0 - min(1.0, abs(area_fraction - ideal_area) / area_tolerance)
    score = max(0.0, min(1.0, aspect_score * 0.65 + size_score * 0.35))
    return {
        "rejected": bool(reasons),
        "reason": ",".join(reasons) if reasons else "accepted",
        "score": score,
        "aspect": aspect,
        "area_fraction": area_fraction,
    }


def _target_color_blob_reject_reason(
    bbox: list[int],
    components: list[dict[str, Any]],
    image_width: int,
    image_height: int,
    *,
    color: str,
    category: str,
    reject_sign_poles: bool,
) -> str | None:
    normalized_category = category.lower()
    if color != "red" or normalized_category not in {"backpack", "bag", "knapsack"}:
        return None
    x1, y1, x2, y2 = bbox
    width = max(1, x2 - x1)
    height = max(1, y2 - y1)
    width_fraction = width / max(1, image_width)
    height_fraction = height / max(1, image_height)
    area_fraction = (width * height) / max(1, image_width * image_height)
    if width <= 10 and height_fraction < 0.12:
        return "red_component_too_narrow_for_backpack"
    if height <= 12 and width_fraction < 0.12:
        return "red_component_too_short_for_backpack"
    if len(components) >= 4 and area_fraction < 0.006:
        return "red_fragment_in_multi_component_sign_cluster"
    if len(components) >= 4 and width_fraction < 0.05 and height_fraction > 0.12:
        return "red_skinny_fragment_in_sign_cluster"
    if y1 <= 2 and width_fraction >= 0.04 and height_fraction >= 0.04:
        return "red_component_cut_off_top_like_wall_sign"
    if area_fraction >= 0.009 and (x1 <= 2 or x2 >= image_width - 2):
        return "red_component_cut_off_side_like_wall_sign"
    if _has_stacked_sign_panel_component(bbox, components):
        return "stacked_red_sign_panel_component"
    if reject_sign_poles and _has_nearby_sign_pole_component(bbox, components):
        return "near_red_sign_pole_component"
    return None


def _category_color_component_reject_reason(
    bbox: list[int],
    image_width: int,
    image_height: int,
    *,
    category: str,
    color: str,
    area_ratio: float,
) -> str | None:
    normalized_category = category.lower()
    x1, y1, x2, y2 = bbox
    width = max(1, x2 - x1)
    height = max(1, y2 - y1)
    width_fraction = width / max(1, image_width)
    height_fraction = height / max(1, image_height)
    if normalized_category in {"suitcase", "luggage"}:
        if width < 18 or height < 32:
            return "color_component_too_small_for_suitcase"
        if area_ratio < 0.0012:
            return "color_component_area_too_small_for_suitcase"
        if width_fraction < 0.028 and height_fraction < 0.075:
            return "color_component_too_distant_for_suitcase"
    if normalized_category in {"hard hat", "helmet"} and color == "yellow":
        aspect = width / max(1, height)
        if width < 9 or height < 6:
            return "yellow_component_too_small_for_hard_hat"
        if area_ratio < 0.00018:
            return "yellow_component_area_too_small_for_hard_hat"
        if width_fraction > 0.34 or height_fraction > 0.38:
            return "yellow_component_too_large_for_single_hard_hat"
        if y1 <= 2 or x1 <= 2 or x2 >= image_width - 2:
            return "yellow_component_cut_off_like_warehouse_rack"
        if y1 < image_height * 0.08 and area_ratio > 0.001:
            return "yellow_component_near_top_like_overhead_rack"
        if aspect < 0.45 or aspect > 4.8:
            return "yellow_component_bad_hard_hat_aspect"
    if normalized_category in {"cup", "mug", "coffee cup"} and color == "white":
        aspect = width / max(1, height)
        if width < 14 or height < 10:
            return "white_component_too_small_for_cup"
        if area_ratio < 0.00008:
            return "white_component_area_too_small_for_cup"
        if width_fraction > 0.36 or height_fraction > 0.36:
            return "white_component_too_large_for_single_cup"
        if y1 > image_height * 0.62 and height_fraction < 0.12:
            return "white_component_floor_texture_not_cup"
        if y1 <= 2:
            return "white_component_cut_off_like_rack_or_label"
        if aspect < 0.35 or aspect > 3.5:
            return "white_component_bad_cup_aspect"
    if normalized_category in {"potted plant", "plant"} and color == "green":
        aspect = width / max(1, height)
        if width < 18 or height < 16:
            return "green_component_too_small_for_potted_plant"
        if area_ratio < 0.00018:
            return "green_component_area_too_small_for_potted_plant"
        if width_fraction > 0.42 or height_fraction > 0.44:
            return "green_component_too_large_for_single_potted_plant"
        if y1 <= 2 or x1 <= 2 or x2 >= image_width - 2:
            return "green_component_cut_off_like_background"
        if aspect < 0.35 or aspect > 2.8:
            return "green_component_bad_potted_plant_aspect"
    if normalized_category == "laptop" and color in {"black", "blue"}:
        aspect = width / max(1, height)
        if width < 20 or height < 10:
            return "black_component_too_small_for_laptop"
        if area_ratio < 0.0001:
            return "black_component_area_too_small_for_laptop"
        if width_fraction > 0.50 or height_fraction > 0.42:
            return "black_component_too_large_for_single_laptop"
        if y1 <= 2:
            return "black_component_cut_off_like_rack_or_border"
        if color == "black" and (x1 <= 2 or x2 >= image_width - 2):
            return "black_component_cut_off_like_rack_or_border"
        if y1 > image_height * 0.76:
            return "black_component_floor_texture_not_laptop_screen"
        if color == "blue" and y1 > image_height * 0.68:
            return "blue_component_too_low_for_laptop_screen"
        if aspect < 1.05 or aspect > 4.2:
            return "black_component_bad_laptop_aspect"
    if normalized_category == "traffic cone" and color == "orange":
        aspect = width / max(1, height)
        if width < 6 or height < 12:
            return "orange_component_too_small_for_traffic_cone"
        if area_ratio < 0.00004:
            return "orange_component_area_too_small_for_traffic_cone"
        if width_fraction > 0.45 or height_fraction > 0.65:
            return "orange_component_too_large_for_single_traffic_cone"
        if y1 <= 2:
            return "orange_component_cut_off_like_overhead_beam"
        if y2 < image_height * 0.58:
            return "orange_component_not_on_floor_for_traffic_cone"
        if aspect < 0.12 or aspect > 1.65:
            return "orange_component_bad_traffic_cone_aspect"
    return None


def _has_stacked_sign_panel_component(
    bbox: list[int],
    components: list[dict[str, Any]],
) -> bool:
    x1, y1, x2, y2 = bbox
    width = max(1, x2 - x1)
    height = max(1, y2 - y1)
    for component in components:
        other = [
            int(component["x1"]),
            int(component["y1"]),
            int(component["x2"]),
            int(component["y2"]),
        ]
        if other == bbox:
            continue
        ox1, oy1, ox2, oy2 = other
        other_width = max(1, ox2 - ox1)
        other_height = max(1, oy2 - oy1)
        horizontal_overlap = max(0, min(x2, ox2) - max(x1, ox1))
        overlap_ratio = horizontal_overlap / max(1, min(width, other_width))
        vertical_gap = max(0, max(y1 - oy2, oy1 - y2))
        similar_width = 0.45 <= (other_width / max(1, width)) <= 2.2
        substantial = other_width >= 14 and other_height >= 18
        if (
            substantial
            and similar_width
            and overlap_ratio >= 0.55
            and vertical_gap <= max(140.0, height * 1.4)
        ):
            return True
    return False


def _has_nearby_sign_pole_component(
    bbox: list[int],
    components: list[dict[str, Any]],
) -> bool:
    x1, y1, x2, y2 = bbox
    width = max(1, x2 - x1)
    height = max(1, y2 - y1)
    center_x = (x1 + x2) / 2.0
    center_y = (y1 + y2) / 2.0
    for component in components:
        other = [
            int(component["x1"]),
            int(component["y1"]),
            int(component["x2"]),
            int(component["y2"]),
        ]
        if other == bbox:
            continue
        ox1, oy1, ox2, oy2 = other
        other_width = max(1, ox2 - ox1)
        other_height = max(1, oy2 - oy1)
        other_center_x = (ox1 + ox2) / 2.0
        other_center_y = (oy1 + oy2) / 2.0
        horizontal_gap = max(0.0, max(x1 - ox2, ox1 - x2))
        vertical_gap = max(0.0, max(y1 - oy2, oy1 - y2))
        vertical_overlap = max(0, min(y2, oy2) - max(y1, oy1))
        horizontally_near = horizontal_gap <= max(14.0, width * 0.9)
        vertically_related = (
            vertical_overlap >= max(4.0, height * 0.2)
            or vertical_gap <= max(12.0, height * 0.65)
            or abs(other_center_y - center_y) <= max(36.0, height * 1.5)
        )
        skinny_tall = other_width <= max(16.0, width * 0.7) and other_height >= max(
            36.0, height * 1.8
        )
        aligned_pole = (
            abs(other_center_x - center_x) <= max(24.0, width * 1.2)
            and other_height >= max(30.0, height * 1.2)
            and other_width <= max(16.0, width * 0.75)
        )
        if horizontally_near and vertically_related and (skinny_tall or aligned_pole):
            return True
    return False


def _color_blob_hard_reject_reason(
    bbox: list[int],
    image_width: int,
    image_height: int,
    *,
    min_width_px: int,
    min_height_px: int,
    reject_edge_strips: bool,
    category: str | None = None,
    color: str | None = None,
) -> str | None:
    x1, y1, x2, y2 = bbox
    width = max(1, x2 - x1)
    height = max(1, y2 - y1)
    if color == "yellow" and str(category or "").lower() in {"hard hat", "helmet"}:
        min_width_px = min(min_width_px, 9)
        min_height_px = min(min_height_px, 6)
    if color == "orange" and str(category or "").lower() == "traffic cone":
        min_width_px = min(min_width_px, 4)
        min_height_px = min(min_height_px, 8)
    if width < max(1, min_width_px):
        return "component_too_narrow"
    if height < max(1, min_height_px):
        return "component_too_short"
    if not reject_edge_strips:
        return None
    touches_horizontal_edge = y1 <= 1 or y2 >= image_height - 1
    touches_vertical_edge = x1 <= 1 or x2 >= image_width - 1
    if touches_horizontal_edge and width <= max(min_width_px * 2, 12):
        return "thin_color_strip_on_image_edge"
    if touches_vertical_edge and height <= max(min_height_px * 2, 16):
        return "short_color_strip_on_image_edge"
    return None


def _expand_bbox(
    bbox: list[int],
    image_width: int,
    image_height: int,
    *,
    padding_ratio: float,
    min_padding_px: int,
) -> list[int]:
    x1, y1, x2, y2 = bbox
    width = max(1, x2 - x1)
    height = max(1, y2 - y1)
    pad_x = max(min_padding_px, int(width * padding_ratio))
    pad_y = max(min_padding_px, int(height * padding_ratio))
    return [
        max(0, x1 - pad_x),
        max(0, y1 - pad_y),
        min(image_width, x2 + pad_x),
        min(image_height, y2 + pad_y),
    ]


COLORS = {
    "black",
    "blue",
    "brown",
    "gray",
    "green",
    "grey",
    "orange",
    "pink",
    "purple",
    "red",
    "white",
    "yellow",
}


def _query_color(query: str) -> str | None:
    words = set(query.lower().replace("-", " ").split())
    for color in COLORS:
        if color in words:
            return color
    return None


def _proposal_color(query: str) -> str | None:
    explicit = _query_color(query)
    if explicit is not None:
        return explicit
    category = _infer_category(query).lower()
    if category in {"potted plant", "plant"}:
        return "green"
    if category == "laptop":
        return "blue"
    return None


def _color_ratio_in_image(image_ref: str | Path, color: str) -> float | None:
    try:
        import numpy as np
        from PIL import Image

        image = Image.open(image_ref).convert("RGB")
        array = np.asarray(image).astype("int16")
        mask = _color_mask(array, color)
        if mask.size == 0:
            return 0.0
        return float(mask.sum()) / float(mask.size)
    except Exception:
        return None


def _color_mask(array, color: str):
    r = array[:, :, 0]
    g = array[:, :, 1]
    b = array[:, :, 2]
    if color == "red":
        return (r > 90) & (r > g * 2.2) & (r > b * 1.8)
    if color == "blue":
        return (b > 100) & (b > r * 1.25) & (b > g * 1.15)
    if color == "green":
        return (g > 100) & (g > r * 1.2) & (g > b * 1.2)
    if color == "yellow":
        return (r > 150) & (g > 115) & (b < 95) & (r > g * 1.04)
    if color == "orange":
        return (r > 170) & (g > 55) & (g < 170) & (b < 85) & ((r - g) > 32) & ((g - b) > 45)
    if color == "white":
        # Gazebo lighting makes white mugs look light gray in the robot camera,
        # while shelf labels are still filtered later by cup-shape and VLM checks.
        return (
            (r > 140)
            & (g > 140)
            & (b > 135)
            & (abs(r - g) < 60)
            & (abs(r - b) < 75)
            & (abs(g - b) < 75)
        )
    if color == "black":
        return (r < 55) & (g < 55) & (b < 55)
    return (r > 110) & (r > g * 1.35) & (r > b * 1.35)
