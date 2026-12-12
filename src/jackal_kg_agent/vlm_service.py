from __future__ import annotations

import os
import threading
import time
from pathlib import Path
from typing import Any

from jackal_kg_agent.external_models import Gemma4Verifier
from jackal_kg_agent.models import ObjectCandidate, Pose


class PersistentVLMService:
    """Keeps local Gemma models resident and serializes VLM requests.

    The service exposes the same `verify` and `plan_frontier` methods as
    `Gemma4Verifier`, so the perception engine can use it as a drop-in verifier.
    """

    def __init__(
        self,
        *,
        data_dir: Path,
        gemma_config: dict[str, Any],
        keep_warm_models: list[str],
        default_model: str,
        planner_model: str | None = None,
        verifier_factory: type[Gemma4Verifier] = Gemma4Verifier,
        preload: bool = True,
    ) -> None:
        _ensure_project_hf_cache(data_dir)
        self.data_dir = data_dir
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.gemma_config = dict(gemma_config)
        self.keep_warm_models = _unique_models(keep_warm_models or [default_model])
        self.default_model = default_model
        self.planner_model = planner_model or default_model
        self._verifier_factory = verifier_factory
        self._models: dict[str, Any] = {}
        self._locks: dict[str, threading.Lock] = {}
        self._states: dict[str, dict[str, Any]] = {}
        self._warmup_thread: threading.Thread | None = None
        self._warmup_requested = threading.Event()
        self._closed = False
        self._last_scene_ok_s = 0.0
        self._last_scene_request_s = 0.0
        self._last_planner_start_s = 0.0
        self._last_planner_finish_s = 0.0
        self._scene_in_progress = False
        self._verify_pending = 0
        self._verify_pending_lock = threading.Lock()
        for model in _unique_models(
            [self.default_model, self.planner_model, *self.keep_warm_models]
        ):
            self._register_model(model)
        if preload:
            self.start_warmup(block=False)

    @property
    def available(self) -> bool:
        return bool(self._model(self.default_model).available)

    @property
    def loaded(self) -> bool:
        return bool(getattr(self._model(self.default_model), "loaded", False))

    @property
    def model_id(self) -> str:
        return str(getattr(self._model(self.default_model), "model_id", self.default_model))

    @property
    def quantization(self) -> str | None:
        return getattr(self._model(self.default_model), "quantization", None)

    def start_warmup(self, *, block: bool = False) -> dict[str, Any]:
        self._warmup_requested.set()
        if self._warmup_complete():
            return self.status()
        if block and (self._warmup_thread is None or not self._warmup_thread.is_alive()):
            self._warmup_loop()
            return self.status()
        if self._warmup_thread is None or not self._warmup_thread.is_alive():
            self._warmup_thread = threading.Thread(
                target=self._warmup_loop,
                name="jackal-persistent-vlm-warmup",
                daemon=True,
            )
            self._warmup_thread.start()
        if block:
            self._warmup_thread.join()
        return self.status()

    def set_data_dir(self, data_dir: Path) -> None:
        """Move lightweight VLM artifacts to the current benchmark run directory.

        The loaded model objects stay resident; only per-run files such as the
        warmup image move. This lets benchmarks reuse a process-wide VLM while
        still keeping artifacts under the active run directory.
        """

        self.data_dir = data_dir
        self.data_dir.mkdir(parents=True, exist_ok=True)

    def status(self) -> dict[str, Any]:
        return {
            "mode": "persistent_gemma",
            "default_model": self.default_model,
            "planner_model": self.planner_model,
            "keep_warm_models": self.keep_warm_models,
            "hf_home": os.getenv("HF_HOME"),
            "warmup_thread_alive": bool(self._warmup_thread and self._warmup_thread.is_alive()),
            "scene_priority": {
                "enabled": _env_bool("JACKAL_VLM_SCENE_PRIORITY", default=False),
                "scene_in_progress": self._scene_in_progress,
                "verification_pending": self._verification_pending(),
                "last_scene_ok_age_s": (
                    round(time.monotonic() - self._last_scene_ok_s, 3)
                    if self._last_scene_ok_s
                    else None
                ),
                "last_scene_request_age_s": (
                    round(time.monotonic() - self._last_scene_request_s, 3)
                    if self._last_scene_request_s
                    else None
                ),
                "last_planner_finish_age_s": (
                    round(time.monotonic() - self._last_planner_finish_s, 3)
                    if self._last_planner_finish_s
                    else None
                ),
            },
            "models": {
                key: {
                    **self._states.get(key, {}),
                    "model_id": str(getattr(model, "model_id", key)),
                    "loaded": bool(getattr(model, "loaded", False)),
                    "available": bool(getattr(model, "available", False)),
                    "quantization": getattr(model, "quantization", None),
                }
                for key, model in self._models.items()
            },
        }

    def verify(
        self,
        query: str,
        candidate: ObjectCandidate,
        image_crop_ref: str | None = None,
    ) -> ObjectCandidate:
        model_key = os.getenv("JACKAL_VLM_VERIFY_MODEL", self.default_model)
        verifier = self._model(model_key)
        start = time.perf_counter()
        lock = self._lock(model_key)
        wait_s = float(os.getenv("JACKAL_VLM_VERIFY_LOCK_WAIT_S", "0.2"))
        self._set_verification_pending(1)
        try:
            if not lock.acquire(timeout=max(0.0, wait_s)):
                self._mark_call(model_key, "verify_busy", start)
                candidate.verification = {
                    "status": "busy",
                    "vlm_answer": {
                        "is_target": False,
                        "confidence": 0.0,
                        "object_label": candidate.label,
                        "attributes": candidate.attributes,
                        "reason": (
                            "Gemma verifier is already processing another request; "
                            "this candidate was left unconfirmed for this cycle."
                        ),
                        "model": getattr(verifier, "model_id", model_key),
                    },
                }
                return candidate
            try:
                result = verifier.verify(query, candidate, image_crop_ref)
            finally:
                lock.release()
        finally:
            self._set_verification_pending(-1)
        self._mark_call(model_key, "verify", start)
        return result

    def plan_frontier(
        self,
        *,
        query: str,
        robot_pose: Pose,
        frontiers: list[dict[str, Any]],
        image_ref: str | Path,
    ) -> dict[str, Any]:
        model_key = os.getenv("JACKAL_VLM_PLANNER_MODEL", self.planner_model)
        verifier = self._model(model_key)
        start = time.perf_counter()
        if self._verification_pending():
            self._mark_call(model_key, "plan_frontier_deferred_for_verify", start)
            return {
                "status": "deferred",
                "frontier_id": None,
                "confidence": 0.0,
                "semantic_novelty": 0.0,
                "kg_relevance": 0.0,
                "semantic_labels": {
                    "places": [],
                    "objects": [],
                    "landmarks": [],
                    "hazards": [],
                    "spatial_relations": [],
                },
                "reason": "Target candidate verification is pending; planner defers to keep FOUND decisions visual.",
                "model": getattr(verifier, "model_id", model_key),
                "raw_response": "",
            }
        deferred = self._planner_defer_reason()
        if deferred is not None:
            self._mark_call(model_key, "plan_frontier_deferred", start)
            return {
                "status": "deferred",
                "frontier_id": None,
                "confidence": 0.0,
                "semantic_novelty": 0.0,
                "kg_relevance": 0.0,
                "semantic_labels": {
                    "places": [],
                    "objects": [],
                    "landmarks": [],
                    "hazards": [],
                    "spatial_relations": [],
                },
                "reason": deferred,
                "model": getattr(verifier, "model_id", model_key),
                "raw_response": "",
            }
        lock = self._lock(model_key)
        if not lock.acquire(blocking=False):
            self._mark_call(model_key, "plan_frontier_busy", start)
            return {
                "status": "busy",
                "frontier_id": None,
                "confidence": 0.0,
                "semantic_novelty": 0.0,
                "kg_relevance": 0.0,
                "semantic_labels": {
                    "places": [],
                    "objects": [],
                    "landmarks": [],
                    "hazards": [],
                    "spatial_relations": [],
                },
                "reason": "Gemma is busy with a higher-priority VLM call; using geometric/KG planner this cycle.",
                "model": getattr(verifier, "model_id", model_key),
                "raw_response": "",
            }
        try:
            self._last_planner_start_s = time.monotonic()
            result = verifier.plan_frontier(
                query=query,
                robot_pose=robot_pose,
                frontiers=frontiers,
                image_ref=image_ref,
            )
        finally:
            self._last_planner_finish_s = time.monotonic()
            lock.release()
        self._mark_call(model_key, "plan_frontier", start)
        return result

    def describe_scene(
        self,
        *,
        query: str,
        robot_pose: Pose,
        frontiers: list[dict[str, Any]],
        image_ref: str | Path,
        map_summary: dict[str, Any] | None = None,
        point_cloud_summary: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        model_key = os.getenv("JACKAL_VLM_SCENE_MODEL", self.default_model)
        verifier = self._model(model_key)
        start = time.perf_counter()
        if self._verification_pending():
            self._mark_call(model_key, "describe_scene_deferred_for_verify", start)
            return {
                "status": "deferred",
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
                    "summary": "Target candidate verification is pending; scene IR deferred.",
                },
                "confidence": 0.0,
                "model": getattr(verifier, "model_id", model_key),
                "raw_response": "",
            }
        self._last_scene_request_s = time.monotonic()
        self._scene_in_progress = True
        lock = self._lock(model_key)
        wait_s = float(os.getenv("JACKAL_VLM_SCENE_LOCK_WAIT_S", "0.1"))
        acquired = lock.acquire(timeout=max(0.0, wait_s))
        if not acquired:
            self._scene_in_progress = False
            self._mark_call(model_key, "describe_scene_busy", start)
            return {
                "status": "busy",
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
                    "summary": "Gemma is busy; semantic map update skipped.",
                },
                "confidence": 0.0,
                "model": getattr(verifier, "model_id", model_key),
                "raw_response": "",
            }
        try:
            result = verifier.describe_scene(
                query=query,
                robot_pose=robot_pose,
                frontiers=frontiers,
                image_ref=image_ref,
                map_summary=map_summary,
                point_cloud_summary=point_cloud_summary,
            )
            if result.get("status") == "ok":
                self._last_scene_ok_s = time.monotonic()
        finally:
            self._scene_in_progress = False
            lock.release()
        self._mark_call(model_key, "describe_scene", start)
        return result

    def close(self) -> None:
        self._closed = True

    def _register_model(self, model: str) -> None:
        if model in self._models:
            return
        cfg = dict(self.gemma_config)
        cfg["model"] = model
        if model != self.default_model:
            cfg.pop("hf_model_id", None)
        verifier = self._verifier_factory(
            model=str(cfg.get("model", model)),
            hf_model_id=cfg.get("hf_model_id"),
            device=cfg.get("device"),
            max_new_tokens=int(cfg.get("max_new_tokens", 192)),
            torch_dtype=str(cfg.get("torch_dtype", "auto")),
            quantization=cfg.get("quantization"),
        )
        self._models[model] = verifier
        self._locks[model] = threading.Lock()
        self._states[model] = {
            "state": "registered",
            "warmup_started_at": None,
            "warmup_finished_at": None,
            "warmup_latency_ms": None,
            "last_error": None,
            "last_call": None,
            "last_call_latency_ms": None,
        }

    def _model(self, model: str) -> Any:
        if model not in self._models:
            self._register_model(model)
        return self._models[model]

    def _lock(self, model: str) -> threading.Lock:
        if model not in self._locks:
            self._register_model(model)
        return self._locks[model]

    def _warmup_loop(self) -> None:
        self._warmup_requested.clear()
        warmup_image = self._warmup_image()
        retry_errors = _env_bool("JACKAL_VLM_RETRY_ERROR_MODELS", default=False)
        for model_key in self.keep_warm_models:
            if self._closed:
                return
            state = self._states[model_key]
            if bool(getattr(self._model(model_key), "loaded", False)):
                state["state"] = "loaded"
                state["last_error"] = None
                continue
            if state.get("state") == "error" and not retry_errors:
                continue
            state["state"] = "warming"
            state["warmup_started_at"] = time.time()
            start = time.perf_counter()
            try:
                with self._lock(model_key):
                    verifier = self._model(model_key)
                    warmup = getattr(verifier, "warmup", None)
                    if (
                        _env_bool("JACKAL_VLM_WARMUP_GENERATE", default=False)
                        and warmup is not None
                    ):
                        warmup(warmup_image)
                    else:
                        verifier.load()
                state["state"] = "loaded"
                state["last_error"] = None
            except Exception as exc:  # pragma: no cover - local model runtime boundary
                state["state"] = "error"
                state["last_error"] = str(exc)
            finally:
                state["warmup_finished_at"] = time.time()
                state["warmup_latency_ms"] = round((time.perf_counter() - start) * 1000, 3)

    def _warmup_complete(self) -> bool:
        for model_key in self.keep_warm_models:
            model = self._model(model_key)
            state = self._states.get(model_key, {})
            if bool(getattr(model, "loaded", False)):
                continue
            if state.get("state") == "error" and not _env_bool(
                "JACKAL_VLM_RETRY_ERROR_MODELS",
                default=False,
            ):
                continue
            return False
        return True

    def _warmup_image(self) -> Path:
        path = self.data_dir / "warmup.jpg"
        if path.exists():
            return path
        try:
            from PIL import Image
        except ImportError as exc:
            raise RuntimeError("Pillow is required to create the VLM warmup image.") from exc
        image = Image.new("RGB", (96, 96), (128, 128, 128))
        image.save(path, format="JPEG", quality=85)
        return path

    def _mark_call(self, model_key: str, call: str, start: float) -> None:
        state = self._states[model_key]
        state["last_call"] = call
        state["last_call_latency_ms"] = round((time.perf_counter() - start) * 1000, 3)
        if bool(getattr(self._model(model_key), "loaded", False)):
            state["state"] = "loaded"

    def _planner_defer_reason(self) -> str | None:
        now_s = time.monotonic()
        min_interval_s = float(os.getenv("JACKAL_VLM_PLANNER_MIN_INTERVAL_S", "30.0"))
        if (
            min_interval_s > 0
            and self._last_planner_finish_s
            and now_s - self._last_planner_finish_s < min_interval_s
        ):
            return "VLM planner cooldown active; using geometric/KG frontier score this cycle."
        if not _env_bool("JACKAL_VLM_SCENE_PRIORITY", default=False):
            return None
        if self._scene_in_progress:
            return "Scene IR is in progress; planner defers so semantic map can update the KG."
        if (
            _env_bool("JACKAL_VLM_REQUIRE_INITIAL_SCENE_IR", default=False)
            and not self._last_scene_ok_s
        ):
            return "Initial scene IR has not completed; planner defers until the semantic map has one KG observation."
        max_scene_age_s = float(os.getenv("JACKAL_VLM_SCENE_MAX_AGE_BEFORE_PLANNING_S", "45.0"))
        if self._last_scene_request_s and not self._last_scene_ok_s:
            return "Scene IR has been requested but not completed; planner defers instead of starving semantic mapping."
        if (
            max_scene_age_s > 0
            and self._last_scene_ok_s
            and now_s - self._last_scene_ok_s >= max_scene_age_s
        ):
            return (
                "Semantic map scene IR is stale; planner defers this cycle to refresh KG semantics."
            )
        return None

    def _set_verification_pending(self, delta: int) -> None:
        with self._verify_pending_lock:
            self._verify_pending = max(0, self._verify_pending + delta)

    def _verification_pending(self) -> bool:
        with self._verify_pending_lock:
            return self._verify_pending > 0


def _ensure_project_hf_cache(data_dir: Path) -> None:
    if os.getenv("HF_HOME"):
        return
    hf_home = data_dir.parent / ".cache" / "huggingface"
    hf_home.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(hf_home)
    os.environ.setdefault("TRANSFORMERS_CACHE", str(hf_home))


def _unique_models(models: list[str]) -> list[str]:
    result: list[str] = []
    for model in models:
        normalized = model.strip()
        if normalized and normalized not in result:
            result.append(normalized)
    return result


def _env_bool(name: str, *, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}
