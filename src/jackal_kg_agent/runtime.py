from __future__ import annotations

import json
import os
import threading
from pathlib import Path

import yaml

from jackal_kg_agent.audio import ParakeetASRService, PiperTTSService
from jackal_kg_agent.command_parser import CommandParser
from jackal_kg_agent.events import EventBus
from jackal_kg_agent.gazebo import GazeboSimInspector
from jackal_kg_agent.kg_memory import InMemoryKnowledgeGraph, MirroredKnowledgeGraph
from jackal_kg_agent.mission_manager import MissionManager, MissionRuntime
from jackal_kg_agent.perception import LocalHybridPerceptionEngine, SimulatedHybridPerceptionEngine
from jackal_kg_agent.planner import ExplorationWeights, FrontierPlanner, load_object_priors
from jackal_kg_agent.robot import Ros2GazeboRobotAdapter, SimulatedRobotAdapter
from jackal_kg_agent.semantic_map import SemanticMapService
from jackal_kg_agent.simulation import SimulatedWorld
from jackal_kg_agent.vlm_service import PersistentVLMService

_PROCESS_VLM_LOCK = threading.Lock()
_PROCESS_VLM_SERVICES: dict[str, PersistentVLMService] = {}


class AppRuntime:
    def __init__(self, data_dir: Path | None = None) -> None:
        self.data_dir = data_dir or Path.cwd() / ".jackal_kg_agent"
        self.repo_root = Path(__file__).resolve().parents[2]
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.event_bus = EventBus()
        self.world = SimulatedWorld.default()
        self.kg = self._build_kg()
        self.profile = os.getenv("JACKAL_AGENT_PROFILE", "simulation")
        self._vlm_process_scoped = False
        if self.profile == "gazebo":
            self.robot = Ros2GazeboRobotAdapter(
                robot_id=os.getenv("JACKAL_ROBOT_ID", "j100_kg"),
                cmd_vel_topic=os.getenv(
                    "JACKAL_CMD_VEL_TOPIC",
                    "/j100_kg/platform/cmd_vel_unstamped",
                ),
                odom_topics=[
                    topic.strip()
                    for topic in os.getenv(
                        "JACKAL_ODOM_TOPICS",
                        "/j100_kg/platform/odom/filtered,/j100_kg/platform/odom",
                    ).split(",")
                    if topic.strip()
                ],
                camera_compressed_topic=os.getenv(
                    "JACKAL_CAMERA_COMPRESSED_TOPIC",
                    "/j100_kg/sensors/camera_0/color/compressed",
                ),
                scan_topic=os.getenv(
                    "JACKAL_SCAN_TOPIC",
                    "/j100_kg/sensors/lidar2d_0/scan",
                ),
                point_cloud_topic=os.getenv(
                    "JACKAL_POINT_CLOUD_TOPIC",
                    "/j100_kg/sensors/camera_0/points,/j100_kg/rtabmap/cloud_map,/j100_kg/rtabmap/live_cloud",
                ),
                event_bus=self.event_bus,
            )
        else:
            self.robot = SimulatedRobotAdapter(self.world, event_bus=self.event_bus)
        self.planner = FrontierPlanner(
            self.kg,
            weights=ExplorationWeights(
                information_gain_weight=_env_float("JACKAL_INFO_GAIN_WEIGHT", 1.4),
                target_prior_weight=_env_float("JACKAL_TARGET_PRIOR_WEIGHT", 1.0),
                kg_relevance_weight=_env_float("JACKAL_KG_RELEVANCE_WEIGHT", 1.0),
                topology_novelty_weight=_env_float("JACKAL_TOPOLOGY_NOVELTY_WEIGHT", 0.0),
                coverage_sweep_weight=_env_float("JACKAL_COVERAGE_SWEEP_WEIGHT", 0.0),
                viewpoint_quality_weight=_env_float("JACKAL_VIEWPOINT_QUALITY_WEIGHT", 0.35),
                travel_cost_weight=_env_float("JACKAL_TRAVEL_COST_WEIGHT", 0.25),
                revisit_penalty_weight=_env_float("JACKAL_REVISIT_PENALTY_WEIGHT", 2.0),
                risk_weight=_env_float("JACKAL_RISK_WEIGHT", 2.0),
                semantic_novelty_weight=_env_float("JACKAL_SEMANTIC_NOVELTY_WEIGHT", 0.6),
            ),
            object_priors=load_object_priors(self.repo_root / "configs" / "object_priors.yaml"),
            kg_aware=_env_flag("JACKAL_KG_AWARE_PLANNING", default=True),
        )
        self.vlm = None
        self.perception = self._build_perception_engine()
        self.asr = ParakeetASRService()
        self.tts = PiperTTSService(self.data_dir / "tts_audio")
        self.command_parser = CommandParser()
        self.gazebo = GazeboSimInspector(self.repo_root)
        self.semantic_map = SemanticMapService(
            kg=self.kg,
            robot=self.robot,
            perception=self.perception,
            event_bus=self.event_bus,
            enabled=_env_flag("JACKAL_SEMANTIC_MAP_ENABLED", default=self.profile == "gazebo"),
            interval_s=_env_float("JACKAL_SEMANTIC_MAP_INTERVAL_S", 18.0),
            min_distance_m=_env_float("JACKAL_SEMANTIC_MAP_MIN_DISTANCE_M", 0.8),
            min_yaw_delta_rad=_env_float("JACKAL_SEMANTIC_MAP_MIN_YAW_DELTA_RAD", 0.8),
        )
        self.missions = MissionManager(
            MissionRuntime(
                kg=self.kg,
                robot=self.robot,
                planner=self.planner,
                perception=self.perception,
                tts=self.tts,
                event_bus=self.event_bus,
                semantic_map=self.semantic_map,
            )
        )

    async def run_demo(self, target_text: str = "red backpack"):
        intent = self.command_parser.parse(f"find my {target_text}").intent
        if intent is None:
            raise ValueError(f"Unsupported target: {target_text}")
        return await self.missions.start_find_object(
            intent,
            source="demo",
            transcript=f"find my {target_text}",
            run_background=False,
        )

    def close(self) -> None:
        close_robot = getattr(self.robot, "close", None)
        if close_robot:
            close_robot()
        close_kg = getattr(self.kg, "close", None)
        if close_kg:
            close_kg()
        close_vlm = getattr(self.vlm, "close", None)
        if close_vlm and not self._vlm_process_scoped:
            close_vlm()

    def _build_perception_engine(self):
        perception_mode = os.getenv(
            "JACKAL_PERCEPTION_MODE",
            "local" if self.profile == "gazebo" else "simulation",
        )
        if perception_mode == "simulation":
            return SimulatedHybridPerceptionEngine(self.world)
        config = _load_perception_config(self.repo_root)
        self.vlm = self._build_vlm_service(config)
        engine = LocalHybridPerceptionEngine(
            data_dir=self.data_dir,
            config=config,
            frame_provider=self.robot.latest_camera_jpeg,
            verifier=self.vlm,
        )
        if _env_flag("JACKAL_PERCEPTION_PRELOAD", default=False):
            status = engine.warmup()
            self.event_bus.publish_from_thread(
                {
                    "type": "perception_warmup",
                    "status": status,
                }
            )
            if status.get("status") != "ok" and _env_flag(
                "JACKAL_PERCEPTION_PRELOAD_STRICT",
                default=False,
            ):
                raise RuntimeError(f"Perception preload failed: {status}")
        return engine

    def _build_vlm_service(self, perception_config: dict):
        engines = perception_config.get("engines", {})
        gemma_cfg = engines.get("gemma4", {})
        if not gemma_cfg.get("enabled", True):
            return None
        if not _env_flag("JACKAL_VLM_PERSISTENT", default=self.profile == "gazebo"):
            return None
        default_model = str(gemma_cfg.get("model", "gemma-4-E2B"))
        keep_warm = [
            item.strip()
            for item in os.getenv("JACKAL_VLM_KEEP_WARM_MODELS", default_model).split(",")
            if item.strip()
        ]
        planner_model = os.getenv("JACKAL_VLM_PLANNER_MODEL", default_model)
        preload = _env_flag("JACKAL_VLM_PRELOAD", default=True)
        preload_block = _env_flag("JACKAL_VLM_PRELOAD_BLOCK", default=False)
        process_scope = _env_flag("JACKAL_VLM_PROCESS_SCOPE", default=False)
        service_key = _vlm_service_key(
            gemma_cfg=gemma_cfg,
            keep_warm=keep_warm,
            default_model=default_model,
            planner_model=planner_model,
        )
        if process_scope:
            with _PROCESS_VLM_LOCK:
                service = _PROCESS_VLM_SERVICES.get(service_key)
                if service is None:
                    service = PersistentVLMService(
                        data_dir=self.data_dir / "vlm",
                        gemma_config=gemma_cfg,
                        keep_warm_models=keep_warm,
                        default_model=default_model,
                        planner_model=planner_model,
                        preload=preload and not preload_block,
                    )
                    _PROCESS_VLM_SERVICES[service_key] = service
                else:
                    service.set_data_dir(self.data_dir / "vlm")
            self._vlm_process_scoped = True
            self.event_bus.publish_from_thread(
                {
                    "type": "vlm_service",
                    "status": "process_scoped",
                    "persistent": True,
                    "default_model": default_model,
                    "planner_model": planner_model,
                    "keep_warm_models": keep_warm,
                    "preload_block": preload_block,
                    "service_key": service_key,
                }
            )
            if preload and preload_block:
                self._block_until_vlm_warm(service)
            return service
        service = PersistentVLMService(
            data_dir=self.data_dir / "vlm",
            gemma_config=gemma_cfg,
            keep_warm_models=keep_warm,
            default_model=default_model,
            planner_model=planner_model,
            preload=preload and not preload_block,
        )
        self.event_bus.publish_from_thread(
            {
                "type": "vlm_service",
                "status": "starting",
                "persistent": True,
                "default_model": default_model,
                "planner_model": planner_model,
                "keep_warm_models": keep_warm,
                "preload_block": preload_block,
            }
        )
        if preload and preload_block:
            self.event_bus.publish_from_thread(
                {
                    "type": "vlm_service",
                    "status": "blocking_warmup",
                    "keep_warm_models": keep_warm,
                }
            )
            self._block_until_vlm_warm(service)
        return service

    def _block_until_vlm_warm(self, service: PersistentVLMService) -> None:
        status = service.start_warmup(block=True)
        strict = _env_flag("JACKAL_VLM_PRELOAD_STRICT", default=True)
        if not strict:
            return
        model_states = status.get("models", {}) if isinstance(status, dict) else {}
        cold_models = [
            model
            for model in getattr(service, "keep_warm_models", [])
            if not bool(model_states.get(model, {}).get("loaded"))
        ]
        if not cold_models:
            return
        details = {
            model: model_states.get(model, {}).get("last_error", "not loaded")
            for model in cold_models
        }
        raise RuntimeError(f"Blocking VLM preload failed for {details}")

    def _build_kg(self):
        if os.getenv("JACKAL_KG_PROVIDER", "memory") != "neo4j":
            return InMemoryKnowledgeGraph()
        try:
            return MirroredKnowledgeGraph(_build_neo4j_backend())
        except Exception:
            if _env_flag("JACKAL_KG_STRICT", default=False):
                raise
            return InMemoryKnowledgeGraph()


def _load_perception_config(repo_root: Path) -> dict:
    config_path = Path(
        os.getenv("JACKAL_PERCEPTION_CONFIG", repo_root / "configs" / "perception.default.yaml")
    )
    with config_path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}
    profile_name = os.getenv("JACKAL_MODEL_PROFILE")
    if profile_name:
        profile_path = repo_root / "configs" / "model_profiles" / f"{profile_name}.yaml"
        if profile_path.exists():
            with profile_path.open("r", encoding="utf-8") as handle:
                profile = yaml.safe_load(handle) or {}
            _deep_update(config, profile)
    return config


def _build_neo4j_backend():
    from jackal_kg_agent.neo4j_memory import Neo4jKnowledgeGraph

    return Neo4jKnowledgeGraph(
        uri=os.getenv("NEO4J_URI", "bolt://localhost:7687"),
        user=os.getenv("NEO4J_USER", "neo4j"),
        password=os.environ["NEO4J_PASSWORD"],
        database=os.getenv("NEO4J_DATABASE", "neo4j"),
    )


def _deep_update(base: dict, override: dict) -> dict:
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _deep_update(base[key], value)
        else:
            base[key] = value
    return base


def _env_flag(name: str, *, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _env_float(name: str, default: float) -> float:
    value = os.getenv(name)
    if value is None:
        return default
    try:
        return float(value)
    except ValueError:
        return default


def _vlm_service_key(
    *,
    gemma_cfg: dict,
    keep_warm: list[str],
    default_model: str,
    planner_model: str,
) -> str:
    key = {
        "default_model": default_model,
        "planner_model": planner_model,
        "keep_warm": keep_warm,
        "hf_model_id": gemma_cfg.get("hf_model_id"),
        "device": gemma_cfg.get("device"),
        "torch_dtype": gemma_cfg.get("torch_dtype"),
        "quantization": gemma_cfg.get("quantization"),
        "max_new_tokens": gemma_cfg.get("max_new_tokens"),
        "hf_home": os.getenv("HF_HOME"),
        "transformers_cache": os.getenv("TRANSFORMERS_CACHE"),
    }
    return json.dumps(key, sort_keys=True)
