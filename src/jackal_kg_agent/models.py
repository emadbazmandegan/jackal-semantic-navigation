from __future__ import annotations

from enum import Enum
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, Field


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid4().hex[:12]}"


class Pose(BaseModel):
    x: float
    y: float
    z: float = 0.0
    yaw: float = 0.0

    def distance_xy(self, other: "Pose") -> float:
        return ((self.x - other.x) ** 2 + (self.y - other.y) ** 2) ** 0.5


class MissionState(str, Enum):
    IDLE = "IDLE"
    LISTENING = "LISTENING"
    TRANSCRIBING = "TRANSCRIBING"
    PARSING_COMMAND = "PARSING_COMMAND"
    MISSION_ACCEPTED = "MISSION_ACCEPTED"
    MAPPING_OR_LOCALIZING = "MAPPING_OR_LOCALIZING"
    EXPLORING = "EXPLORING"
    NAVIGATING_TO_FRONTIER = "NAVIGATING_TO_FRONTIER"
    SCANNING = "SCANNING"
    VERIFYING_CANDIDATE = "VERIFYING_CANDIDATE"
    FOUND = "FOUND"
    NOTIFYING_USER = "NOTIFYING_USER"
    PAUSED = "PAUSED"
    FAILED = "FAILED"
    ABORTED = "ABORTED"
    ERROR = "ERROR"


class MissionIntent(BaseModel):
    intent: Literal["find_object"]
    target_text: str
    constraints: dict[str, Any] = Field(default_factory=dict)
    confidence: float = 1.0


class ParsedCommand(BaseModel):
    supported: bool
    transcript: str
    confidence: float
    intent: MissionIntent | None = None
    reason: str | None = None


class Mission(BaseModel):
    id: str = Field(default_factory=lambda: new_id("mission"))
    intent: str
    target_text: str
    state: MissionState = MissionState.MISSION_ACCEPTED
    source: str = "api"
    transcript: str | None = None
    started_at: str
    ended_at: str | None = None
    result: str | None = None
    found_object_id: str | None = None
    notification: str | None = None
    tts_audio_url: str | None = None
    error: str | None = None


class RobotMode(str, Enum):
    MANUAL = "MANUAL"
    AUTONOMOUS = "AUTONOMOUS"
    ESTOP = "ESTOP"


class RobotState(BaseModel):
    robot_id: str
    pose: Pose
    mode: RobotMode = RobotMode.MANUAL
    battery: float | None = None
    active_goal: str | None = None
    estop_active: bool = False


class FrontierStatus(str, Enum):
    OPEN = "open"
    VISITED = "visited"
    UNREACHABLE = "unreachable"
    REJECTED = "rejected"


class Frontier(BaseModel):
    id: str = Field(default_factory=lambda: new_id("frontier"))
    pose_map: Pose
    information_gain: float
    status: FrontierStatus = FrontierStatus.OPEN
    place_id: str | None = None
    frontier_type: str = "frontier"
    cluster_size_cells: int | None = None
    nav2_reachable: bool | None = None
    path_cost: float | None = None
    safety_risk: float = 0.0
    semantic_novelty: float = 0.0
    kg_relevance: float = 0.0
    target_prior: float = 0.0
    viewpoint_quality: float | None = None
    last_score: float | None = None
    score_breakdown: dict[str, float] = Field(default_factory=dict)
    decision_reason: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class WorldObject(BaseModel):
    id: str
    label: str
    category: str
    pose_map: Pose
    attributes: dict[str, Any] = Field(default_factory=dict)
    place_id: str
    visibility_radius_m: float = 2.5


class ObjectCandidate(BaseModel):
    candidate_id: str = Field(default_factory=lambda: new_id("cand"))
    label: str
    category: str
    bbox_xyxy: list[int] = Field(default_factory=lambda: [100, 120, 260, 340])
    confidence: float
    model: str
    image_crop_ref: str | None = None
    map_pose: Pose | None = None
    attributes: dict[str, Any] = Field(default_factory=dict)
    verification: dict[str, Any] = Field(
        default_factory=lambda: {"status": "unverified", "vlm_answer": None}
    )

    @property
    def confirmed(self) -> bool:
        return self.verification.get("status") == "verified"


class ObjectObservationEvent(BaseModel):
    event_type: Literal["object_observed"] = "object_observed"
    event_id: str = Field(default_factory=lambda: new_id("evt"))
    timestamp: str
    mission_id: str
    robot_id: str
    place_id: str
    viewpoint_id: str
    sensor_id: str
    robot_pose_map: Pose
    object: dict[str, Any]
    evidence: dict[str, Any]


class JoystickCommand(BaseModel):
    linear_x: float = 0.0
    angular_z: float = 0.0
    deadman: bool = False


class MissionStartRequest(BaseModel):
    intent: str = "find_object"
    target_text: str
    source: str = "api"
    transcript: str | None = None


class MissionStartResponse(BaseModel):
    mission_id: str
    state: MissionState


class TTSRequest(BaseModel):
    text: str
    voice: str = "en_US"
    format: Literal["wav"] = "wav"


class TTSResponse(BaseModel):
    audio_url: str


class ASRResponse(BaseModel):
    text: str
    confidence: float
    language: str = "en"


class PerceptionDetectRequest(BaseModel):
    query: str
    rgb_image_ref: str | None = None
    depth_image_ref: str | None = None
    camera_info: dict[str, Any] = Field(default_factory=dict)
    robot_pose_map: Pose | None = None


class PerceptionDetectResponse(BaseModel):
    candidates: list[ObjectCandidate]
    latency_ms: float
