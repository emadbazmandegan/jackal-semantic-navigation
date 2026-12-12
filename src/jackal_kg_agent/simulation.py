from __future__ import annotations

from dataclasses import dataclass, field

from jackal_kg_agent.models import Frontier, Pose, WorldObject


@dataclass
class SimulatedWorld:
    robot_id: str = "jackal_01"
    start_pose: Pose = field(default_factory=lambda: Pose(x=0.0, y=0.0, yaw=0.0))
    objects: list[WorldObject] = field(default_factory=list)
    frontiers: list[Frontier] = field(default_factory=list)

    @classmethod
    def default(cls) -> "SimulatedWorld":
        return cls(
            objects=[
                WorldObject(
                    id="object_red_backpack_001",
                    label="red backpack",
                    category="backpack",
                    attributes={"color": "red"},
                    pose_map=Pose(x=4.2, y=1.2, z=0.4, yaw=0.0),
                    place_id="lab_room",
                    visibility_radius_m=2.4,
                ),
                WorldObject(
                    id="object_black_backpack_001",
                    label="black backpack",
                    category="backpack",
                    attributes={"color": "black"},
                    pose_map=Pose(x=3.35, y=1.55, z=0.4, yaw=0.0),
                    place_id="lab_room",
                    visibility_radius_m=2.4,
                ),
                WorldObject(
                    id="object_blue_mug_001",
                    label="blue mug",
                    category="mug",
                    attributes={"color": "blue"},
                    pose_map=Pose(x=5.0, y=-1.1, z=0.9, yaw=0.0),
                    place_id="lab_room",
                    visibility_radius_m=1.7,
                ),
                WorldObject(
                    id="object_white_mug_001",
                    label="white mug",
                    category="mug",
                    attributes={"color": "white"},
                    pose_map=Pose(x=3.75, y=-0.35, z=0.9, yaw=0.0),
                    place_id="lab_room",
                    visibility_radius_m=1.7,
                ),
                WorldObject(
                    id="object_cardboard_box_001",
                    label="cardboard box",
                    category="box",
                    attributes={"color": "brown"},
                    pose_map=Pose(x=2.0, y=-2.7, z=0.2, yaw=0.0),
                    place_id="hallway_2",
                    visibility_radius_m=2.0,
                ),
            ],
            frontiers=[
                Frontier(
                    id="frontier_hallway_1",
                    pose_map=Pose(x=1.2, y=0.0, yaw=0.0),
                    information_gain=1.2,
                    place_id="hallway_1",
                ),
                Frontier(
                    id="frontier_lab_entry",
                    pose_map=Pose(x=3.2, y=0.7, yaw=0.2),
                    information_gain=2.8,
                    place_id="lab_room",
                ),
                Frontier(
                    id="frontier_hallway_2",
                    pose_map=Pose(x=2.1, y=-2.3, yaw=-0.4),
                    information_gain=1.6,
                    place_id="hallway_2",
                ),
            ],
        )
