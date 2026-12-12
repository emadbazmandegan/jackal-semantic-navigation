import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    IncludeLaunchDescription,
    OpaqueFunction,
    SetEnvironmentVariable,
)
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import EnvironmentVariable, LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node

ARGUMENTS = [
    DeclareLaunchArgument("setup_path", default_value=[EnvironmentVariable("HOME"), "/clearpath/"]),
    DeclareLaunchArgument("world", default_value="warehouse"),
    DeclareLaunchArgument("world_path", default_value=""),
    DeclareLaunchArgument("rviz", default_value="false"),
    DeclareLaunchArgument("use_sim_time", default_value="true"),
    DeclareLaunchArgument("generate", default_value="true"),
    DeclareLaunchArgument("x", default_value="0.0"),
    DeclareLaunchArgument("y", default_value="0.0"),
    DeclareLaunchArgument("z", default_value="0.15"),
    DeclareLaunchArgument("yaw", default_value="0.0"),
]


def launch_setup(context, *args, **kwargs):
    pkg_clearpath_gz = get_package_share_directory("clearpath_gz")
    pkg_ros_gz_sim = get_package_share_directory("ros_gz_sim")

    gz_launch = PathJoinSubstitution([pkg_ros_gz_sim, "launch", "gz_sim.launch.py"])
    robot_spawn_launch = PathJoinSubstitution([pkg_clearpath_gz, "launch", "robot_spawn.launch.py"])
    world_name = LaunchConfiguration("world")
    custom_world_path = LaunchConfiguration("world_path").perform(context)
    world_path = custom_world_path or os.path.join(
        pkg_clearpath_gz,
        "worlds",
        f"{world_name.perform(context)}.sdf",
    )

    gazebo_server = IncludeLaunchDescription(
        PythonLaunchDescriptionSource([gz_launch]),
        launch_arguments=[
            ("gz_args", [world_path, " -s -r -v 4"]),
            ("on_exit_shutdown", "true"),
        ],
    )

    robot_spawn = IncludeLaunchDescription(
        PythonLaunchDescriptionSource([robot_spawn_launch]),
        launch_arguments=[
            ("setup_path", LaunchConfiguration("setup_path")),
            ("world", world_name),
            ("rviz", "false"),
            ("use_sim_time", LaunchConfiguration("use_sim_time")),
            ("generate", LaunchConfiguration("generate")),
            ("x", LaunchConfiguration("x")),
            ("y", LaunchConfiguration("y")),
            ("z", LaunchConfiguration("z")),
            ("yaw", LaunchConfiguration("yaw")),
        ],
    )

    clock_bridge = Node(
        package="ros_gz_bridge",
        executable="parameter_bridge",
        name="clock_bridge",
        output="screen",
        arguments=["/clock@rosgraph_msgs/msg/Clock[ignition.msgs.Clock"],
    )

    return [gazebo_server, clock_bridge, robot_spawn]


def generate_launch_description():
    pkg_clearpath_gz = get_package_share_directory("clearpath_gz")
    packages_paths = [
        os.path.join(path, "share")
        for path in os.getenv("AMENT_PREFIX_PATH", "").split(":")
        if path
    ]
    extra_paths = [
        path for path in os.getenv("JACKAL_GAZEBO_EXTRA_RESOURCE_PATHS", "").split(":") if path
    ]
    resource_path = [
        os.path.join(pkg_clearpath_gz, "worlds"),
        ":" + ":".join(extra_paths + packages_paths),
    ]

    ld = LaunchDescription(ARGUMENTS)
    ld.add_action(SetEnvironmentVariable(name="IGN_GAZEBO_RESOURCE_PATH", value=resource_path))
    ld.add_action(SetEnvironmentVariable(name="GZ_SIM_RESOURCE_PATH", value=resource_path))
    ld.add_action(OpaqueFunction(function=launch_setup))
    return ld
