from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    ExecuteProcess,
    GroupAction,
    IncludeLaunchDescription,
    TimerAction,
)
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import EnvironmentVariable, LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node


def generate_launch_description():
    pkg_clearpath_nav2 = get_package_share_directory("clearpath_nav2_demos")
    localization_launch = PathJoinSubstitution(
        [pkg_clearpath_nav2, "launch", "localization.launch.py"]
    )
    nav2_launch = PathJoinSubstitution([pkg_clearpath_nav2, "launch", "nav2.launch.py"])
    default_map = PathJoinSubstitution([pkg_clearpath_nav2, "maps", "warehouse.yaml"])

    setup_path = LaunchConfiguration("setup_path")
    use_sim_time = LaunchConfiguration("use_sim_time")
    map_path = LaunchConfiguration("map")
    publish_initial_pose_cmd = (
        "msg=$(python3 -c 'import math, os; "
        'x=float(os.getenv("JACKAL_INITIALPOSE_X", "0.0")); '
        'y=float(os.getenv("JACKAL_INITIALPOSE_Y", "0.0")); '
        'yaw=float(os.getenv("JACKAL_INITIALPOSE_YAW", "0.0")); '
        'print("{header: {frame_id: map}, pose: {pose: {position: '
        '{x: %.6f, y: %.6f, z: 0.0}, orientation: {z: %.9f, w: %.9f}}}}" '
        "% (x, y, math.sin(yaw/2.0), math.cos(yaw/2.0)))'); "
        "timeout 8 ros2 topic pub --once --wait-matching-subscriptions 1 "
        '/j100_kg/initialpose geometry_msgs/msg/PoseWithCovarianceStamped "$msg"'
    )

    def velocity_param_cmd(name: str, default: str, env_name: str) -> list[str]:
        return [
            "bash",
            "-lc",
            (
                f"value=${{{env_name}:-'{default}'}}; "
                "timeout 8 ros2 param set --no-daemon "
                f'/j100_kg/velocity_smoother {name} "$value" || true'
            ),
        ]

    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "setup_path",
                default_value=[EnvironmentVariable("HOME"), "/clearpath/"],
            ),
            DeclareLaunchArgument("use_sim_time", default_value="true"),
            DeclareLaunchArgument("map", default_value=default_map),
            GroupAction(
                actions=[
                    Node(
                        package="kg_ros_adapter",
                        executable="tf_relay",
                        name="j100_kg_tf_relay",
                        parameters=[
                            {
                                "input_tf": "/j100_kg/tf",
                                "output_tf": "/j100_kg/tf",
                                "input_tf_static": "/j100_kg/tf_static",
                                "output_tf_static": "/j100_kg/tf_static",
                                "input_odom": "/j100_kg/platform/odom",
                                "odom_frame": "odom",
                                "base_frame": "base_link",
                            }
                        ],
                        output="screen",
                    ),
                    IncludeLaunchDescription(
                        PythonLaunchDescriptionSource([localization_launch]),
                        launch_arguments=[
                            ("setup_path", setup_path),
                            ("use_sim_time", use_sim_time),
                            ("map", map_path),
                        ],
                    ),
                    TimerAction(
                        period=6.0,
                        actions=[
                            IncludeLaunchDescription(
                                PythonLaunchDescriptionSource([nav2_launch]),
                                launch_arguments=[
                                    ("setup_path", setup_path),
                                    ("use_sim_time", use_sim_time),
                                ],
                            ),
                        ],
                    ),
                ],
            ),
            TimerAction(
                period=12.0,
                actions=[
                    ExecuteProcess(
                        cmd=[
                            "bash",
                            "-lc",
                            publish_initial_pose_cmd,
                        ],
                        output="screen",
                    )
                ],
            ),
            TimerAction(
                period=16.0,
                actions=[
                    ExecuteProcess(
                        cmd=velocity_param_cmd(
                            "max_velocity",
                            "[2.0, 0.0, 2.0]",
                            "JACKAL_NAV2_MAX_VELOCITY",
                        ),
                        output="screen",
                    ),
                    ExecuteProcess(
                        cmd=velocity_param_cmd(
                            "min_velocity",
                            "[-1.0, 0.0, -2.0]",
                            "JACKAL_NAV2_MIN_VELOCITY",
                        ),
                        output="screen",
                    ),
                    ExecuteProcess(
                        cmd=velocity_param_cmd(
                            "max_accel",
                            "[3.0, 0.0, 4.0]",
                            "JACKAL_NAV2_MAX_ACCEL",
                        ),
                        output="screen",
                    ),
                    ExecuteProcess(
                        cmd=velocity_param_cmd(
                            "max_decel",
                            "[-3.0, 0.0, -4.0]",
                            "JACKAL_NAV2_MAX_DECEL",
                        ),
                        output="screen",
                    ),
                ],
            ),
        ]
    )
