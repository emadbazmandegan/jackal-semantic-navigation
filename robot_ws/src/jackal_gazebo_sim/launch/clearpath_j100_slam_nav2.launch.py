from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, GroupAction, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node, PushRosNamespace, SetRemap


def generate_launch_description():
    pkg_nav2_bringup = get_package_share_directory("nav2_bringup")
    pkg_jackal_gazebo_sim = get_package_share_directory("jackal_gazebo_sim")
    nav2_launch = PathJoinSubstitution([pkg_nav2_bringup, "launch", "navigation_launch.py"])
    nav2_params = PathJoinSubstitution([pkg_jackal_gazebo_sim, "config", "j100_slam_nav2.yaml"])
    slam_params = PathJoinSubstitution([pkg_jackal_gazebo_sim, "config", "j100_slam_toolbox.yaml"])

    namespace = LaunchConfiguration("namespace")
    use_sim_time = LaunchConfiguration("use_sim_time")

    return LaunchDescription(
        [
            DeclareLaunchArgument("namespace", default_value="j100_kg"),
            DeclareLaunchArgument("use_sim_time", default_value="true"),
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
            GroupAction(
                actions=[
                    PushRosNamespace(namespace),
                    SetRemap(
                        "/j100_kg/global_costmap/sensors/lidar2d_0/scan",
                        "/j100_kg/sensors/lidar2d_0/scan",
                    ),
                    SetRemap(
                        "/j100_kg/local_costmap/sensors/lidar2d_0/scan",
                        "/j100_kg/sensors/lidar2d_0/scan",
                    ),
                    Node(
                        package="slam_toolbox",
                        executable="async_slam_toolbox_node",
                        name="slam_toolbox",
                        parameters=[slam_params, {"use_sim_time": use_sim_time}],
                        remappings=[
                            ("/tf", "tf"),
                            ("/tf_static", "tf_static"),
                            ("/scan", "/j100_kg/sensors/lidar2d_0/scan"),
                            ("/map", "/j100_kg/map"),
                            ("/map_metadata", "/j100_kg/map_metadata"),
                            ("scan", "/j100_kg/sensors/lidar2d_0/scan"),
                            ("map", "/j100_kg/map"),
                            ("map_metadata", "/j100_kg/map_metadata"),
                        ],
                        output="screen",
                    ),
                    IncludeLaunchDescription(
                        PythonLaunchDescriptionSource([nav2_launch]),
                        launch_arguments=[
                            ("namespace", namespace),
                            ("use_sim_time", use_sim_time),
                            ("params_file", nav2_params),
                            ("use_composition", "False"),
                        ],
                    ),
                ],
            ),
        ]
    )
