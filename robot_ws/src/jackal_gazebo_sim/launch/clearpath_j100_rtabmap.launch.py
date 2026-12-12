from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, GroupAction, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node, SetRemap


def generate_launch_description():
    pkg_rtabmap_launch = get_package_share_directory("rtabmap_launch")
    rtabmap_launch = PathJoinSubstitution([pkg_rtabmap_launch, "launch", "rtabmap.launch.py"])

    namespace = LaunchConfiguration("namespace")
    use_sim_time = LaunchConfiguration("use_sim_time")
    database_path = LaunchConfiguration("database_path")

    return LaunchDescription(
        [
            DeclareLaunchArgument("namespace", default_value="j100_kg/rtabmap"),
            DeclareLaunchArgument("use_sim_time", default_value="true"),
            DeclareLaunchArgument("database_path", default_value="/tmp/jackal_kg_rtabmap.db"),
            GroupAction(
                actions=[
                    SetRemap("/tf", "/j100_kg/tf"),
                    SetRemap("/tf_static", "/j100_kg/tf_static"),
                    IncludeLaunchDescription(
                        PythonLaunchDescriptionSource([rtabmap_launch]),
                        launch_arguments=[
                            ("namespace", namespace),
                            ("use_sim_time", use_sim_time),
                            ("rtabmap_viz", "false"),
                            ("rviz", "false"),
                            ("depth", "true"),
                            ("subscribe_rgb", "true"),
                            ("rgbd_sync", "true"),
                            ("approx_sync", "true"),
                            ("approx_rgbd_sync", "true"),
                            ("approx_sync_max_interval", "0.08"),
                            ("qos", "2"),
                            ("frame_id", "base_link"),
                            ("odom_frame_id", "odom"),
                            ("odom_topic", "/j100_kg/platform/odom/filtered"),
                            ("map_frame_id", "map"),
                            ("map_topic", "/j100_kg/rtabmap/grid_map"),
                            ("publish_tf_map", "false"),
                            ("visual_odometry", "false"),
                            ("icp_odometry", "false"),
                            ("rgb_topic", "/j100_kg/sensors/camera_0/color/image"),
                            ("depth_topic", "/j100_kg/sensors/camera_0/depth/image"),
                            ("camera_info_topic", "/j100_kg/sensors/camera_0/color/camera_info"),
                            ("subscribe_scan", "true"),
                            ("scan_topic", "/j100_kg/sensors/lidar2d_0/scan"),
                            ("database_path", database_path),
                            (
                                "args",
                                "--delete_db_on_start "
                                "--RGBD/NeighborLinkRefining true "
                                "--RGBD/ProximityBySpace true "
                                "--RGBD/LinearUpdate 0.20 "
                                "--RGBD/AngularUpdate 0.25 "
                                "--Rtabmap/DetectionRate 1.0 "
                                "--Mem/NotLinkedNodesKept false "
                                "--Mem/ImagePreDecimation 2 "
                                "--Mem/ImagePostDecimation 2 "
                                "--Reg/Strategy 1 "
                                "--Grid/FromDepth true "
                                "--Grid/3D true "
                                "--Grid/CellSize 0.05 "
                                "--Grid/RangeMax 8.0 "
                                "--Grid/MaxGroundHeight 0.15 "
                                "--Grid/MaxObstacleHeight 3.0",
                            ),
                        ],
                    ),
                    Node(
                        package="rtabmap_util",
                        executable="point_cloud_xyzrgb",
                        namespace=namespace,
                        name="live_rgbd_cloud",
                        parameters=[
                            {
                                "use_sim_time": use_sim_time,
                                "decimation": 4,
                                "voxel_size": 0.05,
                                "approx_sync": True,
                                "approx_sync_max_interval": 0.08,
                                "qos": 2,
                            }
                        ],
                        remappings=[
                            ("rgb/image", "/j100_kg/sensors/camera_0/color/image"),
                            ("depth/image", "/j100_kg/sensors/camera_0/depth/image"),
                            ("rgb/camera_info", "/j100_kg/sensors/camera_0/color/camera_info"),
                            ("cloud", "/j100_kg/rtabmap/live_cloud"),
                        ],
                        output="screen",
                    ),
                ]
            ),
        ]
    )
