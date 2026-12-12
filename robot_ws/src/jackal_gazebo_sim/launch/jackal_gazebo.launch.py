from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, TimerAction
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    world_path = PathJoinSubstitution(
        [FindPackageShare("jackal_gazebo_sim"), "worlds", "jackal_lab.sdf"]
    )
    model_path = PathJoinSubstitution(
        [FindPackageShare("jackal_gazebo_sim"), "models", "jackal_kg_sim", "model.sdf"]
    )

    return LaunchDescription(
        [
            DeclareLaunchArgument("use_gui", default_value="true"),
            DeclareLaunchArgument("world", default_value=world_path),
            DeclareLaunchArgument("model", default_value=model_path),
            ExecuteProcess(
                cmd=["ign", "gazebo", "-r", LaunchConfiguration("world")],
                output="screen",
            ),
            TimerAction(
                period=2.0,
                actions=[
                    Node(
                        package="ros_gz_sim",
                        executable="create",
                        arguments=[
                            "-world",
                            "jackal_lab",
                            "-name",
                            "jackal",
                            "-file",
                            LaunchConfiguration("model"),
                            "-x",
                            "0",
                            "-y",
                            "0",
                            "-z",
                            "0.2",
                        ],
                        output="screen",
                    )
                ],
            ),
            Node(
                package="ros_gz_bridge",
                executable="parameter_bridge",
                arguments=[
                    "/clock@rosgraph_msgs/msg/Clock[ignition.msgs.Clock",
                    "/cmd_vel@geometry_msgs/msg/Twist@ignition.msgs.Twist",
                    "/odom@nav_msgs/msg/Odometry[ignition.msgs.Odometry",
                    "/tf@tf2_msgs/msg/TFMessage[ignition.msgs.Pose_V",
                    "/scan@sensor_msgs/msg/LaserScan[ignition.msgs.LaserScan",
                    "/camera/color/image@sensor_msgs/msg/Image[ignition.msgs.Image",
                    "/camera/color/camera_info@sensor_msgs/msg/CameraInfo[ignition.msgs.CameraInfo",
                ],
                remappings=[
                    ("/camera/color/image", "/camera/color/image_raw"),
                ],
                output="screen",
            ),
        ]
    )
