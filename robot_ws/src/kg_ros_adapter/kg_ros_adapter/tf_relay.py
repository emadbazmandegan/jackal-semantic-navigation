import rclpy
from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from tf2_msgs.msg import TFMessage


class TfRelay(Node):
    def __init__(self) -> None:
        super().__init__("tf_relay")
        self.declare_parameter("input_tf", "/j100_kg/tf")
        self.declare_parameter("output_tf", "/tf")
        self.declare_parameter("input_tf_static", "/j100_kg/tf_static")
        self.declare_parameter("output_tf_static", "/tf_static")
        self.declare_parameter("input_odom", "/j100_kg/platform/odom")
        self.declare_parameter("odom_frame", "odom")
        self.declare_parameter("base_frame", "base_link")

        input_tf = self.get_parameter("input_tf").value
        output_tf = self.get_parameter("output_tf").value
        input_tf_static = self.get_parameter("input_tf_static").value
        output_tf_static = self.get_parameter("output_tf_static").value
        input_odom = self.get_parameter("input_odom").value
        self.odom_frame = self.get_parameter("odom_frame").value
        self.base_frame = self.get_parameter("base_frame").value

        tf_qos = QoSProfile(depth=100, reliability=ReliabilityPolicy.RELIABLE)
        static_qos = QoSProfile(
            depth=10,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        self.tf_pub = self.create_publisher(TFMessage, output_tf, tf_qos)
        self.tf_static_pub = self.create_publisher(TFMessage, output_tf_static, static_qos)
        if input_tf != output_tf:
            self.create_subscription(TFMessage, input_tf, self.tf_pub.publish, tf_qos)
            self.get_logger().info(f"Relaying TF {input_tf} -> {output_tf}")
        else:
            self.get_logger().info(f"Using TF topic {output_tf} without self-relay")
        if input_tf_static != output_tf_static:
            self.create_subscription(
                TFMessage, input_tf_static, self.tf_static_pub.publish, static_qos
            )
            self.get_logger().info(f"Relaying static TF {input_tf_static} -> {output_tf_static}")
        else:
            self.get_logger().info(f"Using static TF topic {output_tf_static} without self-relay")
        self.create_subscription(Odometry, input_odom, self._publish_odom_tf, 50)
        self.get_logger().info(f"Broadcasting odom TF from {input_odom}")

    def _publish_odom_tf(self, message: Odometry) -> None:
        transform = TransformStamped()
        transform.header = message.header
        transform.header.frame_id = self.odom_frame
        transform.child_frame_id = self.base_frame
        transform.transform.translation.x = message.pose.pose.position.x
        transform.transform.translation.y = message.pose.pose.position.y
        transform.transform.translation.z = message.pose.pose.position.z
        transform.transform.rotation = message.pose.pose.orientation
        self.tf_pub.publish(TFMessage(transforms=[transform]))


def main() -> None:
    rclpy.init()
    node = TfRelay()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()
