#!/usr/bin/env python3
"""
把当前 CARLA 地图以 nav_msgs/Path 发布，在 RViz2 中显示。

需要：CARLA 已启动，ROS2 已 source。坐标系与 /carla/ego_vehicle/odometry 一致（frame_id=map）。

用法：
  source /opt/ros/humble/setup.bash
  python3 scripts/publish_carla_map_rviz.py
  # 在 RViz2 中：Add -> By topic -> /carla_map_path -> Path，Fixed Frame 设为 map
"""

import argparse
import sys

try:
    import carla
except ImportError:
    print("需要安装 carla 包", file=sys.stderr)
    sys.exit(1)

try:
    import rclpy
    from rclpy.node import Node
    from nav_msgs.msg import Path
    from geometry_msgs.msg import PoseStamped
    from std_msgs.msg import Header
except ImportError:
    print("需要 ROS2 环境: source /opt/ros/humble/setup.bash 并安装 rclpy", file=sys.stderr)
    sys.exit(1)


def get_carla_map_path(client, waypoint_spacing=2.0):
    """从 CARLA 获取当前地图的 waypoint 序列，返回 (x_list, y_list) 在 map 坐标系下。"""
    world = client.get_world()
    carla_map = world.get_map()
    waypoints = carla_map.generate_waypoints(waypoint_spacing)
    xs, ys = [], []
    for wp in waypoints:
        t = wp.transform
        xs.append(t.location.x)
        ys.append(t.location.y)
    return xs, ys


class CarlaMapPathPublisher(Node):
    def __init__(self, host, port, frame_id="map", topic="/carla_map_path", spacing=2.0, rate=1.0):
        super().__init__("carla_map_path_publisher")
        self.host = host
        self.port = port
        self.frame_id = frame_id
        self.spacing = spacing
        self.pub = self.create_publisher(Path, topic, 10)
        self.timer = self.create_timer(1.0 / rate, self.publish_path)
        self.client = None
        self.path_msg = None

    def connect_and_build_path(self):
        if self.client is not None:
            return True
        try:
            self.client = carla.Client(self.host, self.port)
            self.client.set_timeout(5.0)
            xs, ys = get_carla_map_path(self.client, self.spacing)
        except Exception as e:
            self.get_logger().warn(f"连接 CARLA 失败: {e}")
            return False
        path = Path()
        path.header.frame_id = self.frame_id
        for x, y in zip(xs, ys):
            p = PoseStamped()
            p.header.frame_id = self.frame_id
            p.pose.position.x = float(x)
            p.pose.position.y = float(y)
            p.pose.position.z = 0.0
            p.pose.orientation.w = 1.0
            path.poses.append(p)
        self.path_msg = path
        self.get_logger().info(f"已生成 {len(path.poses)} 个路点，topic: {self.pub.topic_name}")
        return True

    def publish_path(self):
        if self.path_msg is None and not self.connect_and_build_path():
            return
        if self.path_msg is not None:
            self.path_msg.header.stamp = self.get_clock().now().to_msg()
            self.pub.publish(self.path_msg)


def main():
    parser = argparse.ArgumentParser(description="Publish CARLA map as Path for RViz2")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=2000)
    parser.add_argument("--frame-id", default="map", help="Path frame_id (与 odometry 一致)")
    parser.add_argument("--topic", default="/carla_map_path")
    parser.add_argument("--spacing", type=float, default=2.0, help="Waypoint spacing (m)")
    parser.add_argument("--rate", type=float, default=1.0, help="Publish rate (Hz)")
    args = parser.parse_args()

    rclpy.init()
    node = CarlaMapPathPublisher(
        host=args.host,
        port=args.port,
        frame_id=args.frame_id,
        topic=args.topic,
        spacing=args.spacing,
        rate=args.rate,
    )
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
