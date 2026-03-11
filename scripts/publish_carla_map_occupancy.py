#!/usr/bin/env python3
"""
把当前 CARLA 地图发布为 nav_msgs/OccupancyGrid，在 RViz2 里用 Map 类型显示。

需要：CARLA 已启动，ROS2 已 source。

用法：
  source /opt/ros/humble/setup.bash
  python3 scripts/publish_carla_map_occupancy.py
  # RViz2：Add -> By display type -> Map，Topic 选 /map，Fixed Frame 设为 map
"""

import argparse
import math
import sys

try:
    import carla
except ImportError:
    print("需要安装 carla 包", file=sys.stderr)
    sys.exit(1)

try:
    import rclpy
    from rclpy.node import Node
    from nav_msgs.msg import OccupancyGrid
    from geometry_msgs.msg import Pose
except ImportError:
    print("需要 ROS2 环境: source /opt/ros/humble/setup.bash", file=sys.stderr)
    sys.exit(1)


def build_occupancy_from_carla(client, resolution=0.25, waypoint_spacing=1.0, lane_half_width=2.0):
    """
    用 CARLA waypoints 生成 OccupancyGrid。
    resolution: 每格米数
    lane_half_width: 道路半宽（米），waypoint 周围该范围内标为可行驶(0)
    返回 (data, width, height, origin_x, origin_y)
    """
    world = client.get_world()
    carla_map = world.get_map()
    waypoints = carla_map.generate_waypoints(waypoint_spacing)

    if not waypoints:
        return None, 0, 0, 0.0, 0.0

    xs = [wp.transform.location.x for wp in waypoints]
    ys = [wp.transform.location.y for wp in waypoints]
    xmin, xmax = min(xs), max(xs)
    ymin, ymax = min(ys), max(ys)
    # 外扩一点边界
    margin = lane_half_width + 2.0
    xmin -= margin
    ymin -= margin
    xmax += margin
    ymax += margin

    width = int(math.ceil((xmax - xmin) / resolution))
    height = int(math.ceil((ymax - ymin) / resolution))
    if width <= 0 or height <= 0:
        return None, 0, 0, 0.0, 0.0

    # 默认 100（障碍），可行驶为 0
    data = [100] * (width * height)

    def world_to_cell(x, y):
        ix = int((x - xmin) / resolution)
        iy = int((y - ymin) / resolution)
        return ix, iy

    r_cell = max(1, int(lane_half_width / resolution))
    for wp in waypoints:
        cx, cy = wp.transform.location.x, wp.transform.location.y
        i0, j0 = world_to_cell(cx, cy)
        for di in range(-r_cell, r_cell + 1):
            for dj in range(-r_cell, r_cell + 1):
                if di * di + dj * dj <= r_cell * r_cell:
                    i, j = i0 + di, j0 + dj
                    if 0 <= i < width and 0 <= j < height:
                        idx = i + j * width
                        data[idx] = 0

    return data, width, height, xmin, ymin


class CarlaMapOccupancyPublisher(Node):
    def __init__(self, host, port, topic="/map", frame_id="map", resolution=0.25, rate=1.0):
        super().__init__("carla_map_occupancy_publisher")
        self.pub = self.create_publisher(OccupancyGrid, topic, 10)
        self.timer = self.create_timer(1.0 / rate, self.publish_map)
        self.client = None
        self.msg = None
        self.host = host
        self.port = port
        self.frame_id = frame_id
        self.resolution = resolution

    def build_once(self):
        if self.msg is not None:
            return True
        try:
            self.client = carla.Client(self.host, self.port)
            self.client.set_timeout(5.0)
            data, width, height, ox, oy = build_occupancy_from_carla(
                self.client, resolution=self.resolution
            )
        except Exception as e:
            self.get_logger().warn(f"连接 CARLA 或生成栅格失败: {e}")
            return False
        if data is None:
            return False
        msg = OccupancyGrid()
        msg.header.frame_id = self.frame_id
        msg.info.resolution = self.resolution
        msg.info.width = width
        msg.info.height = height
        msg.info.origin = Pose()
        msg.info.origin.position.x = float(ox)
        msg.info.origin.position.y = float(oy)
        msg.info.origin.position.z = 0.0
        msg.info.origin.orientation.w = 1.0
        msg.data = data
        self.msg = msg
        self.get_logger().info(
            f"栅格: {width}x{height}, resolution={self.resolution}m, topic={self.pub.topic_name}"
        )
        return True

    def publish_map(self):
        if self.msg is None and not self.build_once():
            return
        if self.msg is not None:
            self.msg.header.stamp = self.get_clock().now().to_msg()
            self.pub.publish(self.msg)


def main():
    parser = argparse.ArgumentParser(description="Publish CARLA map as OccupancyGrid for RViz2 Map")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=2000)
    parser.add_argument("--topic", default="/map")
    parser.add_argument("--frame-id", default="map")
    parser.add_argument("--resolution", type=float, default=0.25, help="Grid resolution (m)")
    parser.add_argument("--rate", type=float, default=1.0)
    args = parser.parse_args()

    rclpy.init()
    node = CarlaMapOccupancyPublisher(
        host=args.host,
        port=args.port,
        topic=args.topic,
        frame_id=args.frame_id,
        resolution=args.resolution,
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
