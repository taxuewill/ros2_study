import carla
import rclpy
from rclpy.node import Node
from nav_msgs.msg import OccupancyGrid
import numpy as np

class CarlaMapNode(Node):
    def __init__(self):
        super().__init__('carla_map_node')
        
        # 连接到CARLA服务器
        self.client = carla.Client('localhost', 2000)
        self.client.set_timeout(10.0)
        self.world = self.client.get_world()
        self.map = self.world.get_map()
        
        # 发布地图
        self.map_pub = self.create_publisher(OccupancyGrid, '/carla/map2', 10)
        
        # 获取地图的航点
        self.waypoints = self.map.generate_waypoints(2.0)
        
        # 创建定时器发布地图
        self.timer = self.create_timer(5.0, self.publish_carla_map)
        
    def publish_carla_map(self):
        # 创建地图消息
        map_msg = OccupancyGrid()
        map_msg.header.stamp = self.get_clock().now().to_msg()
        map_msg.header.frame_id = 'map'
        
        # 设置地图参数（需要根据实际情况调整）
        resolution = 0.5  # 米/像素
        width = 200  # 像素
        height = 200  # 像素
        origin_x = -50.0  # 米
        origin_y = -50.0  # 米
        
        map_msg.info.resolution = float(resolution)
        map_msg.info.width = width
        map_msg.info.height = height
        map_msg.info.origin.position.x = float(origin_x)
        map_msg.info.origin.position.y = float(origin_y)
        map_msg.info.origin.position.z = 0.0
        map_msg.info.origin.orientation.w = 1.0
        
        # 初始化地图数据（-1表示未知）
        map_data = np.ones(width * height, dtype=np.int8) * -1
        
        # 根据航点填充地图
        for waypoint in self.waypoints:
            location = waypoint.transform.location
            x = location.x
            y = location.y
            
            # 转换为像素坐标
            pixel_x = int((x - origin_x) / resolution)
            pixel_y = int((y - origin_y) / resolution)
            
            if 0 <= pixel_x < width and 0 <= pixel_y < height:
                idx = pixel_y * width + pixel_x
                map_data[idx] = 0  # 可通行区域
        
        map_msg.data = map_data.tolist()
        self.map_pub.publish(map_msg)
        self.get_logger().info(f'Published CARLA map with {len(self.waypoints)} waypoints')

def main(args=None):
    rclpy.init(args=args)
    node = CarlaMapNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()