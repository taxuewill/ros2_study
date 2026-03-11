#include <cstdio>

#include <rclcpp/rclcpp.hpp>
#include "recorder_node.hpp"


int main(int argc, char ** argv){
  rclcpp::init(argc, argv);
  auto node = std::make_shared<RecorderNode>();
  rclcpp::spin(node);
  rclcpp::shutdown();

  printf("hello world data_collector package\n");
  return 0;
}
