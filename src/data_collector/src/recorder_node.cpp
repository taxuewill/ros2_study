//
// Created by will on 25-12-8.
//
#include "recorder_node.hpp"

void RecorderNode::OnImageCallback(){
  RCLCPP_INFO(this->get_logger(), "OnImageCallback");
}