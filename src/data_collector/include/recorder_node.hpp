//
// Created by will on 25-12-8.
//

#ifndef RECORDER_NODE_HPP
#define RECORDER_NODE_HPP

#include <rclcpp/rclcpp.hpp>

class RecorderNode : public rclcpp::Node{
public:
  RecorderNode():Node("recorder_node"){
    RCLCPP_INFO(this->get_logger(), "Create RecorderNode");
  }

private:
  void OnImageCallback();

};

#endif //RECORDER_NODE_HPP
