//
// Created by will on 25-12-7.
//

#ifndef CONTROLLER_HPP
#define CONTROLLER_HPP

#include <vector>
#include <cmath>
#include <rclcpp/rclcpp.hpp>

struct Point2D {
  double x;
  double y;
};

class PurePursuit {
public:
  PurePursuit(rclcpp::Logger logger,double wheel_base, double lookahead)
      : wheel_base_(wheel_base), lookahead_(lookahead) , logger_(logger) {}

  /// path: world坐标系路径点
  /// pose: 当前车辆位置(x, y, yaw)
  double computeSteering(const std::vector<Point2D>& path,
                         double x, double y, double yaw);

private:
  double wheel_base_;
  double lookahead_;
  rclcpp::Logger logger_;
};

class PID {
public:
  PID(double kp, double ki, double kd) :
      kp_(kp), ki_(ki), kd_(kd),
      prev_error_(0), integral_(0) {}

  double compute(double target, double current, double dt);

private:
  double kp_, ki_, kd_;
  double prev_error_;
  double integral_;
};

#endif //CONTROLLER_HPP
