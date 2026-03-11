//
// Created by will on 25-12-7.
//
#include "controller.hpp"
#include <rclcpp/rclcpp.hpp>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <nav_msgs/msg/path.hpp>
#include <chrono>
#include <carla_msgs/msg/carla_ego_vehicle_control.hpp>

using namespace std::chrono_literals;

class LaneFollower : public rclcpp::Node {
public:
    LaneFollower() : Node("lane_follower"),
        pp_(this->get_logger(),2.7, 5.0),           // wheel_base = 2.7m, lookahead 5m
        pid_(0.3, 0.0, 0.05)     // 简单 PID 参数（可调）
    {
        path_sub_ = this->create_subscription<nav_msgs::msg::Path>(
            "/lane_centerline", 1,
            std::bind(&LaneFollower::onPath, this, std::placeholders::_1)
        );

        pose_sub_ = this->create_subscription<nav_msgs::msg::Odometry>(
            "/carla/ego_vehicle/odometry", 1,
            std::bind(&LaneFollower::onOdom, this, std::placeholders::_1)
        );

        control_pub_ = this->create_publisher<carla_msgs::msg::CarlaEgoVehicleControl>(
            "/carla/ego_vehicle/vehicle_control_cmd", 1);

        timer_ = this->create_wall_timer(
            50ms, std::bind(&LaneFollower::controlLoop, this));
        RCLCPP_INFO_STREAM(this->get_logger(), "LaneFollower initialized , log name is "<< this->get_logger().get_name());
        RCLCPP_INFO(rclcpp::get_logger("MyNode"), "Global log");
    }

private:
    // --- Callbacks ---
    void onPath(const nav_msgs::msg::Path::SharedPtr msg)
    {
        path_.clear();
        for (auto &p : msg->poses) {
            path_.push_back({p.pose.position.x, p.pose.position.y});
        }
    }

    void onOdom(const nav_msgs::msg::Odometry::SharedPtr msg)
    {
        x_ = msg->pose.pose.position.x;
        y_ = msg->pose.pose.position.y;

        auto &q = msg->pose.pose.orientation;
        yaw_ = atan2(2.0 * (q.w*q.z + q.x*q.y),
                     1.0 - 2.0 * (q.y*q.y + q.z*q.z));

        current_speed_ = msg->twist.twist.linear.x;
        RCLCPP_INFO_STREAM(this->get_logger(),"onOdom Callback frame: "<< msg->header.frame_id <<" current x: " << x_ <<" y: " <<y_<<" yaw: " <<yaw_<<" current speed: " <<current_speed_);
    }

    // --- Control Loop ---
    void controlLoop()
    {
        if (path_.empty()) return;

        double steering = pp_.computeSteering(path_, x_, y_, yaw_);

        double speed_cmd = pid_.compute(target_speed_, current_speed_, 0.05);

        carla_msgs::msg::CarlaEgoVehicleControl cmd;
        cmd.steer = steering;
        cmd.throttle = std::clamp(speed_cmd, 0.0, 1.0);
        cmd.brake = (speed_cmd < 0 ? -speed_cmd : 0);
        RCLCPP_INFO_STREAM(this->get_logger(), "steering: " << cmd.steer << " throttle: " << cmd.throttle << " brake: " << cmd.brake);
        control_pub_->publish(cmd);
    }

    // --- ROS ---
    rclcpp::Subscription<nav_msgs::msg::Path>::SharedPtr path_sub_;
    rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr pose_sub_;
    rclcpp::Publisher<carla_msgs::msg::CarlaEgoVehicleControl>::SharedPtr control_pub_;

    rclcpp::TimerBase::SharedPtr timer_;

    // --- data ---
    std::vector<Point2D> path_;
    double x_{0}, y_{0}, yaw_{0};
    double current_speed_{0};
    double target_speed_{2};  // 目标速度 10 m/s

    PurePursuit pp_;
    PID pid_;
};

// ================= Pure Pursuit 实现 ===================
double PurePursuit::computeSteering(const std::vector<Point2D>& path,
                                    double x, double y, double yaw)
{
    // 找到距离车辆最近的lookahead点
    Point2D target;
    double min_dist = 1e9;

    for (auto &p : path) {
        double dx = p.x - x;
        double dy = p.y - y;
        double dist = sqrt(dx*dx + dy*dy);
        if (fabs(dist - lookahead_) < min_dist) {
            min_dist = fabs(dist - lookahead_);
            target = p;
        }
    }

    // 转换到车辆坐标系
    double dx = target.x - x;
    double dy = target.y - y;
    RCLCPP_INFO_STREAM(logger_, "target.x: " << target.x << " target.y: " << target.y << " dx: " << dx << " dy: " << dy);
    // double local_x =  cos(yaw) * dx + sin(yaw) * dy;
    double local_y = -sin(yaw) * dx + cos(yaw) * dy;

    // 纯追踪角度（CARLA: steer 正=右转 负=左转）
    double steering = atan2(2.0 * wheel_base_ * local_y,
                             lookahead_ * lookahead_);

    return std::clamp(steering, -1.0, 1.0);
}

// ================= PID 实现 ===================
double PID::compute(double target, double current, double dt)
{
    double error = target - current;
    integral_ += error * dt;
    double derivative = (error - prev_error_) / dt;

    prev_error_ = error;

    return kp_*error + ki_*integral_ + kd_*derivative;
}

// ================= main ===================
int main(int argc, char **argv)
{
    rclcpp::init(argc, argv);
    rclcpp::spin(std::make_shared<LaneFollower>());
    rclcpp::shutdown();
    return 0;
}