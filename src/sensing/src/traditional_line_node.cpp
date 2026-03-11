//
// Created by will on 25-12-7.
//
#include "traditional_line.hpp"
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <nav_msgs/msg/path.hpp>
#include <cv_bridge/cv_bridge.h>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <visualization_msgs/msg/marker.hpp>
#include <chrono>
#include <mutex>
#include <carla_msgs/msg/carla_ego_vehicle_control.hpp>

#include <tf2/LinearMath/Quaternion.h>
#include <tf2/LinearMath/Matrix3x3.h>
using namespace std::chrono_literals;


class TraditionalLineNode : public rclcpp::Node{

public:
    TraditionalLineNode():Node("traditional_line_node"){
        InitPubSub();
        InitTimer();
    };

    // 参数结构体
    struct LaneParams {
        double lane_width = 3.5;            // 车道宽度（米）
        double right_lane_offset = 1.75;    // 右车道中心偏移（米）
        double lookahead_distance = 50.0;   // 前瞻距离
        double point_spacing = 1.0;         // 路径点间距
        double lateral_gain = 0.1;          // 横向控制增益
        double smoothing_factor = 0.3;      // 平滑因子
    };

    void InitPubSub(){
        // 创建订阅和发布
        image_sub_ = this->create_subscription<sensor_msgs::msg::Image>(
            "/carla/ego_vehicle/rgb_front/image", 10,
            std::bind(&TraditionalLineNode::OnImageCallback, this, std::placeholders::_1));

        process_pub_ = this->create_publisher<sensor_msgs::msg::Image>(
            "/process/image_color", 10);
        // 订阅 odometry
        odom_sub_ = this->create_subscription<nav_msgs::msg::Odometry>(
            "/carla/ego_vehicle/odometry", 10,
            std::bind(&TraditionalLineNode::OnOdomCallback, this, std::placeholders::_1));
        // 发布路径
        path_pub_ = this->create_publisher<nav_msgs::msg::Path>(
            "/lane_centerline", 10);
        // 发布车道线标记（用于调试）
        lane_marker_pub_ = this->create_publisher<visualization_msgs::msg::Marker>(
            "/carla/ego_vehicle/lane_markers", 10);
        RCLCPP_INFO(this->get_logger(), "Subscribers initialized");

    }

    void InitTimer(){
        // 主定时器：生成路径
        main_timer_ = this->create_wall_timer(
            std::chrono::milliseconds(100),  // 10Hz
            std::bind(&TraditionalLineNode::generatePath, this));
    }

    void OnImageCallback(const sensor_msgs::msg::Image::SharedPtr msg){
        // 转换OpenCV图像
        cv_bridge::CvImagePtr cv_ptr = cv_bridge::toCvCopy(
            msg, sensor_msgs::image_encodings::BGR8);
        auto result = detector_.DetectLines(cv_ptr->image);;
        auto& process_image = result.processed_image;
        // 存储结果
        {
            std::lock_guard<std::mutex> lock(mutex_);
            lane_result_ = result;
            image_received_ = true;
        }
        auto mask_msg = cv_bridge::CvImage(
            msg->header, "bgr8", process_image).toImageMsg();
        process_pub_->publish(*mask_msg);
    }

    // odometry 回调
    void OnOdomCallback(const nav_msgs::msg::Odometry::SharedPtr msg) {
        std::lock_guard<std::mutex> lock(mutex_);
        RCLCPP_INFO(this->get_logger(), "Received odom message");
        current_odom_ = *msg;
        odom_received_ = true;
    }


private:
    // ROS
    rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr image_sub_;
    rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr process_pub_;
    rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr odom_sub_;
    rclcpp::Publisher<visualization_msgs::msg::Marker>::SharedPtr lane_marker_pub_;
    rclcpp::Publisher<nav_msgs::msg::Path>::SharedPtr path_pub_;
    TraditionalLineDetector detector_;
    rclcpp::TimerBase::SharedPtr main_timer_;

    nav_msgs::msg::Odometry current_odom_;
    LaneDetectionResult lane_result_;
    double target_lateral_offset_ = 0.0;

    std::mutex mutex_;
    bool odom_received_ = false;
    bool image_received_ = false;

    LaneParams params_;
    double pixel_to_meter_ = 0.01;  // 像素到米的转换比例（需要根据相机标定调整）
    double last_lateral_offset_ = 0.0;

    void GenerateAndPublishPath() {
        std::lock_guard<std::mutex> lock(mutex_);

        double start_x = current_odom_.pose.pose.position.x;
        double start_y = current_odom_.pose.pose.position.y;
        double start_yaw = getYawFromQuaternion(current_odom_.pose.pose.orientation);

        auto path_msg = std::make_unique<nav_msgs::msg::Path>();
        path_msg->header.stamp = this->now();
        path_msg->header.frame_id = current_odom_.header.frame_id;

        // 生成路径
        double lookahead = this->get_parameter("lookahead_distance").as_double();

        for (double d = 0; d <= lookahead; d += 1.0) {
            // 平滑的横向偏移
            double offset = target_lateral_offset_ * (1.0 - exp(-d / 10.0));

            geometry_msgs::msg::PoseStamped pose;
            pose.header = path_msg->header;

            pose.pose.position.x = start_x + d * cos(start_yaw) - offset * sin(start_yaw);
            pose.pose.position.y = start_y + d * sin(start_yaw) + offset * cos(start_yaw);
            pose.pose.position.z = 0.0;

            // 根据横向偏移调整朝向
            if (d < lookahead) {
                double next_d = d + 1.0;
                double next_offset = target_lateral_offset_ * (1.0 - exp(-next_d / 10.0));
                double path_yaw = start_yaw + atan2(next_offset - offset, 1.0);
                pose.pose.orientation = createQuaternionFromYaw(path_yaw);
            } else {
                pose.pose.orientation = createQuaternionFromYaw(start_yaw);
            }
            RCLCPP_INFO_STREAM(this->get_logger(), "pose x " << pose.pose.position.x <<
                                ", y " << pose.pose.position.y << ", z " << pose.pose.position.z);

            path_msg->poses.push_back(pose);
        }

        path_pub_->publish(std::move(path_msg));
    }

    // 生成路径
    void generatePath() {
        if (!odom_received_) {
            RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 1000,
                                "Waiting for odometry data...");
            return;
        }

        nav_msgs::msg::Odometry odom;
        LaneDetectionResult lane_result;
        bool lane_detected = false;

        {
            std::lock_guard<std::mutex> lock(mutex_);
            odom = current_odom_;

            if (image_received_) {
                lane_result = lane_result_;
                lane_detected = lane_result.detected;
            }
        }

        // 获取车辆当前状态
        double x = odom.pose.pose.position.x;
        double y = odom.pose.pose.position.y;
        double yaw = getYawFromQuaternion(odom.pose.pose.orientation);

        // 计算速度（用于调整前瞻距离）
        double vx = odom.twist.twist.linear.x;
        double vy = odom.twist.twist.linear.y;
        double speed = sqrt(vx*vx + vy*vy);
        RCLCPP_INFO_STREAM(this->get_logger(),"x: "<< x << " , y: "<< y<< " , speed: " << speed);
        // 动态调整前瞻距离（基于速度）
        double dynamic_lookahead = std::max(params_.lookahead_distance,
                                           speed * 2.0);  // 2秒前瞻

        // 生成路径
        auto path_msg = generateLaneFollowingPath(x, y, yaw, dynamic_lookahead,
                                                 lane_detected, lane_result);

        // 发布路径
        path_pub_->publish(std::move(path_msg));

        // 发布车道标记（用于调试）
        if (lane_detected) {
            publishLaneMarkers(odom, lane_result);
        }
    }

    // 生成车道跟随路径
    std::unique_ptr<nav_msgs::msg::Path> generateLaneFollowingPath(
        double start_x, double start_y, double start_yaw,
        double lookahead_distance, bool lane_detected,
        const LaneDetectionResult& lane_result) {

        auto path_msg = std::make_unique<nav_msgs::msg::Path>();
        path_msg->header.stamp = this->now();
        path_msg->header.frame_id = current_odom_.header.frame_id;

        // 计算目标横向偏移
        double target_lateral_offset = 0.0;  // 右侧车道中心

        if (lane_detected) {
            // 根据检测到的车道偏移进行调整
            // 如果检测到偏离右侧车道中心，生成调整路径
            target_lateral_offset = -lane_result.lateral_offset_meters * params_.lateral_gain;

            // 限制最大调整幅度
            double max_offset = params_.lane_width / 4.0;
            target_lateral_offset = std::max(-max_offset, std::min(max_offset, target_lateral_offset));
        }

        // 生成路径点
        int num_points = static_cast<int>(lookahead_distance / params_.point_spacing);
        RCLCPP_INFO_STREAM(this->get_logger(), "num_points: " << num_points);

        for (int i = 0; i <= num_points; ++i) {
            double distance = i * params_.point_spacing;

            // 计算平滑的横向偏移（随着距离增加逐渐调整）
            double lateral_offset = target_lateral_offset * (1.0 - exp(-distance / 10.0));

            // 应用平滑因子
            if (i > 0) {
                double prev_offset = last_lateral_offset_;
                lateral_offset = prev_offset + (lateral_offset - prev_offset) * params_.smoothing_factor;
            }

            // 计算路径点位置
            geometry_msgs::msg::PoseStamped pose;
            pose.header = path_msg->header;

            // 前进方向 + 横向偏移
            pose.pose.position.x = start_x + distance * cos(start_yaw)
                                  - lateral_offset * sin(start_yaw);
            pose.pose.position.y = start_y + distance * sin(start_yaw)
                                  + lateral_offset * cos(start_yaw);
            pose.pose.position.z = 0.0;

            // 计算路径朝向（稍微考虑横向偏移的变化）
            if (i < num_points) {
                double next_distance = (i + 1) * params_.point_spacing;
                double next_offset = target_lateral_offset * (1.0 - exp(-next_distance / 10.0));
                double next_offset_smooth = last_lateral_offset_ + (next_offset - last_lateral_offset_) * params_.smoothing_factor;

                double delta_offset = next_offset_smooth - lateral_offset;
                double path_yaw = start_yaw + atan2(delta_offset, params_.point_spacing);
                pose.pose.orientation = createQuaternionFromYaw(path_yaw);
            } else {
                pose.pose.orientation = createQuaternionFromYaw(start_yaw);
            }
            RCLCPP_INFO_STREAM(this->get_logger(), "pose x " << pose.pose.position.x <<
                               ", y " << pose.pose.position.y << ", z " << pose.pose.position.z);
            path_msg->poses.push_back(pose);
        }

        // 保存最后的偏移值用于下次平滑
        last_lateral_offset_ = target_lateral_offset * (1.0 - exp(-lookahead_distance / 10.0));

        // 记录日志
        if (lane_detected) {
            RCLCPP_DEBUG(this->get_logger(),
                        "Generated path with %zu points, lateral offset: %.3f m",
                        path_msg->poses.size(), lane_result.lateral_offset_meters);
        }

        return path_msg;
    }

    // 发布车道标记（用于RVIZ可视化）
    void publishLaneMarkers(const nav_msgs::msg::Odometry& odom,
                           const LaneDetectionResult& lane_result) {
        auto marker = std::make_unique<visualization_msgs::msg::Marker>();
        marker->header.frame_id = odom.header.frame_id;
        marker->header.stamp = this->now();
        marker->ns = "lane_markers";
        marker->id = 0;
        marker->type = visualization_msgs::msg::Marker::LINE_STRIP;
        marker->action = visualization_msgs::msg::Marker::ADD;

        // 设置颜色（青色）
        marker->color.r = 0.0f;
        marker->color.g = 1.0f;
        marker->color.b = 1.0f;
        marker->color.a = 0.8f;

        // 设置尺寸
        marker->scale.x = 0.1;  // 线宽

        // 生成右侧车道标记
        double current_x = odom.pose.pose.position.x;
        double current_y = odom.pose.pose.position.y;
        double current_yaw = getYawFromQuaternion(odom.pose.pose.orientation);

        // 计算右侧车道线的位置
        double right_lane_offset = params_.lane_width / 2.0;  // 右侧车道线

        for (double d = 0; d <= 30.0; d += 1.0) {
            geometry_msgs::msg::Point point;
            point.x = current_x + d * cos(current_yaw)
                     - right_lane_offset * sin(current_yaw);
            point.y = current_y + d * sin(current_yaw)
                     + right_lane_offset * cos(current_yaw);
            point.z = 0.1;  // 稍微高于地面，避免z-fighting
            marker->points.push_back(point);
        }

        lane_marker_pub_->publish(std::move(marker));
    }


    // 工具函数：从四元数获取yaw角
    double getYawFromQuaternion(const geometry_msgs::msg::Quaternion& quat) {
        tf2::Quaternion tf_quat(quat.x, quat.y, quat.z, quat.w);
        double roll, pitch, yaw;
        tf2::Matrix3x3(tf_quat).getRPY(roll, pitch, yaw);
        return yaw;
    }

    // 工具函数：从yaw创建四元数
    geometry_msgs::msg::Quaternion createQuaternionFromYaw(double yaw) {
        tf2::Quaternion tf_quat;
        tf_quat.setRPY(0.0, 0.0, yaw);

        geometry_msgs::msg::Quaternion quat;
        quat.x = tf_quat.x();
        quat.y = tf_quat.y();
        quat.z = tf_quat.z();
        quat.w = tf_quat.w();

        return quat;
    }



};



// ================= main ===================
int main(int argc, char **argv)
{
    rclcpp::init(argc, argv);
    rclcpp::spin(std::make_shared<TraditionalLineNode>());
    // TraditionalLineDetector detector;
    // detector.DetectLines();
    rclcpp::shutdown();
    return 0;
}