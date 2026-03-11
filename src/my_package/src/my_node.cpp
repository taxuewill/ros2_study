#include <cstdio>

#include <memory>

#include "rclcpp/rclcpp.hpp"
#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/msg/camera_info.hpp>
#include <cv_bridge/cv_bridge.h>
#include <opencv2/opencv.hpp>
#include <message_filters/subscriber.h>
#include <message_filters/sync_policies/approximate_time.h>
#include <message_filters/synchronizer.h>
#include "std_msgs/msg/string.hpp"
#include "carla_msgs/msg/carla_status.hpp"

using std::placeholders::_1;
using namespace std::chrono_literals;

class MinimalSubscriber : public rclcpp::Node
{
public:
  MinimalSubscriber()
  : Node("minimal_subscriber")
  {
    // subscription_ = this->create_subscription<std_msgs::msg::String>(
    // "topic", 10, std::bind(&MinimalSubscriber::topic_callback, this, _1));

    // subscription2_ = this->create_subscription<carla_msgs::msg::CarlaStatus>(
    //  "/carla/status", 10, std::bind(&MinimalSubscriber::topic_callback2, this, _1));
    // 订阅相机图像和相机信息
    image_sub_ = this->create_subscription<sensor_msgs::msg::Image>(
        "/carla/ego_vehicle/rgb_front/image", 10,
        std::bind(&MinimalSubscriber::imageCallback, this, std::placeholders::_1));

    info_sub_ = this->create_subscription<sensor_msgs::msg::CameraInfo>(
        "/carla/ego_vehicle/rgb_front/camera_info", 10,
        std::bind(&MinimalSubscriber::cameraInfoCallback, this, std::placeholders::_1));
  }

public:
  void imageCallback(const sensor_msgs::msg::Image::SharedPtr msg) {
    // 获取相机信息（通过frame_id关联）
    std::string camera_id = msg->header.frame_id;

    if (camera_info_map_.find(camera_id) != camera_info_map_.end()) {
      auto camera_info = camera_info_map_[camera_id];

      // 检查时间戳是否接近（可选）
      double time_diff = fabs((rclcpp::Time(msg->header.stamp) -
                             rclcpp::Time(camera_info->header.stamp)).seconds());
      if (time_diff < 0.1) { // 100ms容差
        processImageWithInfo(msg, camera_info);
      }
    }
  }

  void cameraInfoCallback(const sensor_msgs::msg::CameraInfo::SharedPtr msg) {
    // 存储相机信息，按frame_id索引
    camera_info_map_[msg->header.frame_id] = msg;

    // 打印相机参数
    RCLCPP_INFO(this->get_logger(), "Camera %s - fx: %.2f, fy: %.2f",
             msg->header.frame_id.c_str(),
             msg->k[0], msg->k[4]);
  }
  void processImageWithInfo(const sensor_msgs::msg::Image::SharedPtr image_msg,
                              const sensor_msgs::msg::CameraInfo::SharedPtr info_msg) {
    try {
      // 转换为OpenCV格式
      cv_bridge::CvImagePtr cv_ptr = cv_bridge::toCvCopy(
          image_msg,
          sensor_msgs::image_encodings::BGR8
      );

      cv::Mat image = cv_ptr->image;

      // 使用相机内参进行图像处理
      cv::Mat camera_matrix = cv::Mat(3, 3, CV_64F);
      for (int i = 0; i < 9; i++) {
        camera_matrix.at<double>(i/3, i%3) = info_msg->k[i];
      }

      // 去畸变处理
      cv::Mat dist_coeffs = cv::Mat(1, 5, CV_64F);
      for (int i = 0; i < 5; i++) {
        dist_coeffs.at<double>(0, i) = info_msg->d[i];
      }

      cv::Mat undistorted_image;
      cv::undistort(image, undistorted_image, camera_matrix, dist_coeffs);

      // 显示图像
      // cv::imshow("Undistorted Image", undistorted_image);
      // cv::waitKey(1);
      // 保存图像
      std::string filename = "/home/will/Downloads/image_" + std::to_string(image_msg->header.stamp.sec) +
                             "_" + std::to_string(image_msg->header.stamp.nanosec) + ".png";
      cv::imwrite(filename,cv_ptr->image);
      RCLCPP_INFO(this->get_logger(), "Saved image: %s", filename.c_str());

    } catch (cv_bridge::Exception& e) {
      RCLCPP_ERROR(this->get_logger(), "cv_bridge exception: %s", e.what());
    }

  }

private:
  void topic_callback(const std_msgs::msg::String & msg) const
  {
    RCLCPP_INFO(this->get_logger(), "I heard: '%s'", msg.data.c_str());
  }

  void topic_callback2(const carla_msgs::msg::CarlaStatus& msg) const
  {
    (void)msg;
    RCLCPP_INFO(this->get_logger(), "I heard carla status : '%li', runing_mode: '%i'", msg.frame, msg.synchronous_mode);
  }
  rclcpp::Subscription<std_msgs::msg::String>::SharedPtr subscription_;
  rclcpp::Subscription<carla_msgs::msg::CarlaStatus>::SharedPtr subscription2_;
  // 存储最新的相机信息
  std::map<std::string, sensor_msgs::msg::CameraInfo::SharedPtr> camera_info_map_;

  // 订阅器
  rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr image_sub_;
  rclcpp::Subscription<sensor_msgs::msg::CameraInfo>::SharedPtr info_sub_;
};

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<MinimalSubscriber>());
  rclcpp::shutdown();
  return 0;
}
