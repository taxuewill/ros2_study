//
// Created by will on 25-12-6.
//

#ifndef TRADITIONAL_LANE_DETECTOR_HPP
#define TRADITIONAL_LANE_DETECTOR_HPP

#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <cv_bridge/cv_bridge.h>
#include <opencv2/opencv.hpp>
#include <memory>
#include <string>
#include "opencv_utils.hpp"


namespace lane_detection {


class TraditionalLaneDetector{

public:
  TraditionalLaneDetector(rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr result_pub);
  ~TraditionalLaneDetector() = default;

  // 初始化参数
  void InitializeParameters();

  // 回调函数
  void OnImageCallback(const sensor_msgs::msg::Image::SharedPtr msg);

private:
  // OpenCV相关
  cv_bridge::CvImagePtr cv_ptr_;
  // 参数
  struct Parameters {
    int canny_low_threshold = 50;
    int canny_high_threshold = 150;
    int hough_threshold = 30;
    int min_line_length = 20;
    int max_line_gap = 20;
    double rho = 1.0;
    double theta = CV_PI / 180.0;
    double slope_threshold = 0.5;
  } params_;



  // 处理函数
  cv::Mat ProcessImage(const cv::Mat& input);

  // 检测车道线
  std::vector<cv::Vec4i> DetectLaneLines(const cv::Mat& edges);

  // 分离左右车道线
  std::pair<std::vector<cv::Vec4i>, std::vector<cv::Vec4i>>
  SeparateLeftRightLines(const std::vector<cv::Vec4i>& lines);

  // 拟合车道线
  std::vector<LaneLine> FitLaneLines(const std::vector<cv::Vec4i>& left_lines,
                                    const std::vector<cv::Vec4i>& right_lines,
                                    const cv::Size& image_size);

  rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr result_pub_;

};

} // namespace lane_detection

#endif //TRADITIONAL_LANE_DETECTOR_HPP
