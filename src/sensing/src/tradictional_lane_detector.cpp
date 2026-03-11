//
// Created by will on 25-12-6.
//

// src/traditional_detector.cpp
#include "traditional_lane_detector.hpp"
#include "opencv_utils.hpp"
#include <chrono>
#include <functional>
#include <rclcpp/rclcpp.hpp>

using namespace std::chrono_literals;

namespace lane_detection {

TraditionalLaneDetector::TraditionalLaneDetector(rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr result_pub)
    :result_pub_(result_pub){
    // 初始化参数
    InitializeParameters();
    auto logger = rclcpp::get_logger("my_custom_logger");

    RCLCPP_INFO(logger, "Traditional lane detector started");
}

void TraditionalLaneDetector::InitializeParameters() {
    params_.canny_low_threshold = 50;
    params_.canny_high_threshold = 150;
    params_.hough_threshold = 30;
    params_.min_line_length = 20;
    params_.max_line_gap = 20;
    params_.rho = 1.0;
    params_.theta = CV_PI/180.0;
    params_.slope_threshold = 0.5;
}

void TraditionalLaneDetector::OnImageCallback(const sensor_msgs::msg::Image::SharedPtr msg) {
    auto logger = rclcpp::get_logger("my_custom_logger");
    try {
        auto start_time = std::chrono::high_resolution_clock::now();

        // 转换ROS图像消息到OpenCV格式
        cv_ptr_ = cv_bridge::toCvCopy(msg, sensor_msgs::image_encodings::BGR8);

        // 处理图像
        cv::Mat result = ProcessImage(cv_ptr_->image);

        // 转换回ROS消息并发布
        auto result_msg = cv_bridge::CvImage(
            msg->header,
            sensor_msgs::image_encodings::BGR8,
            result
        ).toImageMsg();

        result_pub_->publish(*result_msg);

        auto end_time = std::chrono::high_resolution_clock::now();
        auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(
            end_time - start_time
        );

        // 可选的性能日志
        static int frame_count = 0;
        frame_count++;
        if (frame_count % 30 == 0){
            RCLCPP_DEBUG(logger,
                        "Processing time: %ld ms", duration.count());
        }

    } catch (const cv_bridge::Exception& e) {
        RCLCPP_ERROR(logger, "CV Bridge error: %s", e.what());
    } catch (const std::exception& e) {
        RCLCPP_ERROR(logger, "Processing error: %s", e.what());
    }
}

cv::Mat TraditionalLaneDetector::ProcessImage(const cv::Mat& input) {
    // 1. 转换为灰度图
    cv::Mat gray;
    cv::cvtColor(input, gray, cv::COLOR_BGR2GRAY);

    // 2. 高斯模糊
    cv::Mat blurred = OpenCVUtils::applyGaussianBlur(gray, cv::Size(5, 5));

    // 3. Canny边缘检测
    cv::Mat edges = OpenCVUtils::applyCanny(blurred,
                                          params_.canny_low_threshold,
                                          params_.canny_high_threshold);

    // 4. 定义ROI区域
    std::vector<cv::Point> roi_vertices = {
        cv::Point(input.cols * 0.1, input.rows),
        cv::Point(input.cols * 0.45, input.rows * 0.6),
        cv::Point(input.cols * 0.55, input.rows * 0.6),
        cv::Point(input.cols * 0.9, input.rows)
    };
    cv::Mat roi_edges = OpenCVUtils::createROIMask(edges, roi_vertices);

    // 5. 霍夫变换检测直线
    std::vector<cv::Vec4i> all_lines = OpenCVUtils::detectLinesHough(
        roi_edges,
        params_.rho,
        params_.theta,
        params_.hough_threshold,
        params_.min_line_length,
        params_.max_line_gap
    );

    // 6. 分离左右车道线
    auto [left_lines, right_lines] = SeparateLeftRightLines(all_lines);

    // 7. 拟合车道线
    std::vector<LaneLine> lanes = FitLaneLines(left_lines, right_lines, input.size());

    // 8. 绘制结果
    cv::Mat result = input.clone();
    if (!lanes.empty()) {
        result = OpenCVUtils::drawLaneLines(result, lanes, true);

        // 添加信息文本
        cv::putText(result,
                   "Traditional Method",
                   cv::Point(10, 30),
                   cv::FONT_HERSHEY_SIMPLEX,
                   1.0,
                   cv::Scalar(255, 255, 255),
                   2);
    }

    return result;
}

std::vector<cv::Vec4i> TraditionalLaneDetector::DetectLaneLines(const cv::Mat& edges) {
    std::vector<cv::Vec4i> lines;
    cv::HoughLinesP(edges, lines, params_.rho, params_.theta,
                   params_.hough_threshold, params_.min_line_length,
                   params_.max_line_gap);
    return lines;
}

std::pair<std::vector<cv::Vec4i>, std::vector<cv::Vec4i>>
TraditionalLaneDetector::SeparateLeftRightLines(const std::vector<cv::Vec4i>& lines) {
    return OpenCVUtils::separateLines(lines, params_.slope_threshold);
}

std::vector<lane_detection::LaneLine> TraditionalLaneDetector::FitLaneLines(
    const std::vector<cv::Vec4i>& left_lines,
    const std::vector<cv::Vec4i>& right_lines,
    const cv::Size& image_size) {
    (void)image_size;

    std::vector<LaneLine> lanes;

    // 处理左车道线
    if (!left_lines.empty()) {
        LaneLine left_lane;
        left_lane.color = cv::Scalar(0, 0, 255);  // 红色
        left_lane.thickness = 2;

        // 收集所有点
        std::vector<cv::Point> points;
        for (const auto& line : left_lines) {
            points.emplace_back(line[0], line[1]);
            points.emplace_back(line[2], line[3]);
        }

        // 拟合多项式（简化版）
        if (points.size() >= 2) {
            // 按y坐标排序
            std::sort(points.begin(), points.end(),
                     [](const cv::Point& a, const cv::Point& b) {
                         return a.y > b.y;  // 从上到下
                     });

            // 选择关键点
            int step = std::max(1, static_cast<int>(points.size() / 10));
            for (size_t i = 0; i < points.size(); i += step) {
                left_lane.points.push_back(points[i]);
            }
        }

        lanes.push_back(left_lane);
    }

    // 处理右车道线
    if (!right_lines.empty()) {
        LaneLine right_lane;
        right_lane.color = cv::Scalar(255, 0, 0);  // 蓝色
        right_lane.thickness = 2;

        std::vector<cv::Point> points;
        for (const auto& line : right_lines) {
            points.emplace_back(line[0], line[1]);
            points.emplace_back(line[2], line[3]);
        }

        if (points.size() >= 2) {
            std::sort(points.begin(), points.end(),
                     [](const cv::Point& a, const cv::Point& b) {
                         return a.y > b.y;
                     });

            int step = std::max(1, static_cast<int>(points.size() / 10));
            for (size_t i = 0; i < points.size(); i += step) {
                right_lane.points.push_back(points[i]);
            }
        }

        lanes.push_back(right_lane);
    }

    return lanes;
}

} // namespace lane_detection