//
// Created by will on 25-12-6.
//
// src/opencv_utils.cpp
#include "opencv_utils.hpp"
#include <algorithm>
#include <cmath>

namespace lane_detection {

cv::Mat OpenCVUtils::applyCanny(const cv::Mat& input,
                               int lowThreshold,
                               int highThreshold,
                               int kernelSize) {
    cv::Mat gray, blurred, edges;

    // 转换为灰度图
    if (input.channels() == 3) {
        cv::cvtColor(input, gray, cv::COLOR_BGR2GRAY);
    } else {
        gray = input.clone();
    }

    // 应用高斯模糊
    blurred = applyGaussianBlur(gray, cv::Size(kernelSize, kernelSize));

    // Canny边缘检测
    cv::Canny(blurred, edges, lowThreshold, highThreshold);

    return edges;
}

cv::Mat OpenCVUtils::applyGaussianBlur(const cv::Mat& input,
                                      cv::Size kernelSize,
                                      double sigma) {
    cv::Mat blurred;
    cv::GaussianBlur(input, blurred, kernelSize, sigma);
    return blurred;
}

std::vector<cv::Vec4i> OpenCVUtils::detectLinesHough(const cv::Mat& edges,
                                                    double rho,
                                                    double theta,
                                                    int threshold,
                                                    int minLineLength,
                                                    int maxLineGap) {
    std::vector<cv::Vec4i> lines;
    cv::HoughLinesP(edges, lines, rho, theta, threshold,
                    minLineLength, maxLineGap);
    return lines;
}

cv::Mat OpenCVUtils::createROIMask(const cv::Mat& input,
                                  const std::vector<cv::Point>& vertices) {
    cv::Mat mask = cv::Mat::zeros(input.size(), input.type());
    std::vector<std::vector<cv::Point>> poly_vertices = {vertices};
    cv::fillPoly(mask, poly_vertices, cv::Scalar(255));
    cv::Mat result;
    cv::bitwise_and(input, mask, result);
    return result;
}

cv::Mat OpenCVUtils::drawLaneLines(const cv::Mat& image,
                                  const std::vector<LaneLine>& lanes,
                                  bool fillArea) {
    cv::Mat result = image.clone();

    if (lanes.size() >= 2 && fillArea) {
        std::vector<cv::Point> polygon_points;

        // 添加左车道线点（逆序）
        for (auto it = lanes[0].points.rbegin(); it != lanes[0].points.rend(); ++it) {
            polygon_points.push_back(*it);
        }

        // 添加右车道线点
        for (const auto& point : lanes[1].points) {
            polygon_points.push_back(point);
        }

        // 绘制填充区域
        std::vector<std::vector<cv::Point>> polygons = {polygon_points};
        cv::Mat overlay = result.clone();
        cv::fillPoly(overlay, polygons, cv::Scalar(0, 255, 0));
        cv::addWeighted(overlay, 0.3, result, 0.7, 0, result);
    }

    // 绘制车道线
    for (const auto& lane : lanes) {
        if (lane.points.size() < 2) continue;

        // 绘制连线
        for (size_t i = 0; i < lane.points.size() - 1; ++i) {
            cv::line(result, lane.points[i], lane.points[i+1],
                    lane.color, lane.thickness, cv::LINE_AA);
        }

        // 绘制点
        for (const auto& point : lane.points) {
            cv::circle(result, point, 3, lane.color, -1);
        }
    }

    return result;
}

std::pair<std::vector<cv::Vec4i>, std::vector<cv::Vec4i>>
OpenCVUtils::separateLines(const std::vector<cv::Vec4i>& lines,
                          double slope_threshold) {
    std::vector<cv::Vec4i> left_lines, right_lines;

    for (const auto& line : lines) {
        int x1 = line[0], y1 = line[1], x2 = line[2], y2 = line[3];

        // 避免除以零
        if (x2 == x1) continue;

        double slope = static_cast<double>(y2 - y1) / (x2 - x1);

        if (std::abs(slope) < slope_threshold) continue;

        if (slope < 0) {
            left_lines.push_back(line);
        } else {
            right_lines.push_back(line);
        }
    }

    return {left_lines, right_lines};
}

std::vector<cv::Point> OpenCVUtils::fitPolynomial(const std::vector<cv::Point>& points,
                                                 int order) {
    (void)order;
    if (points.size() < 2) return {};

    std::vector<double> x_vals, y_vals;
    for (const auto& point : points) {
        x_vals.push_back(point.x);
        y_vals.push_back(point.y);
    }

    // 这里实现多项式拟合
    // 简化版本：返回原始点
    return points;
}

std::vector<cv::Point> OpenCVUtils::slidingWindowSearch(const cv::Mat& binary_warped,
                                                       int nwindows,
                                                       int margin,
                                                       int minpix) {
    std::vector<cv::Point> lane_points;

    // 计算直方图
    cv::Mat histogram;
    cv::reduce(binary_warped(cv::Rect(0, binary_warped.rows/2,
                                     binary_warped.cols, binary_warped.rows/2)),
              histogram, 0, cv::REDUCE_SUM, CV_32S);

    // 找到峰值
    cv::Point max_loc;
    cv::minMaxLoc(histogram, nullptr, nullptr, nullptr, &max_loc);

    int current_x = max_loc.x;
    int window_height = binary_warped.rows / nwindows;

    std::vector<int> lane_indices;

    for (int window = 0; window < nwindows; ++window) {
        int win_y_low = binary_warped.rows - (window + 1) * window_height;
        int win_y_high = binary_warped.rows - window * window_height;
        int win_x_low = current_x - margin;
        int win_x_high = current_x + margin;

        // 确保窗口在图像范围内
        win_x_low = std::max(0, win_x_low);
        win_x_high = std::min(binary_warped.cols - 1, win_x_high);

        // 提取窗口内的非零像素
        cv::Mat window_mask = binary_warped(cv::Rect(win_x_low, win_y_low,
                                                    win_x_high - win_x_low,
                                                    win_y_high - win_y_low));

        cv::Mat non_zero;
        cv::findNonZero(window_mask, non_zero);

        if (non_zero.total() > static_cast<std::size_t>(minpix)) {
            cv::Scalar mean = cv::mean(non_zero);
            current_x = static_cast<int>(mean[0]) + win_x_low;

            // 添加车道点
            lane_points.push_back(cv::Point(current_x, (win_y_low + win_y_high) / 2));
        }
    }

    return lane_points;
}

} // namespace lane_detection