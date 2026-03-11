//
// Created by will on 25-12-7.
//

#ifndef CONTROLLER_HPP
#define CONTROLLER_HPP

#include <vector>
#include <cmath>
#include <opencv2/opencv.hpp>

class DataLoader{
public:
  DataLoader()=default;
  cv::Mat LoadImage();
  void DumpToFile(std::string filename, const cv::Mat& image);
};

// 车道检测结果结构体
struct LaneDetectionResult {
  bool detected = false;
  double lateral_offset_pixels = 0.0;
  double lateral_offset_meters = 0.0;
  double lane_curvature = 0.0;
  cv::Mat processed_image;
};

class TraditionalLineDetector{
public:
  TraditionalLineDetector()=default;
  LaneDetectionResult DetectLines(const cv::Mat& image);

private:
  DataLoader data_loader_;
};

#endif //CONTROLLER_HPP
