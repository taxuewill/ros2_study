#include "traditional_line.hpp"
#include <iostream>

using namespace std;

constexpr char kImage1Path[] = "/home/will/Downloads/image_191_216468037.png";

constexpr char kDumpImage1Path[] = "/home/will/Downloads/dump_image_191_216468037.png";
constexpr char kDumpImage2Path[] = "/home/will/Downloads/result_image_191_216468037.png";


cv::Mat DataLoader::LoadImage(){
  cv::Mat image;
  image = cv::imread(kImage1Path);
  if(image.empty()){
    cout << "Failed to load image " << kImage1Path << endl;
  }
  return image;
}

void DataLoader::DumpToFile(std::string filename, const cv::Mat& image){
  bool success = cv::imwrite(filename, image);
  if (success) {
    std::cout << "Image saved successfully as output.png" << std::endl;
  } else {
    std::cerr << "Error: Failed to save image!" << std::endl;
  }
}

LaneDetectionResult TraditionalLineDetector::DetectLines(const cv::Mat& image){
  cout << "TraditionalLineDetector::DetectLines" << endl;
  LaneDetectionResult result;
  cv::Mat hsv, mask;
  //auto image = data_loader_.LoadImage();
  cv::Mat processed_image = image.clone();
  // 1. 转换为灰度图
  cv::Mat gray;
  cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);
  // 2. 高斯模糊减少噪声
  cv::Mat blurred;
  cv::GaussianBlur(gray, blurred, cv::Size(5, 5), 0);

  // 3. Canny边缘检测
  cv::Mat edges;
  cv::Canny(blurred, edges, 50, 150);
  // 4. 定义感兴趣区域（ROI）- 只关注图像下半部分
  int height = edges.rows;
  int width = edges.cols;
  mask = cv::Mat::zeros(edges.size(), CV_8UC1);

  // 创建梯形ROI，模拟透视变换的前向视图
  std::vector<cv::Point> roi_points = {
    cv::Point(width * 0, height),     // 左下
    cv::Point(width * 0.5, height * 0.4),
    cv::Point(width * 1 , height)      // 右下
  };
  cv::fillConvexPoly(mask, roi_points, cv::Scalar(255));
  cv::Mat roi_edges;
  cv::bitwise_and(edges, mask, roi_edges);

  // 5. 霍夫变换检测直线
  std::vector<cv::Vec4i> lines;
  cv::HoughLinesP(roi_edges, lines, 1, CV_PI/180, 50, 50, 10);

  // 6. 分类和过滤车道线
  std::vector<cv::Vec4i> left_lines, right_lines;

  for (const auto& line : lines) {
    double x1 = line[0], y1 = line[1];
    double x2 = line[2], y2 = line[3];

    // 计算斜率和角度
    double dx = x2 - x1;
    double dy = y2 - y1;

    if (abs(dx) < 0.001) continue;  // 避免除零

    double slope = dy / dx;
    double angle = atan2(dy, dx) * 180.0 / CV_PI;

    // 过滤接近水平的线
    if (abs(angle) < 10 || abs(angle) > 170) continue;

    // 根据位置和斜率分类
    double mid_x = (x1 + x2) / 2.0;

    // 右车道线应该在图像右侧，且斜率为正（从下往上看）
    if (mid_x > width * 0.5 && slope > 0) {
      right_lines.push_back(line);

      // 在图像上绘制右车道线（蓝色）
      cv::line(processed_image, cv::Point(x1, y1), cv::Point(x2, y2),
              cv::Scalar(255, 0, 0), 3);
    }
    // 左车道线（用于参考，但不是我们需要的）
    else if (mid_x < width * 0.5 && slope < 0) {
      left_lines.push_back(line);
      cv::line(processed_image, cv::Point(x1, y1), cv::Point(x2, y2),
              cv::Scalar(0, 255, 0), 2);
    }
  }

   // 7. 计算右侧车道线参数
   if (!right_lines.empty()) {
       // 计算平均斜率和中点
       double avg_slope = 0;
       double avg_intercept = 0;
       std::vector<double> bottom_x_values;  // 底部x坐标

       for (const auto& line : right_lines) {
            double x1 = line[0], y1 = line[1];
            double x2 = line[2], y2 = line[3];

            double slope = (y2 - y1) / (x2 - x1 + 0.0001);
            double intercept = y1 - slope * x1;

            avg_slope += slope;
            avg_intercept += intercept;

            // 找到线在图像底部的x坐标
            double bottom_y = height;
            double bottom_x = (bottom_y - intercept) / slope;
            bottom_x_values.push_back(bottom_x);
       }

       avg_slope /= right_lines.size();
       avg_intercept /= right_lines.size();

       // 计算底部x坐标的中位数
       std::sort(bottom_x_values.begin(), bottom_x_values.end());
       double median_bottom_x = bottom_x_values[bottom_x_values.size() / 2];

       // 计算车道中心在图像底部的x坐标（假设右车道线到车道中心有固定距离）
       // 这里需要根据相机内参和实际车道宽度进行转换
       // 简化：假设右车道线到车道中心的像素距离为车道宽度的1/2
       // 8. 计算横向偏移（像素）
       double right_lane_bottom_x = median_bottom_x;
       double lane_center_bottom_x = right_lane_bottom_x - 3.5 / 2.0 * 0.01;

       // 9. 计算与图像中心的偏移（像素）
       double image_center_x = width / 2.0;
       result.lateral_offset_pixels = lane_center_bottom_x - image_center_x;

       // 转换为米
       result.lateral_offset_meters = result.lateral_offset_pixels * 0.01;


       // 10. 计算车道曲率
       result.detected = true;

       // 在图像上绘制车道中心（红色）
       double lane_center_top_y = height * 0.4;
       double lane_center_top_x = (lane_center_top_y - avg_intercept) / avg_slope;

       cv::line(processed_image,
       cv::Point(lane_center_bottom_x, height),
       cv::Point(lane_center_top_x, lane_center_top_y),
                    cv::Scalar(0, 0, 255), 3);

       // 绘制图像中心线（白色）
       cv::line(processed_image,
                    cv::Point(image_center_x, height),
                    cv::Point(image_center_x, height * 0.4),
                    cv::Scalar(255, 255, 255), 2);

       // 添加文本信息
       std::string offset_text = "Lateral Offset: " +
                                     std::to_string(20) + " m";
       cv::putText(processed_image, offset_text, cv::Point(10, 30),
                       cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(255, 255, 255), 2);
   } else {
       result.detected = false;
       cv::putText(processed_image, "No lane detected", cv::Point(10, 30),
                       cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(0, 0, 255), 2);
   }
   result.processed_image = processed_image;
   return result;
  //data_loader_.DumpToFile(kDumpImage1Path, roi_edges);
  //data_loader_.DumpToFile(kDumpImage2Path, processed_image);
}