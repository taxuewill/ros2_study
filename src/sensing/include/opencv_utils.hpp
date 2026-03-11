//
// Created by will on 25-12-6.
//

#ifndef OPENCV_UTILS_H
#define OPENCV_UTILS_H

#include <opencv2/opencv.hpp>
#include <vector>
#include <memory>

namespace lane_detection {

struct LaneLine {
  std::vector<cv::Point> points;
  cv::Scalar color;
   int thickness;
};

class OpenCVUtils {
public:
    OpenCVUtils() = default;
    ~OpenCVUtils() = default;

    // Canny边缘检测
    static cv::Mat applyCanny(const cv::Mat& input,
                             int lowThreshold = 50,
                             int highThreshold = 150,
                             int kernelSize = 3);

    // 高斯模糊
    static cv::Mat applyGaussianBlur(const cv::Mat& input,
                                    cv::Size kernelSize = cv::Size(5, 5),
                                    double sigma = 0);

    // 霍夫变换检测直线
    static std::vector<cv::Vec4i> detectLinesHough(const cv::Mat& edges,
                                                  double rho = 1,
                                                  double theta = CV_PI/180,
                                                  int threshold = 30,
                                                  int minLineLength = 20,
                                                  int maxLineGap = 20);

    // 区域掩码
    static cv::Mat createROIMask(const cv::Mat& input,
                                const std::vector<cv::Point>& vertices);

    // 绘制车道线
    static cv::Mat drawLaneLines(const cv::Mat& image,
                                const std::vector<LaneLine>& lanes,
                                bool fillArea = false);

    // 透视变换（鸟瞰图）
    static cv::Mat perspectiveTransform(const cv::Mat& image,
                                       const std::vector<cv::Point2f>& srcPoints,
                                       const std::vector<cv::Point2f>& dstPoints);

    // 颜色空间转换
    static cv::Mat convertColorSpace(const cv::Mat& image,
                                    const std::string& conversion);

    // 滑动窗口搜索车道线
    static std::vector<cv::Point> slidingWindowSearch(const cv::Mat& binary_warped,
                                                     int nwindows = 9,
                                                     int margin = 100,
                                                     int minpix = 50);

    // 计算车道曲率
    static double calculateCurvature(const std::vector<cv::Point>& lane_points,
                                    double ym_per_pix = 30.0/720,
                                    double xm_per_pix = 3.7/700);

    // 计算车辆偏移
    static double calculateOffset(const std::vector<cv::Point>& left_lane,
                                 const std::vector<cv::Point>& right_lane,
                                 int image_width,
                                 double xm_per_pix = 3.7/700);
    // 私有辅助函数
    static std::pair<std::vector<cv::Vec4i>, std::vector<cv::Vec4i>>
    separateLines(const std::vector<cv::Vec4i>& lines,
               double slope_threshold = 0.5);

private:


    static std::vector<cv::Point> fitPolynomial(const std::vector<cv::Point>& points,
                                               int order = 2);
};


}
#endif //OPENCV_UTILS_H
