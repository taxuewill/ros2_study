//
// Created by will on 25-12-5.
//

#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <vision_msgs/msg/detection2_d_array.hpp>
#include <cv_bridge/cv_bridge.h>
#include <opencv2/opencv.hpp>
#include <opencv2/core.hpp>
#include <onnxruntime/onnxruntime_cxx_api.h>
#include <memory>
#include <vector>
#include <chrono>

#include "traditional_lane_detector.hpp"

using namespace std::chrono_literals;

class SegmentationNode : public rclcpp::Node {
private:
    // ONNX Runtime
    Ort::Env env_;
    Ort::Session session_{nullptr};
    Ort::SessionOptions session_options_;
    Ort::AllocatorWithDefaultOptions allocator_;

    // ROS
    rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr image_sub_;
    rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr segmentation_pub_;
    rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr overlay_pub_;

    // 模型参数
    const int input_width_ = 512;
    const int input_height_ = 512;
    const int num_classes_ = 19;  // Cityscapes类别数

    // 颜色映射（Cityscapes类别）
    std::vector<cv::Vec3b> color_map_;
    rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr result_pub_;
    std::shared_ptr<lane_detection::TraditionalLaneDetector> lane_detector_;

public:
    SegmentationNode() : Node("segmentation_node"),
                        env_(ORT_LOGGING_LEVEL_WARNING, "CarlaSegmentation"),
                        session_options_(Ort::SessionOptions()) {

        // 初始化颜色映射
        initializeColorMap();

        // 加载ONNX模型
        loadModel("/home/will/Downloads/deeplab-mobilenetv2.onnx");

        // 创建订阅和发布
        image_sub_ = this->create_subscription<sensor_msgs::msg::Image>(
            "/carla/ego_vehicle/camera/rgb/front/image_color", 10,
            std::bind(&SegmentationNode::imageCallback, this, std::placeholders::_1));

        segmentation_pub_ = this->create_publisher<sensor_msgs::msg::Image>(
            "/segmentation/mask", 10);

        overlay_pub_ = this->create_publisher<sensor_msgs::msg::Image>(
            "/segmentation/overlay", 10);
        // 创建发布者
        result_pub_ = this->create_publisher<sensor_msgs::msg::Image>(
            "/lane_detection/traditional_result",
            10
        );
        lane_detector_ = std::make_shared<lane_detection::TraditionalLaneDetector>(result_pub_);
        RCLCPP_INFO(this->get_logger(), "Segmentation node started");
    }

    void initializeColorMap() {
        // Cityscapes颜色映射
        color_map_ = {
            cv::Vec3b(128, 64, 128),   // road
            cv::Vec3b(244, 35, 232),   // sidewalk
            cv::Vec3b(70, 70, 70),     // building
            cv::Vec3b(102, 102, 156),  // wall
            cv::Vec3b(190, 153, 153),  // fence
            cv::Vec3b(153, 153, 153),  // pole
            cv::Vec3b(250, 170, 30),   // traffic light
            cv::Vec3b(220, 220, 0),    // traffic sign
            cv::Vec3b(107, 142, 35),   // vegetation
            cv::Vec3b(152, 251, 152),  // terrain
            cv::Vec3b(70, 130, 180),   // sky
            cv::Vec3b(220, 20, 60),    // person
            cv::Vec3b(255, 0, 0),      // rider
            cv::Vec3b(0, 0, 142),      // car
            cv::Vec3b(0, 0, 70),       // truck
            cv::Vec3b(0, 60, 100),     // bus
            cv::Vec3b(0, 80, 100),     // train
            cv::Vec3b(0, 0, 230),      // motorcycle
            cv::Vec3b(119, 11, 32)     // bicycle
        };
    }

    void loadModel(const std::string& model_path) {
        try {
            // 配置会话选项
            session_options_.SetIntraOpNumThreads(1);
            session_options_.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);

            // 加载模型
            session_ = Ort::Session(env_, model_path.c_str(), session_options_);

            // 打印模型信息
            printModelInfo();

            RCLCPP_INFO(this->get_logger(), "Model loaded successfully: %s", model_path.c_str());

        } catch (const Ort::Exception& e) {
            RCLCPP_ERROR(this->get_logger(), "Failed to load model: %s", e.what());
            rclcpp::shutdown();
        }
    }

    void printModelInfo() {
        // 获取输入信息
        size_t num_input_nodes = session_.GetInputCount();
        RCLCPP_INFO(this->get_logger(), "num_input_nodes: %ld", num_input_nodes);
        Ort::AllocatedStringPtr input_name = session_.GetInputNameAllocated(0, allocator_);
        Ort::TypeInfo input_type_info = session_.GetInputTypeInfo(0);
        auto input_tensor_info = input_type_info.GetTensorTypeAndShapeInfo();
        std::vector<int64_t> input_dims = input_tensor_info.GetShape();

        RCLCPP_INFO(this->get_logger(), "Input node name: %s", input_name.get());
        RCLCPP_INFO(this->get_logger(), "Input dimensions: %ld x %ld x %ld x %ld",
                   input_dims[0], input_dims[1], input_dims[2], input_dims[3]);

        // 获取输出信息
        size_t num_output_nodes = session_.GetOutputCount();
        RCLCPP_INFO(this->get_logger(), "num_output_nodes: %ld", num_output_nodes);
        Ort::AllocatedStringPtr output_name = session_.GetOutputNameAllocated(0, allocator_);
        Ort::TypeInfo output_type_info = session_.GetOutputTypeInfo(0);
        auto output_tensor_info = output_type_info.GetTensorTypeAndShapeInfo();
        std::vector<int64_t> output_dims = output_tensor_info.GetShape();

        RCLCPP_INFO(this->get_logger(), "Output node name: %s", output_name.get());
        RCLCPP_INFO(this->get_logger(), "Output dimensions: %ld x %ld x %ld",
                   output_dims[0], output_dims[1], output_dims[2]);
    }

    void imageCallback(const sensor_msgs::msg::Image::SharedPtr msg) {
        lane_detector_->OnImageCallback(msg);
        return;
        auto start_time = std::chrono::high_resolution_clock::now();

        try {
            // 转换OpenCV图像
            cv_bridge::CvImagePtr cv_ptr = cv_bridge::toCvCopy(
                msg, sensor_msgs::image_encodings::BGR8);

            // 预处理
            cv::Mat preprocessed = preprocessImage(cv_ptr->image);

            // 推理
            cv::Mat segmentation_mask = runInference(preprocessed);

            // 后处理
            cv::Mat colored_mask = colorizeMask(segmentation_mask);
            cv::Mat overlay = createOverlay(cv_ptr->image, colored_mask);

            // 发布结果
            publishResults(colored_mask, overlay, msg->header);

            // 计算FPS
            auto end_time = std::chrono::high_resolution_clock::now();
            auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(
                end_time - start_time);
            float fps = 1000.0 / duration.count();

            RCLCPP_INFO(this->get_logger(), "Processing time: %.2ld ms, FPS: %.1f",
                       duration.count(), fps);

        } catch (cv_bridge::Exception& e) {
            RCLCPP_ERROR(this->get_logger(), "cv_bridge exception: %s", e.what());
        } catch (const Ort::Exception& e) {
            RCLCPP_ERROR(this->get_logger(), "ONNX Runtime exception: %s", e.what());
        }
    }

    cv::Mat preprocessImage(const cv::Mat& image) {
        cv::Mat processed;

        // 1. 调整大小
        cv::resize(image, processed, cv::Size(input_width_, input_height_));

        // 2. 转换为浮点数并归一化 [0, 1]
        processed.convertTo(processed, CV_32FC3, 1.0 / 255.0);

        // 3. 标准化 (ImageNet stats)
        cv::Mat channels[3];
        cv::split(processed, channels);
        channels[0] = (channels[0] - 0.485) / 0.229;  // B
        channels[1] = (channels[1] - 0.456) / 0.224;  // G
        channels[2] = (channels[2] - 0.406) / 0.225;  // R
        cv::merge(channels, 3, processed);

        // 4. 转换维度顺序: HWC -> CHW
        cv::dnn::blobFromImage(processed, processed, 1.0, cv::Size(), cv::Scalar(), true, false);

        return processed;
    }

    cv::Mat runInference(const cv::Mat& preprocessed_image) {
        // 准备输入张量, batch size is 1, channel is 3.
        std::vector<int64_t> input_shape = {1, 3, input_height_, input_width_};
        size_t input_tensor_size = 3 * input_height_ * input_width_;

        std::vector<float> input_tensor_values(input_tensor_size);
        memcpy(input_tensor_values.data(), preprocessed_image.data,
               input_tensor_size * sizeof(float));

        Ort::MemoryInfo memory_info = Ort::MemoryInfo::CreateCpu(
            OrtArenaAllocator, OrtMemTypeDefault);

        Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
            memory_info, input_tensor_values.data(), input_tensor_size,
            input_shape.data(), input_shape.size());

        // 运行推理
        Ort::AllocatedStringPtr input_name = session_.GetInputNameAllocated(0, allocator_);
        Ort::AllocatedStringPtr output_name = session_.GetOutputNameAllocated(0, allocator_);

        const char* input_names[] = {input_name.get()};
        const char* output_names[] = {output_name.get()};

        auto output_tensors = session_.Run(
            Ort::RunOptions{nullptr},
            input_names, &input_tensor, 1,
            output_names, 1);

        // 获取输出
        float* output_data = output_tensors[0].GetTensorMutableData<float>();
        auto output_shape = output_tensors[0].GetTensorTypeAndShapeInfo().GetShape();

        // 创建分割掩码
        cv::Mat segmentation_mask(output_shape[2], output_shape[3], CV_8UC1);

        // 为每个像素选择最大概率的类别
        for (int h = 0; h < output_shape[2]; h++) {
            for (int w = 0; w < output_shape[3]; w++) {
                int max_class = 0;
                float max_prob = -std::numeric_limits<float>::max();

                for (int c = 0; c < output_shape[1]; c++) {
                    int idx = c * output_shape[2] * output_shape[3] +
                              h * output_shape[3] + w;
                    float prob = output_data[idx];

                    if (prob > max_prob) {
                        max_prob = prob;
                        max_class = c;
                    }
                }

                segmentation_mask.at<uchar>(h, w) = static_cast<uchar>(max_class);
            }
        }

        return segmentation_mask;
    }

    cv::Mat colorizeMask(const cv::Mat& mask) {
        cv::Mat colored(mask.rows, mask.cols, CV_8UC3, cv::Scalar(0, 0, 0));

        for (int i = 0; i < mask.rows; i++) {
            for (int j = 0; j < mask.cols; j++) {
                uchar class_id = mask.at<uchar>(i, j);
                if (class_id < color_map_.size()) {
                    colored.at<cv::Vec3b>(i, j) = color_map_[class_id];
                }
            }
        }

        return colored;
    }

    cv::Mat createOverlay(const cv::Mat& original, const cv::Mat& colored_mask) {
        cv::Mat overlay;
        cv::Mat resized_mask;

        // 将掩码调整回原始尺寸
        cv::resize(colored_mask, resized_mask, original.size());

        // 创建叠加图像
        cv::addWeighted(original, 0.7, resized_mask, 0.3, 0, overlay);

        // 添加类别图例
        addLegend(overlay);

        return overlay;
    }

    void addLegend(cv::Mat& image) {
        // 添加图例
        const std::vector<std::string> class_names = {
            "road", "sidewalk", "building", "wall", "fence",
            "pole", "traffic light", "traffic sign", "vegetation", "terrain",
            "sky", "person", "rider", "car", "truck",
            "bus", "train", "motorcycle", "bicycle"
        };

        int start_y = 20;
        int box_size = 20;
        // int text_offset = 30;

        for (size_t i = 0; i < std::min(color_map_.size(), class_names.size()); i++) {
            // 绘制颜色框
            cv::rectangle(image,
                         cv::Point(20, start_y + i * 25),
                         cv::Point(20 + box_size, start_y + i * 25 + box_size),
                         cv::Scalar(color_map_[i][0], color_map_[i][1], color_map_[i][2]),
                         -1);

            // 添加文本
            cv::putText(image, class_names[i],
                       cv::Point(20 + box_size + 5, start_y + i * 25 + box_size - 5),
                       cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(255, 255, 255), 1);
        }
    }

    void publishResults(const cv::Mat& mask, const cv::Mat& overlay,
                       const std_msgs::msg::Header& header) {
        // 发布分割掩码
        auto mask_msg = cv_bridge::CvImage(
            header, "bgr8", mask).toImageMsg();
        segmentation_pub_->publish(*mask_msg);

        // 发布叠加图像
        auto overlay_msg = cv_bridge::CvImage(
            header, "bgr8", overlay).toImageMsg();
        overlay_pub_->publish(*overlay_msg);
    }
};

int main(int argc, char** argv) {
    rclcpp::init(argc, argv);
    auto node = std::make_shared<SegmentationNode>();
    rclcpp::spin(node);
    rclcpp::shutdown();
    return 0;
}