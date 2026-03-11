//
// Created by will on 25-12-7.
//
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <nav_msgs/msg/path.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <cv_bridge/cv_bridge.h>
#include <cmath>
#include <mutex>
#include <opencv2/opencv.hpp>
#include <onnxruntime/onnxruntime_cxx_api.h>

using std::placeholders::_1;

constexpr char MODEL_PATH[] = "/home/will/ros2_study/models/lane_detection.onnx";

// 像素→车体坐标的简化标定（可根据 CARLA 相机参数调整）
constexpr double PIXEL_TO_FORWARD_M = 0.08;   // 每像素对应的前向距离 (m)
constexpr double FOCAL_LENGTH_PX = 640.0;     // 近似焦距

// Softmax 函数实现
std::vector<float> softmax(const float* data, size_t size) {
    std::vector<float> result(size);
    float max_val = *std::max_element(data, data + size);
    float sum = 0.0f;
    
    for (size_t i = 0; i < size; ++i) {
        result[i] = std::exp(data[i] - max_val);
        sum += result[i];
    }
    
    for (size_t i = 0; i < size; ++i) {
        result[i] /= sum;
    }
    
    return result;
}

class LaneCenterNode : public rclcpp::Node {
public:
    LaneCenterNode() : Node("lane_center_node"),
                        env_(ORT_LOGGING_LEVEL_WARNING, "CarlaLineCenter"),
                        session_options_(Ort::SessionOptions())  {
        LoadModel(MODEL_PATH);
        image_sub_ = this->create_subscription<sensor_msgs::msg::Image>(
            "/carla/ego_vehicle/rgb_front/image",
            5,
            std::bind(&LaneCenterNode::OnImageCallback, this, _1));

        odom_sub_ = this->create_subscription<nav_msgs::msg::Odometry>(
            "/carla/ego_vehicle/odometry",
            5,
            std::bind(&LaneCenterNode::OnOdomCallback, this, _1));

        path_pub_ = this->create_publisher<sensor_msgs::msg::Image>("/lane_struct", 10);
        ref_path_pub_ = this->create_publisher<nav_msgs::msg::Path>("/lane_centerline", 10);

        RCLCPP_INFO(this->get_logger(), "LaneCenterNode started.");
    }

private:
    rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr image_sub_;
    rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr odom_sub_;
    rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr path_pub_;
    rclcpp::Publisher<nav_msgs::msg::Path>::SharedPtr ref_path_pub_;
    // Odometry 与 ego pose
    std::mutex odom_mutex_;
    double ego_x_{0.0}, ego_y_{0.0}, ego_yaw_{0.0};
    std::string odom_frame_id_{"map"};
    bool odom_received_{false};
    // ONNX Runtime
    Ort::Env env_;
    Ort::Session session_{nullptr};
    Ort::SessionOptions session_options_;
    Ort::AllocatorWithDefaultOptions allocator_;
    // Tusimple数据集的row anchors（硬编码）
    std::vector<int> tusimple_row_anchor_ = {
        64,  68,  72,  76,  80,  84,  88,  92,  96, 100, 104, 108, 112,
        116, 120, 124, 128, 132, 136, 140, 144, 148, 152, 156, 160, 164,
        168, 172, 176, 180, 184, 188, 192, 196, 200, 204, 208, 212, 216,
        220, 224, 228, 232, 236, 240, 244, 248, 252, 256, 260, 264, 268,
        272, 276, 280, 284
    };

    void LoadModel(const std::string& model_path) {
        try {
            // 配置会话选项
            session_options_.SetIntraOpNumThreads(1);
            session_options_.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
            // 加载模型
            session_ = Ort::Session(env_, model_path.c_str(), session_options_);
            RCLCPP_INFO(this->get_logger(), "Model loaded successfully: %s", model_path.c_str());
        } catch (const Ort::Exception& e) {
            RCLCPP_ERROR(this->get_logger(), "Failed to load model: %s", e.what());
            rclcpp::shutdown();
        }
    }

    // 图像预处理
    std::pair<std::vector<float>, cv::Mat> PreprocessImage(const cv::Mat& img) {        
        // 调整大小到模型输入尺寸(800x288)
        cv::Mat img_resized;
        cv::resize(img, img_resized, cv::Size(800, 288));  // 宽度=800, 高度=288
        
        // 转换BGR到RGB
        cv::Mat img_rgb;
        cv::cvtColor(img_resized, img_rgb, cv::COLOR_BGR2RGB);
        
        // 转换为浮点数并归一化到[0,1]
        cv::Mat img_float;
        img_rgb.convertTo(img_float, CV_32FC3, 1.0 / 255.0);
        
        // 应用训练期间使用的归一化
        std::vector<float> mean = {0.485f, 0.456f, 0.406f};
        std::vector<float> std = {0.229f, 0.224f, 0.225f};
        
        std::vector<cv::Mat> channels(3);
        cv::split(img_float, channels);
        
        for (int i = 0; i < 3; ++i) {
            channels[i] = (channels[i] - mean[i]) / std[i];
        }
        
        // 合并通道
        cv::Mat img_normalized;
        cv::merge(channels, img_normalized);
        
        // 将图像数据转换为vector<float>，格式为(C, H, W)
        std::vector<float> input_tensor(1 * 3 * 288 * 800);
        float* tensor_ptr = input_tensor.data();
        
        for (int c = 0; c < 3; ++c) {
            float* channel_ptr = tensor_ptr + c * 288 * 800;
            for (int h = 0; h < 288; ++h) {
                for (int w = 0; w < 800; ++w) {
                    channel_ptr[h * 800 + w] = img_normalized.at<cv::Vec3f>(h, w)[c];
                }
            }
        }
        
        return {input_tensor, img};
    }

    // 后处理输出
    std::pair<std::vector<std::vector<float>>, float> postprocess_output(
    const std::vector<float>& model_output, 
    int cfg_griding_num, 
    int cls_num_per_lane, 
    int num_lanes) {
    
        // 重新排列输出数据
        // 输出形状应该是 (cfg_griding_num+1, cls_num_per_lane, num_lanes)
        int total_elements = (cfg_griding_num + 1) * cls_num_per_lane * num_lanes;
        
        if (model_output.size() != static_cast<size_t>(total_elements)) {
            throw std::runtime_error("Model output size mismatch");
        }
        
        // 重新排列为 [cfg_griding_num+1][cls_num_per_lane][num_lanes]
        std::vector<std::vector<std::vector<float>>> out_j(
            cfg_griding_num + 1,
            std::vector<std::vector<float>>(
                cls_num_per_lane,
                std::vector<float>(num_lanes, 0.0f)
            )
        );
        
        int idx = 0;
        for (int g = 0; g <= cfg_griding_num; ++g) {
            for (int c = 0; c < cls_num_per_lane; ++c) {
                for (int l = 0; l < num_lanes; ++l) {
                    out_j[g][c][l] = model_output[idx++];
                }
            }
        }
        
        // 反转cls维度（对应Python代码中的 out_j = out_j[:, ::-1, :]）
        for (int g = 0; g <= cfg_griding_num; ++g) {
            for (int c = 0; c < cls_num_per_lane / 2; ++c) {
                std::swap_ranges(
                    out_j[g][c].begin(),
                    out_j[g][c].end(),
                    out_j[g][cls_num_per_lane - 1 - c].begin()
                );
            }
        }
        
        // 创建输出矩阵，形状为 [cls_num_per_lane][num_lanes]
        std::vector<std::vector<float>> final_out(
            cls_num_per_lane,
            std::vector<float>(num_lanes, 0.0f)
        );
        
        // 对每个位置计算softmax和期望值
        for (int c = 0; c < cls_num_per_lane; ++c) {
            for (int l = 0; l < num_lanes; ++l) {
                // 提取当前列和通道的所有grid值（排除背景类）
                std::vector<float> grid_values(cfg_griding_num);
                for (int g = 0; g < cfg_griding_num; ++g) {
                    grid_values[g] = out_j[g][c][l];
                }
                
                // 计算softmax
                auto prob = softmax(grid_values.data(), cfg_griding_num);
                
                // 计算期望值（位置）
                float loc = 0.0f;
                for (int g = 0; g < cfg_griding_num; ++g) {
                    loc += prob[g] * (g + 1);  // idx从1开始
                }
                
                // 查找最大值索引
                float max_val = out_j[0][c][l];
                int max_idx = 0;
                for (int g = 1; g <= cfg_griding_num; ++g) {
                    if (out_j[g][c][l] > max_val) {
                        max_val = out_j[g][c][l];
                        max_idx = g;
                    }
                }
                
                // 如果最大值索引是背景类（cfg_griding_num），则位置设为0
                if (max_idx == cfg_griding_num) {
                    loc = 0.0f;
                }
                
                final_out[c][l] = loc;
            }
        }
        
        // 计算col_sample_w
        float col_sample_w = 800.0f / (cfg_griding_num - 1);
        
        return {final_out, col_sample_w};
    }

    void OnOdomCallback(const nav_msgs::msg::Odometry::SharedPtr msg) {
        std::lock_guard<std::mutex> lock(odom_mutex_);
        ego_x_ = msg->pose.pose.position.x;
        ego_y_ = msg->pose.pose.position.y;
        const auto& q = msg->pose.pose.orientation;
        ego_yaw_ = std::atan2(2.0 * (q.w * q.z + q.x * q.y),
                              1.0 - 2.0 * (q.y * q.y + q.z * q.z));
        odom_frame_id_ = msg->header.frame_id.empty() ? "map" : msg->header.frame_id;
        odom_received_ = true;
        RCLCPP_INFO(this->get_logger(), "Received odom ego_x: %f, ego_y: %f, ego_yaw: %f", ego_x_, ego_y_, ego_yaw_);
    }

    // 像素坐标 → 车体坐标系 (x前向, y右，与 CARLA map 一致)
    void PixelToVehicleLocal(int x_center, int y_pixel, int img_w, int img_h,
                            double& local_x, double& local_y) const {
        double forward = PIXEL_TO_FORWARD_M * static_cast<double>(img_h - y_pixel);
        // x_center > img_w/2 → 车道在图像右侧 → lateral 正（右）
        double lateral = (x_center - static_cast<double>(img_w / 2)) * forward / FOCAL_LENGTH_PX;
        local_x = forward;
        local_y = lateral;
    }

    // 车体坐标 → map 坐标（基于 ego pose）
    void VehicleToMap(double local_x, double local_y, double ego_x, double ego_y, double ego_yaw,
                     double& map_x, double& map_y) const {
        map_x = ego_x + std::cos(ego_yaw) * local_x - std::sin(ego_yaw) * local_y;
        map_y = ego_y + std::sin(ego_yaw) * local_x + std::cos(ego_yaw) * local_y;
    }

    void OnImageCallback(const sensor_msgs::msg::Image::SharedPtr msg) {
        // 转换OpenCV图像
        cv_bridge::CvImagePtr cv_ptr = cv_bridge::toCvCopy(
            msg, sensor_msgs::image_encodings::BGR8);
        // 预处理图像    
        auto [input_tensor, original_img]= PreprocessImage(cv_ptr->image);
        int img_w = 1280;
        int img_h = 720;
    
        // 准备输入tensor
        std::vector<const char*> input_names = {"input"};
        std::vector<const char*> output_names = {"output"};
    
        auto memory_info = Ort::MemoryInfo::CreateCpu(
            OrtAllocatorType::OrtArenaAllocator, 
            OrtMemType::OrtMemTypeDefault
        );
        
        std::vector<int64_t> input_dims = {1, 3, 288, 800};
        Ort::Value input_tensor_ort = Ort::Value::CreateTensor<float>(
            memory_info,
            input_tensor.data(),
            input_tensor.size(),
            input_dims.data(),
            input_dims.size()
        );
        
        // 运行推理
        auto output_tensors = session_.Run(
            Ort::RunOptions{nullptr},
            input_names.data(),
            &input_tensor_ort,
            1,
            output_names.data(),
            1
        );
    
        // 获取输出数据
        float* output_data = output_tensors[0].GetTensorMutableData<float>();
        auto output_shape = output_tensors[0].GetTensorTypeAndShapeInfo().GetShape();
    
        // 将输出转换为vector
        size_t output_size = 1;
        for (auto dim : output_shape) {
            output_size *= dim;
        }
        
        std::vector<float> model_output(output_data, output_data + output_size);
        
        // 后处理参数
        int cfg_griding_num = 100;  // 假设100个grid
        int cls_num_per_lane = 56;  // Tusimple数据集
        int num_lanes = 4;          // 假设4条车道线
    
        // 后处理
        auto [final_out, col_sample_w] = postprocess_output(
            model_output, cfg_griding_num, cls_num_per_lane, num_lanes
        );
    
   
    
        // 在原始图像上可视化结果
        cv::Mat vis_img = cv_ptr->image.clone();
        
        for (int lane_idx = 0; lane_idx < num_lanes; ++lane_idx) {
            std::vector<cv::Point> points_to_draw;
            
            // 检查当前车道线是否有足够的有效点
            int valid_points = 0;
            for (int row_idx = 0; row_idx < cls_num_per_lane; ++row_idx) {
                if (final_out[row_idx][lane_idx] > 0) {
                    valid_points++;
                }
            }
            
            if (valid_points > 2) {
                for (int row_idx = 0; row_idx < cls_num_per_lane; ++row_idx) {
                    float loc = final_out[row_idx][lane_idx];
                    if (loc > 0) {
                        // 计算x坐标
                        int x = static_cast<int>(loc * col_sample_w * img_w / 800.0f);
                        
                        // 计算y坐标
                        // 注意：tusimple_row_anchor的顺序与final_out的行顺序相反
                        int original_y = tusimple_row_anchor_[cls_num_per_lane - 1 - row_idx];
                        int y = static_cast<int>(original_y * img_h / 288.0f);
                        
                        // 确保坐标在图像范围内
                        if (x >= 0 && x < img_w && y >= 0 && y < img_h) {
                            points_to_draw.push_back(cv::Point(x, y));
                        }
                    }
                }
                
                // 按y坐标排序（从上到下）
                std::sort(points_to_draw.begin(), points_to_draw.end(),
                    [](const cv::Point& a, const cv::Point& b) {
                        return a.y < b.y;
                    });
                
                // 绘制点
                for (const auto& pt : points_to_draw) {
                    cv::circle(vis_img, pt, 5, cv::Scalar(0, 255, 0), -1);
                }
                
                // 绘制连接线
                for (size_t i = 0; i + 1 < points_to_draw.size(); ++i) {
                    cv::line(vis_img, points_to_draw[i], points_to_draw[i+1], 
                            cv::Scalar(0, 255, 0), 2);
                }
            }
        }

        // 生成参考线：自车车道中心 = Lane1(左边界) 与 Lane2(右边界) 的平均
        const int left_lane_idx = 1;   // 当前车道左边界
        const int right_lane_idx = 2;  // 当前车道右边界
        std::vector<cv::Point> ref_line_points;
        nav_msgs::msg::Path ref_path_msg;
        ref_path_msg.header = msg->header;

        double ego_x, ego_y, ego_yaw;
        std::string frame_id;
        {
            std::lock_guard<std::mutex> lock(odom_mutex_);
            ego_x = ego_x_;
            ego_y = ego_y_;
            ego_yaw = ego_yaw_;
            frame_id = odom_frame_id_;
        }
        ref_path_msg.header.frame_id = odom_received_ ? frame_id : "camera";

        for (int row_idx = 0; row_idx < cls_num_per_lane; ++row_idx) {
            float loc_left = final_out[row_idx][left_lane_idx];
            float loc_right = final_out[row_idx][right_lane_idx];
            if (loc_left > 0 && loc_right > 0) {
                int x_left = static_cast<int>(loc_left * col_sample_w * img_w / 800.0f);
                int x_right = static_cast<int>(loc_right * col_sample_w * img_w / 800.0f);
                int x_center = (x_left + x_right) / 2;
                int original_y = tusimple_row_anchor_[cls_num_per_lane - 1 - row_idx];
                int y = static_cast<int>(original_y * img_h / 288.0f);
                if (x_center >= 0 && x_center < img_w && y >= 0 && y < img_h) {
                    ref_line_points.push_back(cv::Point(x_center, y));

                    geometry_msgs::msg::PoseStamped pose;
                    pose.header = ref_path_msg.header;
                    if (odom_received_) {
                        double local_x, local_y, map_x, map_y;
                        PixelToVehicleLocal(x_center, y, img_w, img_h, local_x, local_y);
                        VehicleToMap(local_x, local_y, ego_x, ego_y, ego_yaw, map_x, map_y);
                        pose.pose.position.x = map_x;
                        pose.pose.position.y = map_y;
                        pose.pose.position.z = 0.0;
                    } else {
                        pose.pose.position.x = (x_center - img_w / 2.0) / img_w;
                        pose.pose.position.y = (img_h - y) / static_cast<double>(img_h);
                        pose.pose.position.z = 0.0;
                    }
                    pose.pose.orientation.w = 1.0;
                    ref_path_msg.poses.push_back(pose);
                }
            }
        }
        if (ref_line_points.size() > 2) {
            std::sort(ref_line_points.begin(), ref_line_points.end(),
                [](const cv::Point& a, const cv::Point& b) { return a.y < b.y; });
            for (size_t i = 0; i + 1 < ref_line_points.size(); ++i) {
                cv::line(vis_img, ref_line_points[i], ref_line_points[i + 1],
                        cv::Scalar(0, 0, 255), 3);  // 红色粗线表示参考线
            }
            ref_path_pub_->publish(ref_path_msg);
        }

         // 发布分割掩码
        auto mask_msg = cv_bridge::CvImage(
            msg->header, "bgr8", vis_img).toImageMsg();
        path_pub_->publish(*mask_msg);
        RCLCPP_INFO(this->get_logger(), "publish one lane image");
    }

};

int main(int argc, char **argv)
{
    rclcpp::init(argc, argv);
    rclcpp::spin(std::make_shared<LaneCenterNode>());
    rclcpp::shutdown();
}