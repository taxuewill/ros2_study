cmake_minimum_required(VERSION 3.8)
project(sensing)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

# find dependencies
find_package(ament_cmake REQUIRED)
# uncomment the following section in order to fill in
# further dependencies manually.
# find_package(<dependency> REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(cv_bridge REQUIRED)
find_package(OpenCV REQUIRED)
find_package(vision_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(carla_msgs REQUIRED)
find_package(tf2 REQUIRED)
find_package(visualization_msgs REQUIRED)
find_package(tf2_geometry_msgs REQUIRED)

find_package(onnxruntime REQUIRED)

include_directories(
        include
        ${ONNXRuntime_INCLUDE_DIRS}
)

message(STATUS "onnxruntime_LIBRARIES = ${ONNXRuntime_LIBRARIES}")

# 添加可执行文件
add_executable(segmentation_node
        src/segmentation_node.cpp
        src/opencv_utils.cpp
        src/tradictional_lane_detector.cpp
)



#target_link_libraries(segmentation_node
#        "/usr/local/lib/libonnxruntime.so.1.20.1")
target_link_libraries(segmentation_node
        onnxruntime::onnxruntime)



ament_target_dependencies(segmentation_node
        rclcpp
        std_msgs
        sensor_msgs
        cv_bridge
        OpenCV
        vision_msgs)
target_include_directories(segmentation_node PRIVATE
        ${OpenCV_INCLUDE_DIRS}
#        ${torch_INCLUDE_DIRS}
        ${onnxruntime_INCLUDE_DIRS}
)


add_executable(lane_centerline_pub src/lane_center_node.cpp)

target_link_libraries(lane_centerline_pub onnxruntime::onnxruntime)

ament_target_dependencies(lane_centerline_pub
        rclcpp
        nav_msgs
        sensor_msgs
        geometry_msgs
        OpenCV
        cv_bridge
)

add_executable(traditional_line_node
        src/traditional_line.cpp
        src/traditional_line_node.cpp)

ament_target_dependencies(traditional_line_node
        rclcpp geometry_msgs
        sensor_msgs visualization_msgs
        nav_msgs std_msgs carla_msgs
        OpenCV
        tf2
        tf2_geometry_msgs
        cv_bridge)

install(TARGETS traditional_line_node
      DESTINATION lib/${PROJECT_NAME})

# 安装
install(TARGETS segmentation_node
        DESTINATION lib/${PROJECT_NAME}
)

install(TARGETS lane_centerline_pub
        DESTINATION lib/${PROJECT_NAME})

if(BUILD_TESTING)
  find_package(ament_lint_auto REQUIRED)
  # the following line skips the linter which checks for copyrights
  # comment the line when a copyright and license is added to all source files
  set(ament_cmake_copyright_FOUND TRUE)
  # the following line skips cpplint (only works in a git repo)
  # comment the line when this package is in a git repo and when
  # a copyright and license is added to all source files
  set(ament_cmake_cpplint_FOUND TRUE)
  ament_lint_auto_find_test_dependencies()
endif()

ament_package()
