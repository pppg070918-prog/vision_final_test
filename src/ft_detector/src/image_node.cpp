#include <ros/ros.h>  
#include <sensor_msgs/Image.h> 
#include <sensor_msgs/CameraInfo.h> 
#include <cv_bridge/cv_bridge.h>
#include <image_transport/image_transport.h>
#include <opencv2/opencv.hpp>  
#include <vector>  
#include <cmath>  
#include <algorithm>  
#include <string>
#include <geometry_msgs/TransformStamped.h>
#include <tf2/LinearMath/Matrix3x3.h>
#include <tf2/LinearMath/Quaternion.h>
#include <tf2_ros/transform_broadcaster.h>
#include <ft_detector/Detection.h>
#include <ft_detector/Detections.h>
#include <dynamic_reconfigure/server.h>
#include <ft_detector/DetectorConfig.h>
#include <boost/bind.hpp>
#include "nn_detector.h"
#include <memory>
#include <chrono>


using namespace cv;  
using namespace std;  

image_transport::Publisher g_debug_image_publisher;
sensor_msgs::CameraInfoConstPtr g_camera_info;
ros::Publisher g_detection_publisher;

unique_ptr<NNDetector> g_neural_detector;

string g_detector_mode = "traditional";
string g_nn_model_path;

double g_small_armor_width = 0.120;
double g_small_armor_height = 0.125;
double g_large_armor_width = 0.235;
double g_large_armor_height = 0.127;
double g_pnp_axis_length = 0.05;

float g_nn_color_threshold = 0.5f;
float g_nn_number_threshold = 0.5f;
float g_nn_confidence_threshold = 0.5f;
float g_nn_nms_iou = 0.45f;

struct Bar {
  RotatedRect rotated_rect;
  Point2f center;
  float width;
  float height;
  float angle;
  bool is_red;
};  
Scalar g_blue_lower(85, 40, 60);
Scalar g_blue_upper(135, 255, 255);
int g_blue_minimum_area = 15;

Scalar g_red_lower_1(0, 50, 140), g_red_upper_1(30, 255, 255);
Scalar g_red_lower_2(170, 50, 140), g_red_upper_2(180, 255, 255);
int g_red_minimum_area = 20;

double g_max_bar_height_difference_ratio = 0.4f;
double g_max_bar_vertical_offset_ratio = 0.5f;
double g_max_bar_angle_difference = 10.0f;
double g_min_bar_spacing_ratio = 1.8f;
double g_max_bar_spacing_ratio = 8.6f;
double g_large_armor_spacing_ratio = 3.9f;

float angleDifference(float first_angle, float second_angle)
{  
  const float direct_difference =
      fabs(first_angle - second_angle);
  return direct_difference < 180.0f - direct_difference
      ? direct_difference
      : 180.0f - direct_difference;
}  

void extractLightBars(const Mat& mask_image,
                      bool is_red,
                      vector<Bar>& light_bars,
                      double minimum_area)
{ 
  vector<vector<Point>> contours;
  findContours(
      mask_image.clone(),
      contours,
      RETR_EXTERNAL,
      CHAIN_APPROX_SIMPLE);

  for (const auto& contour : contours) {
    if (contourArea(contour) < minimum_area)
      continue;  

    const RotatedRect rotated_rectangle =
        minAreaRect(contour);
    float bar_width = rotated_rectangle.size.width;
    float bar_height = rotated_rectangle.size.height;
    float bar_angle = rotated_rectangle.angle;

    if (bar_width > bar_height) {
      swap(bar_width, bar_height);
      bar_angle += 90.0f;
    } 
    while (bar_angle >= 90.0f)
      bar_angle -= 180.0f;
    while (bar_angle < -90.0f)
      bar_angle += 180.0f;

    if (bar_height / bar_width < 2.0f)
      continue; 
    if (contourArea(contour) /
        (bar_width * bar_height) < 0.3f) {
      continue;  
    }

    Bar light_bar;
    light_bar.rotated_rect = rotated_rectangle;
    light_bar.center = rotated_rectangle.center;
    light_bar.width = bar_width;
    light_bar.height = bar_height;
    light_bar.angle = bar_angle;
    light_bar.is_red = is_red;
    light_bars.push_back(light_bar);
  } 
}  
struct Armor { 
  Rect bounding_box;
  bool is_red;
  bool is_large;
  Point2f corners[4];

  int number = -1;       // -1 表示传统模式没有编号
  float confidence = 1.0f;
};  

void getLightBarEndpoints(const Bar& light_bar,
                          Point2f& top_point,
                          Point2f& bottom_point)
{
  Point2f rectangle_corners[4];
  light_bar.rotated_rect.points(rectangle_corners);

  const float first_edge_length =
      norm(rectangle_corners[0] - rectangle_corners[1]);
  const float second_edge_length =
      norm(rectangle_corners[1] - rectangle_corners[2]);

  if (first_edge_length < second_edge_length) {
    top_point =
        0.5f * (rectangle_corners[0] + rectangle_corners[1]);
    bottom_point =
        0.5f * (rectangle_corners[2] + rectangle_corners[3]);
  } else {
    top_point =
        0.5f * (rectangle_corners[1] + rectangle_corners[2]);
    bottom_point =
        0.5f * (rectangle_corners[3] + rectangle_corners[0]);
  }

  if (top_point.y > bottom_point.y)
    swap(top_point, bottom_point);
}

void pairLightBars(const vector<Bar>& light_bars,
                   vector<Armor>& armor_candidates)
{ 
  struct PairCandidate {
    int first_index;
    int second_index;
    float score;
    float spacing_ratio;
  };

  vector<PairCandidate> pair_candidates;

  for (size_t first_index = 0;
       first_index < light_bars.size();
       ++first_index) {
    for (size_t second_index = first_index + 1;
         second_index < light_bars.size();
         ++second_index) {
      const Bar& first_bar = light_bars[first_index];
      const Bar& second_bar = light_bars[second_index];

      if (first_bar.is_red != second_bar.is_red)
        continue;

      const float average_height =
          0.5f * (first_bar.height + second_bar.height);

      if (fabs(first_bar.height - second_bar.height) /
          average_height >
          g_max_bar_height_difference_ratio) {
        continue;  
      }

      if (fabs(first_bar.center.y - second_bar.center.y) >
          g_max_bar_vertical_offset_ratio * average_height) {
        continue;  
      }

      if (angleDifference(first_bar.angle, second_bar.angle) >
          g_max_bar_angle_difference) {
        continue;  
      }

      const float horizontal_spacing =
          fabs(first_bar.center.x - second_bar.center.x);

      if (horizontal_spacing <
              g_min_bar_spacing_ratio * average_height ||
          horizontal_spacing >
              g_max_bar_spacing_ratio * average_height) {
        continue;  
      }

      const float left_boundary = min(
          first_bar.center.x, second_bar.center.x);
      const float right_boundary = max(
          first_bar.center.x, second_bar.center.x);
      const float middle_y =
          0.5f * (first_bar.center.y + second_bar.center.y);

      bool has_bar_between = false;
      for (size_t bar_index = 0;
           bar_index < light_bars.size();
           ++bar_index) {
        if (bar_index == first_index ||
            bar_index == second_index) {
	    continue;
        }

        if (light_bars[bar_index].is_red != first_bar.is_red)
	    continue;

        if (light_bars[bar_index].center.x > left_boundary &&
            light_bars[bar_index].center.x < right_boundary &&
            fabs(light_bars[bar_index].center.y - middle_y) <
                average_height) {
          has_bar_between = true;
          break;
        }
      }

      if (has_bar_between)
        continue;

      const float spacing_ratio =
          horizontal_spacing / average_height;
      const float pair_score =
          angleDifference(first_bar.angle, second_bar.angle) +
          0.5f *
              fabs(first_bar.center.y - second_bar.center.y) /
              average_height +
          fabs(spacing_ratio - 3.8f);

      pair_candidates.push_back({
          static_cast<int>(first_index),
          static_cast<int>(second_index),
          pair_score,
          spacing_ratio});
    }
  }

  sort(pair_candidates.begin(), pair_candidates.end(),
       [](const PairCandidate& first_candidate,
          const PairCandidate& second_candidate) {
         return first_candidate.score <
                second_candidate.score;
       });

  vector<bool> used_bars(light_bars.size(), false);
  for (const auto& pair : pair_candidates) {
    if (used_bars[pair.first_index] ||
        used_bars[pair.second_index]) {
      continue;
    }

    used_bars[pair.first_index] = true;
    used_bars[pair.second_index] = true;

    Armor armor;
    armor.number = -1;
    armor.confidence = 1.0f;

    armor.bounding_box =
        light_bars[pair.first_index]
            .rotated_rect.boundingRect() |
        light_bars[pair.second_index]
            .rotated_rect.boundingRect();
    armor.is_red = light_bars[pair.first_index].is_red;
    armor.is_large =
        pair.spacing_ratio >= g_large_armor_spacing_ratio;
    
    const Bar& left_bar =
        light_bars[pair.first_index].center.x <
                light_bars[pair.second_index].center.x
            ? light_bars[pair.first_index]
            : light_bars[pair.second_index];
    const Bar& right_bar =
        light_bars[pair.first_index].center.x <
                light_bars[pair.second_index].center.x
            ? light_bars[pair.second_index]
            : light_bars[pair.first_index];

    Point2f left_top;
    Point2f left_bottom;
    Point2f right_top;
    Point2f right_bottom;
    getLightBarEndpoints(left_bar, left_top, left_bottom);
    getLightBarEndpoints(right_bar, right_top, right_bottom);

    armor.corners[0] = left_top;
    armor.corners[1] = right_top;
    armor.corners[2] = right_bottom;
    armor.corners[3] = left_bottom;

    armor_candidates.push_back(armor);
  }
}  



void cameraInfoCallback(const sensor_msgs::CameraInfoConstPtr& msg)
{  
  g_camera_info = msg;
  ROS_INFO_STREAM_ONCE("CameraInfo " << msg->width << "x" << msg->height
    << " frame=" << msg->header.frame_id
    << " fx=" << msg->K[0] << " fy=" << msg->K[4]
    << " cx=" << msg->K[2] << " cy=" << msg->K[5]
    << " D_size=" << msg->D.size());
} 

void logPipelineLatency(double elapsed_ms)
{
  static vector<double> duration_samples;
  duration_samples.push_back(elapsed_ms);

  if (duration_samples.size() < 100)
    return;

  vector<double> sorted_samples = duration_samples;
  sort(sorted_samples.begin(), sorted_samples.end());

  double total_ms = 0.0;
  for (double duration : sorted_samples)
    total_ms += duration;

  const double average_ms =
      total_ms / sorted_samples.size();
  const size_t p95_index = static_cast<size_t>(
      ceil(0.95 * sorted_samples.size())) - 1;

  ROS_INFO_STREAM(
      "Pipeline latency mode=" << g_detector_mode
      << " count=" << sorted_samples.size()
      << " avg=" << average_ms << " ms"
      << " p95=" << sorted_samples[p95_index] << " ms");

  duration_samples.clear();
}

void imageCallback(const sensor_msgs::ImageConstPtr& msg)
{  
  const auto frame_start = chrono::steady_clock::now();
  cv_bridge::CvImageConstPtr cv_image;
 
  try {
    cv_image = cv_bridge::toCvShare(msg, "bgr8");
  } catch (const cv_bridge::Exception& e) {
    ROS_ERROR("cv_bridge: %s", e.what());
    return;  
  }

  ROS_INFO_STREAM_ONCE("image " << cv_image->image.cols << "x" << cv_image->image.rows
    << " info_cached=" << (g_camera_info ? "yes" : "no"));

  Mat debug_image = cv_image->image.clone();
  vector<Bar> light_bars;
  vector<Armor> armor_candidates;

  if (g_detector_mode == "traditional") {
    Mat hsv, blue_mask, red_mask, red1, red2;

    cvtColor(cv_image->image, hsv, COLOR_BGR2HSV);

    inRange(hsv, g_blue_lower, g_blue_upper, blue_mask);

    inRange(hsv, g_red_lower_1, g_red_upper_1, red1);
    inRange(hsv, g_red_lower_2, g_red_upper_2, red2);
    bitwise_or(red1, red2, red_mask);

    Mat k3 = getStructuringElement(MORPH_RECT, Size(3, 3));
    Mat k5 = getStructuringElement(MORPH_RECT, Size(5, 5));

    morphologyEx(blue_mask, blue_mask, MORPH_OPEN, k3);
    morphologyEx(blue_mask, blue_mask, MORPH_CLOSE, k5);
    morphologyEx(red_mask, red_mask, MORPH_OPEN, k3);
    morphologyEx(red_mask, red_mask, MORPH_CLOSE, k5);

    extractLightBars(blue_mask, false, light_bars, g_blue_minimum_area);
    extractLightBars(red_mask, true, light_bars, g_red_minimum_area);

    pairLightBars(light_bars, armor_candidates);
  } else if (g_detector_mode == "nn") {
    if (!g_neural_detector) {
      ROS_ERROR_THROTTLE(1.0, "NNDetector is not initialized");
    } else {
      vector<NNCandidate> nn_candidates;

      try {
        g_neural_detector->detect(cv_image->image, nn_candidates);
      } catch (const exception& e) {
        ROS_ERROR_STREAM_THROTTLE(
            1.0, "NN inference failed: " << e.what());
      }

      for (const auto& candidate : nn_candidates) {
        Armor armor;
        armor.bounding_box = candidate.bounding_box;
        armor.is_red = candidate.is_red;
        armor.is_large = false;
        armor.number = candidate.armor_number;
        armor.confidence = candidate.confidence;

        for (int i = 0; i < 4; ++i)
          armor.corners[i] = candidate.corners[i];

        armor_candidates.push_back(armor);
      }

      if (!nn_candidates.empty()) {
        static double total_ms = 0.0;
        static int total_count = 0;

        total_ms += g_neural_detector->lastInferenceMs();
        ++total_count;

        ROS_INFO_STREAM_THROTTLE(
            2.0,
            "NN time: " << total_ms / total_count
            << " ms, candidates: " << nn_candidates.size());
      }
    }
  }

  const float small_half_width =
      static_cast<float>(g_small_armor_width * 0.5);
  const float small_half_height =
      static_cast<float>(g_small_armor_height * 0.5);
  const float large_half_width =
      static_cast<float>(g_large_armor_width * 0.5);
  const float large_half_height =
      static_cast<float>(g_large_armor_height * 0.5);

  vector<Point3f> small_armor_object_points = {
    Point3f(-small_half_width, -small_half_height, 0),
    Point3f( small_half_width, -small_half_height, 0),
    Point3f( small_half_width,  small_half_height, 0),
    Point3f(-small_half_width,  small_half_height, 0)
  };

  vector<Point3f> large_armor_object_points = {
    Point3f(-large_half_width, -large_half_height, 0),
    Point3f( large_half_width, -large_half_height, 0),
    Point3f( large_half_width,  large_half_height, 0),
    Point3f(-large_half_width,  large_half_height, 0)
  };

  
  Mat camera_matrix, distortion_coefficients;
  if (g_camera_info) {
    camera_matrix = Mat(
        3,
        3,
        CV_64F,
        const_cast<double*>(g_camera_info->K.data())).clone();
    distortion_coefficients =
        Mat(g_camera_info->D).clone();
  }

 

  ft_detector::Detections detections_message;
  detections_message.header = msg->header;

  int next_detection_id = 0;
  for (auto& armor : armor_candidates) {

    const int frame_detection_id = ++next_detection_id;

	if (g_camera_info) {
      vector<Point2f> image_points(
          armor.corners, armor.corners + 4);
      Mat small_rotation_vector;
      Mat small_translation_vector;
      Mat large_rotation_vector;
      Mat large_translation_vector;

      solvePnP(
          small_armor_object_points,
          image_points,
          camera_matrix,
          distortion_coefficients,
          small_rotation_vector,
          small_translation_vector,
          false,
          SOLVEPNP_IPPE);
      solvePnP(
          large_armor_object_points,
          image_points,
          camera_matrix,
          distortion_coefficients,
          large_rotation_vector,
          large_translation_vector,
          false,
          SOLVEPNP_IPPE);

      vector<Point2f> projected_small_points, projected_large_points;
      projectPoints(
          small_armor_object_points,
          small_rotation_vector,
          small_translation_vector,
          camera_matrix,
          distortion_coefficients,
          projected_small_points);
      projectPoints(
          large_armor_object_points,
          large_rotation_vector,
          large_translation_vector,
          camera_matrix,
          distortion_coefficients,
          projected_large_points);

      double small_reprojection_error = norm(image_points, projected_small_points, NORM_L2);
      double large_reprojection_error = norm(image_points, projected_large_points, NORM_L2);

      Mat selected_rotation_vector, selected_translation_vector;
      if (small_reprojection_error <= large_reprojection_error) {
        armor.is_large = false;
        selected_rotation_vector = small_rotation_vector;
        selected_translation_vector = small_translation_vector;
      } else {
        armor.is_large = true;
        selected_rotation_vector = large_rotation_vector;
        selected_translation_vector = large_translation_vector;
      }

      ROS_INFO_STREAM_THROTTLE(0.5, "z=" << selected_translation_vector.at<double>(2)
        << " small_reprojection_error=" << small_reprojection_error
        << " large_reprojection_error=" << large_reprojection_error
        << " large=" << armor.is_large);
	 
      const float axis_length =
          static_cast<float>(g_pnp_axis_length);
      vector<Point3f> coordinate_axis_object_points = {
      Point3f(0, 0, 0),
      Point3f(axis_length, 0, 0),
      Point3f(0, axis_length, 0),
      Point3f(0, 0, axis_length)
      };
      
      vector<Point2f> projected_axis_points;
      
      projectPoints(
          coordinate_axis_object_points,
          selected_rotation_vector,
          selected_translation_vector,
          camera_matrix,
          distortion_coefficients,
          projected_axis_points);
      line(debug_image, projected_axis_points[0], projected_axis_points[1], Scalar(0, 0, 255), 2);
      line(debug_image, projected_axis_points[0], projected_axis_points[2], Scalar(0, 255, 0), 2);
      line(debug_image, projected_axis_points[0], projected_axis_points[3], Scalar(255, 0, 0), 2);

      Mat rotation_matrix;
      Rodrigues(selected_rotation_vector, rotation_matrix);

      tf2::Matrix3x3 tf_rotation_matrix(
        rotation_matrix.at<double>(0, 0),
        rotation_matrix.at<double>(0, 1),
        rotation_matrix.at<double>(0, 2),
        rotation_matrix.at<double>(1, 0),
        rotation_matrix.at<double>(1, 1),
        rotation_matrix.at<double>(1, 2),
        rotation_matrix.at<double>(2, 0),
        rotation_matrix.at<double>(2, 1),
        rotation_matrix.at<double>(2, 2));

      tf2::Quaternion orientation_quaternion;
      tf_rotation_matrix.getRotation(orientation_quaternion);
      orientation_quaternion.normalize();

      geometry_msgs::TransformStamped transform_message;
      transform_message.header.stamp = msg->header.stamp;
      transform_message.header.frame_id = g_camera_info->header.frame_id;
      transform_message.child_frame_id =
          "armor_" + to_string(frame_detection_id);
      transform_message.transform.translation.x = selected_translation_vector.at<double>(0);
      transform_message.transform.translation.y = selected_translation_vector.at<double>(1);
      transform_message.transform.translation.z = selected_translation_vector.at<double>(2);
      transform_message.transform.rotation.x =
          orientation_quaternion.x();
      transform_message.transform.rotation.y =
          orientation_quaternion.y();
      transform_message.transform.rotation.z =
          orientation_quaternion.z();
      transform_message.transform.rotation.w =
          orientation_quaternion.w();

      ft_detector::Detection detection;
      detection.header = detections_message.header;
      detection.id = frame_detection_id;
      detection.is_red = armor.is_red;
      detection.is_large_armor = armor.is_large;
      detection.number = armor.number;
      detection.confidence = armor.confidence;
      detection.pose.position.x =
          selected_translation_vector.at<double>(0);
      detection.pose.position.y =
          selected_translation_vector.at<double>(1);
      detection.pose.position.z =
          selected_translation_vector.at<double>(2);
      detection.pose.orientation.x =
          orientation_quaternion.x();
      detection.pose.orientation.y =
          orientation_quaternion.y();
      detection.pose.orientation.z =
          orientation_quaternion.z();
      detection.pose.orientation.w =
          orientation_quaternion.w();
      detections_message.detections.push_back(detection);

      static tf2_ros::TransformBroadcaster transform_broadcaster;
      transform_broadcaster.sendTransform(transform_message);
	}  
   
    const Scalar drawing_color =
        armor.is_red ? Scalar(0, 0, 255)
                     : Scalar(255, 0, 0);
    rectangle(debug_image, armor.bounding_box, drawing_color, 2);
    vector<Point> corner_polygon(
        armor.corners, armor.corners + 4);
    polylines(
        debug_image, corner_polygon, true, drawing_color, 2);

    string label;
    if (armor.number >= 0) {
      label = "NN ";
      label += armor.is_red ? "R" : "B";
      label += "#" + to_string(armor.number);
      label += " " +
               to_string(static_cast<int>(
                   armor.confidence * 100.0f)) +
               "%";
    } else {
      label = "T" + to_string(frame_detection_id);
      label += armor.is_large ? "L" : "S";
    }

    putText(
        debug_image,
        label,
        Point(armor.bounding_box.x, armor.bounding_box.y - 5),
        FONT_HERSHEY_SIMPLEX,
        0.7,
        drawing_color,
        2);
  }

  for (const auto& light_bar : light_bars) {
    Point2f rectangle_corners[4];
    light_bar.rotated_rect.points(rectangle_corners);
    for (int corner_index = 0; corner_index < 4; ++corner_index) {
      line(
          debug_image,
          rectangle_corners[corner_index],
          rectangle_corners[(corner_index + 1) % 4],
          light_bar.is_red ? Scalar(0, 0, 255)
                           : Scalar(0, 255, 0),
          1);
    }
  }

  g_detection_publisher.publish(detections_message);

  g_debug_image_publisher.publish(
      *cv_bridge::CvImage(
          msg->header, "bgr8", debug_image).toImageMsg());

  const auto frame_end = chrono::steady_clock::now();
  const double elapsed_ms =
      chrono::duration<double, milli>(
          frame_end - frame_start).count();
  logPipelineLatency(elapsed_ms);
}

void dynamicReconfigureCallback(ft_detector::DetectorConfig& config, uint32_t level)
{
  g_blue_lower = Scalar(config.blue_h_min, config.blue_s_min, config.blue_v_min);
  g_blue_upper = Scalar(config.blue_h_max, config.blue_s_max, config.blue_v_max);
  g_red_lower_1 = Scalar(config.red_h1_min, config.red_s_min, config.red_v_min);
  g_red_upper_1 = Scalar(config.red_h1_max, config.red_s_max, config.red_v_max);
  g_red_lower_2 = Scalar(config.red_h2_min, config.red_s_min, config.red_v_min);
  g_red_upper_2 = Scalar(config.red_h2_max, config.red_s_max, config.red_v_max);

  g_blue_minimum_area = config.blue_min_area;
  g_red_minimum_area = config.red_min_area;
  g_max_bar_angle_difference = config.pair_angle_max;
  g_max_bar_spacing_ratio = config.pair_dx_max;
}

int main(int argc, char** argv)
{
  ros::init(argc, argv, "image_node");
  ros::NodeHandle node_handle;

  ros::NodeHandle private_node_handle("~");
  vector<int> threshold_values;

  if (private_node_handle.getParam("blue_lo", threshold_values) &&
      threshold_values.size() == 3) {
    g_blue_lower = Scalar(
        threshold_values[0],
        threshold_values[1],
        threshold_values[2]);
  }
  if (private_node_handle.getParam("blue_hi", threshold_values) &&
      threshold_values.size() == 3) {
    g_blue_upper = Scalar(
        threshold_values[0],
        threshold_values[1],
        threshold_values[2]);
  }
  if (private_node_handle.getParam("red_lo1", threshold_values) &&
      threshold_values.size() == 3) {
    g_red_lower_1 = Scalar(
        threshold_values[0],
        threshold_values[1],
        threshold_values[2]);
  }
  if (private_node_handle.getParam("red_hi1", threshold_values) &&
      threshold_values.size() == 3) {
    g_red_upper_1 = Scalar(
        threshold_values[0],
        threshold_values[1],
        threshold_values[2]);
  }
  if (private_node_handle.getParam("red_lo2", threshold_values) &&
      threshold_values.size() == 3) {
    g_red_lower_2 = Scalar(
        threshold_values[0],
        threshold_values[1],
        threshold_values[2]);
  }
  if (private_node_handle.getParam("red_hi2", threshold_values) &&
      threshold_values.size() == 3) {
    g_red_upper_2 = Scalar(
        threshold_values[0],
        threshold_values[1],
        threshold_values[2]);
  }

  private_node_handle.param(
      "blue_min_area", g_blue_minimum_area, 15);
  private_node_handle.param(
      "red_min_area", g_red_minimum_area, 20);
  private_node_handle.param(
      "pair_height_ratio",
      g_max_bar_height_difference_ratio,
      0.4);
  private_node_handle.param(
      "pair_dy_ratio",
      g_max_bar_vertical_offset_ratio,
      0.5);
  private_node_handle.param(
      "pair_angle_max",
      g_max_bar_angle_difference,
      10.0);
  private_node_handle.param(
      "pair_dx_min", g_min_bar_spacing_ratio, 1.8);
  private_node_handle.param(
      "pair_dx_max", g_max_bar_spacing_ratio, 8.6);
  private_node_handle.param(
      "large_ratio", g_large_armor_spacing_ratio, 3.9);

  string image_topic;
  string camera_info_topic;
  string image_transport_hint;
  string debug_image_topic;
  string detection_topic;
  int message_queue_size = 1;

  private_node_handle.param(
      "image_topic",
      image_topic,
      string("/hk_camera/image_raw"));
  private_node_handle.param(
      "camera_info_topic",
      camera_info_topic,
      string("/hk_camera/camera_info"));
  private_node_handle.param(
      "image_transport_hint",
      image_transport_hint,
      string("compressed"));
  private_node_handle.param(
      "debug_image_topic",
      debug_image_topic,
      string("/ft/debug/image"));
  private_node_handle.param(
      "detection_topic",
      detection_topic,
      string("/ft/detection"));
  private_node_handle.param(
      "message_queue_size", message_queue_size, 1);
  private_node_handle.param(
      "small_armor_width", g_small_armor_width, 0.120);
  private_node_handle.param(
      "small_armor_height", g_small_armor_height, 0.125);
  private_node_handle.param(
      "large_armor_width", g_large_armor_width, 0.235);
  private_node_handle.param(
      "large_armor_height", g_large_armor_height, 0.127);
  private_node_handle.param(
      "pnp_axis_length", g_pnp_axis_length, 0.05);

  private_node_handle.param(
      "detector_mode",
      g_detector_mode,
      string("traditional"));
  private_node_handle.param(
      "nn_model_path", g_nn_model_path, string(""));
  private_node_handle.param(
      "nn_color_threshold",
      g_nn_color_threshold,
      0.5f);
  private_node_handle.param(
      "nn_number_threshold",
      g_nn_number_threshold,
      0.5f);
  private_node_handle.param(
      "nn_confidence_threshold",
      g_nn_confidence_threshold,
      0.5f);
  private_node_handle.param(
      "nn_nms_iou", g_nn_nms_iou, 0.45f);

  if (g_detector_mode != "traditional" && g_detector_mode != "nn") {
    ROS_FATAL_STREAM("detector_mode must be traditional or nn, got: "
                     << g_detector_mode);
    return 1;
  }

  if (g_detector_mode == "nn") {
    if (g_nn_model_path.empty()) {
      ROS_FATAL("nn_model_path is empty");
      return 1;
    }

    try {
      g_neural_detector.reset(new NNDetector(
          g_nn_model_path,
          g_nn_color_threshold,
          g_nn_number_threshold,
          g_nn_confidence_threshold,
          g_nn_nms_iou,
          2));
      ROS_INFO_STREAM("NN model loaded: " << g_nn_model_path);
    } catch (const exception& e) {
      ROS_FATAL_STREAM("failed to load NN model: " << e.what());
      return 1;
    }
  }

  image_transport::ImageTransport image_transport_interface(
      node_handle);

  g_debug_image_publisher =
      image_transport_interface.advertise(
          debug_image_topic, message_queue_size);
  g_detection_publisher =
      node_handle.advertise<ft_detector::Detections>(
          detection_topic, message_queue_size);

  image_transport::TransportHints transport_hints(
      image_transport_hint,
      ros::TransportHints(),
      node_handle);
  image_transport::Subscriber image_subscriber =
      image_transport_interface.subscribe(
          image_topic,
          message_queue_size,
          imageCallback,
          transport_hints);
  ros::Subscriber camera_info_subscriber =
      node_handle.subscribe(
          camera_info_topic,
          message_queue_size,
          cameraInfoCallback);
  dynamic_reconfigure::Server<ft_detector::DetectorConfig>
      reconfigure_server;
  reconfigure_server.setCallback(
      boost::bind(&dynamicReconfigureCallback, _1, _2));

  ros::spin();
  return 0; 
}  
