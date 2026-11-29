#include <ros/ros.h>
#include <ft_detector/Detections.h>
#include <ft_detector/TargetSelect.h>
#include <algorithm>
#include <cmath>
#include <visualization_msgs/MarkerArray.h>

using namespace std;

ros::Publisher g_target_publisher;
ros::Publisher g_target_marker_publisher;

double g_rotation_radius = 0.25;
double g_association_gate = 1.0;
double g_target_timeout = 0.8;
double g_prediction_time = 0.2;
double g_phase_correction_gain = 0.5;
double g_angular_velocity_gain = 0.3;
double g_center_correction_gain = 0.15;
double g_center_velocity_gain = 0.10;
double g_armor_velocity_gain = 0.20;

bool g_target_valid = false;
int g_target_id = -1;
int g_next_target_id = 1;

bool g_has_locked_color = false;
bool g_target_is_red = false;

double g_car_center_x = 0.0;
double g_car_center_y = 0.0;
double g_car_center_z = 0.0;
double g_car_velocity_x = 0.0;
double g_car_velocity_y = 0.0;
double g_car_velocity_z = 0.0;

double g_rotation_phase = 0.0;
double g_angular_velocity = 0.0;

double g_last_armor_x = 0.0;
double g_last_armor_y = 0.0;
double g_last_armor_z = 0.0;
double g_armor_velocity_x = 0.0;
double g_armor_velocity_y = 0.0;
double g_armor_velocity_z = 0.0;

ros::Time g_previous_stamp;
ros::Time g_last_observed_stamp;

double normalizeAngle(double angle)
{
  return atan2(sin(angle), cos(angle));
}

geometry_msgs::Point circlePoint(double center_x,
                                 double center_y,
                                 double center_z,
                                 double phase)
{
  geometry_msgs::Point point;
  point.x = center_x + g_rotation_radius * cos(phase);
  point.y = center_y;
  point.z = center_z + g_rotation_radius * sin(phase);
  return point;
}

void resetTargetState()
{
  g_target_valid = false;
  g_target_id = -1;
  g_has_locked_color = false;

  g_car_center_x = g_car_center_y = g_car_center_z = 0.0;
  g_car_velocity_x = g_car_velocity_y = g_car_velocity_z = 0.0;

  g_rotation_phase = 0.0;
  g_angular_velocity = 0.0;

  g_last_armor_x = g_last_armor_y = g_last_armor_z = 0.0;
  g_armor_velocity_x = g_armor_velocity_y = g_armor_velocity_z = 0.0;

  g_last_observed_stamp = ros::Time();
}

visualization_msgs::Marker createTargetMarker(
    const std_msgs::Header& header,
    const string& name_space,
    int marker_id,
    float red_component,
    float green_component,
    float blue_component,
    const geometry_msgs::Point& position,
    bool is_valid,
    float marker_scale)
{
  visualization_msgs::Marker marker;

  marker.header = header;
  marker.ns = name_space;
  marker.id = marker_id;
  marker.type = visualization_msgs::Marker::SPHERE;
  marker.action = is_valid
      ? visualization_msgs::Marker::ADD
      : visualization_msgs::Marker::DELETE;

  marker.pose.position = position;
  marker.pose.orientation.x = 0.0;
  marker.pose.orientation.y = 0.0;
  marker.pose.orientation.z = 0.0;
  marker.pose.orientation.w = 1.0;

  marker.scale.x = marker_scale;
  marker.scale.y = marker_scale;
  marker.scale.z = marker_scale;

  marker.color.r = red_component;
  marker.color.g = green_component;
  marker.color.b = blue_component;
  marker.color.a = 1.0;

  marker.lifetime = ros::Duration(0.0);
  return marker;
}

void publishTargetMarkers(
    const ft_detector::TargetSelect& target)
{
  visualization_msgs::MarkerArray markers;

  markers.markers.push_back(createTargetMarker(
      target.header,
      "target_car_center",
      0,
      1.0f, 1.0f, 0.0f,
      target.center,
      target.valid,
      0.12f));

  markers.markers.push_back(createTargetMarker(
      target.header,
      "target_current_armor",
      1,
      0.0f, 1.0f, 0.0f,
      target.position,
      target.valid,
      0.06f));

  markers.markers.push_back(createTargetMarker(
      target.header,
      "target_circle_predict",
      2,
      1.0f, 0.0f, 0.0f,
      target.position_predict,
      target.valid,
      0.07f));

  markers.markers.push_back(createTargetMarker(
      target.header,
      "target_linear_predict",
      3,
      0.0f, 0.2f, 1.0f,
      target.position_predict_linear,
      target.valid,
      0.06f));

  g_target_marker_publisher.publish(markers);
}

void detectionCallback(const ft_detector::DetectionsConstPtr& msg)
{
  double elapsed_seconds = 0.0;
  bool discontinuous_time = false;

  if (!g_previous_stamp.isZero()) {
    elapsed_seconds = (msg->header.stamp - g_previous_stamp).toSec();
    discontinuous_time = elapsed_seconds < 0.0 || elapsed_seconds > 0.3;
  }

  if (discontinuous_time) {
    resetTargetState();
    elapsed_seconds = 0.0;
  }

  g_previous_stamp = msg->header.stamp;

  if (g_target_valid && elapsed_seconds > 0.0) {
    g_car_center_x += g_car_velocity_x * elapsed_seconds;
    g_car_center_y += g_car_velocity_y * elapsed_seconds;
    g_car_center_z += g_car_velocity_z * elapsed_seconds;
    g_rotation_phase = normalizeAngle(
        g_rotation_phase +
        g_angular_velocity * elapsed_seconds);
  }

  const geometry_msgs::Point predicted_armor = circlePoint(
      g_car_center_x,
      g_car_center_y,
      g_car_center_z,
      g_rotation_phase);

  int best_detection_index = -1;
  double best_candidate_score = 1e9;
  double best_center_distance = 1e9;

  for (size_t detection_index = 0;
       detection_index < msg->detections.size();
       ++detection_index) {
    const auto& detection =
        msg->detections[detection_index];

    if (g_target_valid &&
        g_has_locked_color &&
        detection.is_red != g_target_is_red) {
      continue;
    }

    const double predicted_offset_x =
        detection.pose.position.x - predicted_armor.x;
    const double predicted_offset_y =
        detection.pose.position.y - predicted_armor.y;
    const double predicted_offset_z =
        detection.pose.position.z - predicted_armor.z;

    const double predicted_offset =
        sqrt(predicted_offset_x * predicted_offset_x +
             predicted_offset_y * predicted_offset_y +
             predicted_offset_z * predicted_offset_z);

    const double center_offset_x =
        detection.pose.position.x - g_car_center_x;
    const double center_offset_y =
        detection.pose.position.y - g_car_center_y;
    const double center_offset_z =
        detection.pose.position.z - g_car_center_z;
    const double center_distance =
        sqrt(center_offset_x * center_offset_x +
             center_offset_y * center_offset_y +
             center_offset_z * center_offset_z);

    if (g_target_valid && center_distance > g_association_gate)
      continue;

    const double candidate_score =
        fabs(center_distance - g_rotation_radius) +
        0.2 * predicted_offset;

    if (candidate_score < best_candidate_score) {
      best_candidate_score = candidate_score;
      best_center_distance = center_distance;
      best_detection_index =
          static_cast<int>(detection_index);
    }
  }

  if (!g_target_valid &&
      best_detection_index < 0 &&
      !msg->detections.empty()) {
    best_detection_index = 0;
  }

  const bool has_current_observation =
      best_detection_index >= 0 &&
      (!g_target_valid || best_center_distance < g_association_gate);

  geometry_msgs::Point current_armor_position =
      predicted_armor;

  if (has_current_observation) {
    const auto& detection = msg->detections[best_detection_index];
    const double armor_x = detection.pose.position.x;
    const double armor_y = detection.pose.position.y;
    const double armor_z = detection.pose.position.z;

    if (!g_target_valid) {
      g_target_is_red = detection.is_red;
      g_has_locked_color = true;

      g_car_center_x = armor_x - g_rotation_radius;
      g_car_center_y = armor_y;
      g_car_center_z = armor_z;

      g_car_velocity_x = g_car_velocity_y = g_car_velocity_z = 0.0;
      g_rotation_phase = 0.0;
      g_angular_velocity = 0.0;

      g_last_armor_x = armor_x;
      g_last_armor_y = armor_y;
      g_last_armor_z = armor_z;
      g_armor_velocity_x = g_armor_velocity_y = g_armor_velocity_z = 0.0;

      g_target_valid = true;
      g_target_id = g_next_target_id++;
    } else {
      const double old_center_x = g_car_center_x;
      const double old_center_y = g_car_center_y;
      const double old_center_z = g_car_center_z;

      const double measured_phase = atan2(
          armor_z - g_car_center_z,
          armor_x - g_car_center_x);
      const double phase_change =
          normalizeAngle(measured_phase - g_rotation_phase);

      if (elapsed_seconds > 1e-4) {
        const double measured_angular_velocity = max(
            -10.0,
            min(10.0, phase_change / elapsed_seconds));

        g_angular_velocity +=
            g_angular_velocity_gain *
            (measured_angular_velocity - g_angular_velocity);
      }

      g_rotation_phase = normalizeAngle(
          g_rotation_phase +
          g_phase_correction_gain * phase_change);

      const double measured_center_x =
          armor_x -
          g_rotation_radius * cos(g_rotation_phase);
      const double measured_center_y = armor_y;
      const double measured_center_z =
          armor_z -
          g_rotation_radius * sin(g_rotation_phase);

      g_car_center_x +=
          g_center_correction_gain *
          (measured_center_x - g_car_center_x);
      g_car_center_y +=
          g_center_correction_gain *
          (measured_center_y - g_car_center_y);
      g_car_center_z +=
          g_center_correction_gain *
          (measured_center_z - g_car_center_z);

      if (elapsed_seconds > 1e-4) {
        const double measured_center_velocity_x =
            (g_car_center_x - old_center_x) / elapsed_seconds;
        const double measured_center_velocity_y =
            (g_car_center_y - old_center_y) / elapsed_seconds;
        const double measured_center_velocity_z =
            (g_car_center_z - old_center_z) / elapsed_seconds;

        g_car_velocity_x +=
            g_center_velocity_gain *
            (measured_center_velocity_x - g_car_velocity_x);
        g_car_velocity_y +=
            g_center_velocity_gain *
            (measured_center_velocity_y - g_car_velocity_y);
        g_car_velocity_z +=
            g_center_velocity_gain *
            (measured_center_velocity_z - g_car_velocity_z);

        g_armor_velocity_x +=
            g_armor_velocity_gain *
            ((armor_x - g_last_armor_x) /
                 elapsed_seconds -
             g_armor_velocity_x);
        g_armor_velocity_y +=
            g_armor_velocity_gain *
            ((armor_y - g_last_armor_y) /
                 elapsed_seconds -
             g_armor_velocity_y);
        g_armor_velocity_z +=
            g_armor_velocity_gain *
            ((armor_z - g_last_armor_z) /
                 elapsed_seconds -
             g_armor_velocity_z);
      }

      g_last_armor_x = armor_x;
      g_last_armor_y = armor_y;
      g_last_armor_z = armor_z;
    }

    g_last_observed_stamp = msg->header.stamp;

    current_armor_position.x = armor_x;
    current_armor_position.y = armor_y;
    current_armor_position.z = armor_z;
  }

  if (g_target_valid && !has_current_observation &&
      (msg->header.stamp - g_last_observed_stamp).toSec() > g_target_timeout) {
    resetTargetState();
  }

  ft_detector::TargetSelect target_message;
  target_message.header = msg->header;
  target_message.valid = g_target_valid;
  target_message.target_id = g_target_id;

  if (g_target_valid) {
    const double future_phase =
        normalizeAngle(g_rotation_phase + g_angular_velocity * g_prediction_time);

    target_message.center.x =
        g_car_center_x + g_car_velocity_x * g_prediction_time;
    target_message.center.y =
        g_car_center_y + g_car_velocity_y * g_prediction_time;
    target_message.center.z =
        g_car_center_z + g_car_velocity_z * g_prediction_time;

    target_message.phase = g_rotation_phase;
    target_message.angular_velocity = g_angular_velocity;
    target_message.position = current_armor_position;

    target_message.position_predict = circlePoint(
        target_message.center.x,
        target_message.center.y,
        target_message.center.z,
        future_phase);

    target_message.position_predict_linear.x =
        g_last_armor_x + g_armor_velocity_x * g_prediction_time;
    target_message.position_predict_linear.y =
        g_last_armor_y + g_armor_velocity_y * g_prediction_time;
    target_message.position_predict_linear.z =
        g_last_armor_z + g_armor_velocity_z * g_prediction_time;
  }

  g_target_publisher.publish(target_message);
  publishTargetMarkers(target_message);
}

int main(int argc, char** argv)
{
  ros::init(argc, argv, "target_node");
  ros::NodeHandle node_handle;
  ros::NodeHandle private_node_handle("~");

  private_node_handle.param(
      "target_radius", g_rotation_radius, 0.25);
  private_node_handle.param(
      "target_gate", g_association_gate, 1.0);
  private_node_handle.param(
      "target_timeout", g_target_timeout, 0.8);
  private_node_handle.param(
      "target_predict_T", g_prediction_time, 0.2);
  private_node_handle.param(
      "target_phase_alpha", g_phase_correction_gain, 0.5);
  private_node_handle.param(
      "target_omega_alpha", g_angular_velocity_gain, 0.3);
  private_node_handle.param(
      "target_center_gain",
      g_center_correction_gain,
      0.15);
  private_node_handle.param(
      "target_velocity_gain",
      g_center_velocity_gain,
      0.10);
  private_node_handle.param(
      "target_armor_velocity_gain",
      g_armor_velocity_gain,
      0.20);

  string detection_topic;
  string target_topic;
  string target_marker_topic;
  int message_queue_size = 1;

  private_node_handle.param(
      "detection_topic",
      detection_topic,
      string("/ft/detection"));
  private_node_handle.param(
      "target_topic", target_topic, string("/ft/target"));
  private_node_handle.param(
      "target_marker_topic",
      target_marker_topic,
      string("/ft/debug/target_markers"));
  private_node_handle.param(
      "message_queue_size", message_queue_size, 1);

  if (g_rotation_radius < 0.05) {
    ROS_FATAL("target_radius must be at least 0.05 m");
    return 1;
  }

  g_target_publisher =
      node_handle.advertise<ft_detector::TargetSelect>(
          target_topic, message_queue_size);

  g_target_marker_publisher =
      node_handle.advertise<visualization_msgs::MarkerArray>(
          target_marker_topic, message_queue_size);

  ros::Subscriber detection_subscriber =
      node_handle.subscribe(
          detection_topic,
          message_queue_size,
          detectionCallback);

  ROS_INFO_STREAM(
      "target node started, radius=" << g_rotation_radius
      << " m, gate=" << g_association_gate
      << " m, timeout=" << g_target_timeout << " s");

  ros::spin();
  return 0;
}
