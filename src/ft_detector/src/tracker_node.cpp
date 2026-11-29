#include <ros/ros.h>
#include <ft_detector/Detections.h>
#include <ft_detector/Track.h>
#include <visualization_msgs/Marker.h>
#include <cmath>
#include <string>

using namespace std;

ros::Publisher g_track_publisher;
ros::Publisher g_marker_publisher;

double g_tracking_alpha = 0.2;
double g_tracking_beta  = 0.003;
double g_prediction_time     = 0.1;
double g_association_gate  = 1.0;
double g_track_timeout = 0.5;

bool g_track_valid = false;
int g_track_id = -1;
int g_next_track_id = 1;

double g_position_x = 0, g_position_y = 0, g_position_z = 0;
double g_velocity_x = 0, g_velocity_y = 0, g_velocity_z = 0;

ros::Time g_previous_stamp;
ros::Time g_last_observed_stamp;

void detectionCallback(const ft_detector::DetectionsConstPtr& msg)
{
  double elapsed_seconds = 0.0;
  bool discontinuous_time = false;

  if (!g_previous_stamp.isZero()) {
    elapsed_seconds =
        (msg->header.stamp - g_previous_stamp).toSec();
    discontinuous_time =
        elapsed_seconds < 0.0 || elapsed_seconds > 0.2;
  }

  if (discontinuous_time) {
    g_track_valid = false;
    g_track_id = -1;

    g_position_x = g_position_y = g_position_z = 0.0;
    g_velocity_x = g_velocity_y = g_velocity_z = 0.0;
    g_last_observed_stamp = ros::Time();

    elapsed_seconds = 0.0;
  }

  g_previous_stamp = msg->header.stamp;

  if (g_track_valid && elapsed_seconds > 0.0) {
    g_position_x += g_velocity_x * elapsed_seconds;
    g_position_y += g_velocity_y * elapsed_seconds;
    g_position_z += g_velocity_z * elapsed_seconds;
  }

  int best_detection_index = -1;
  double best_association_distance = 1e9;

  if (!g_track_valid) {
    if (!msg->detections.empty())
      best_detection_index = 0;
  } else {
    for (size_t detection_index = 0;
         detection_index < msg->detections.size();
         ++detection_index) {
      const auto& detection = msg->detections[detection_index];
      const double difference_x =
          detection.pose.position.x - g_position_x;
      const double difference_y =
          detection.pose.position.y - g_position_y;
      const double difference_z =
          detection.pose.position.z - g_position_z;
      const double association_distance =
          sqrt(difference_x * difference_x +
               difference_y * difference_y +
               difference_z * difference_z);

      if (association_distance < best_association_distance) {
        best_association_distance = association_distance;
        best_detection_index = static_cast<int>(detection_index);
      }
    }
  }

  bool has_current_observation = false;

  if (best_detection_index >= 0 &&
      (!g_track_valid ||
       best_association_distance < g_association_gate)) {
    const auto& detection =
        msg->detections[best_detection_index];

    if (!g_track_valid) {
      g_position_x = detection.pose.position.x;
      g_position_y = detection.pose.position.y;
      g_position_z = detection.pose.position.z;
      g_velocity_x = g_velocity_y = g_velocity_z = 0.0;
      g_track_valid = true;
      g_track_id = g_next_track_id++;
    } else {
      const double innovation_x =
          detection.pose.position.x - g_position_x;
      const double innovation_y =
          detection.pose.position.y - g_position_y;
      const double innovation_z =
          detection.pose.position.z - g_position_z;

      g_position_x += g_tracking_alpha * innovation_x;
      g_position_y += g_tracking_alpha * innovation_y;
      g_position_z += g_tracking_alpha * innovation_z;

      if (elapsed_seconds > 1e-4) {
        g_velocity_x +=
            g_tracking_beta * innovation_x / elapsed_seconds;
        g_velocity_y +=
            g_tracking_beta * innovation_y / elapsed_seconds;
        g_velocity_z +=
            g_tracking_beta * innovation_z / elapsed_seconds;
      }
    }

    g_last_observed_stamp = msg->header.stamp;
    has_current_observation = true;
  }

  if (g_track_valid && !has_current_observation &&
      (msg->header.stamp - g_last_observed_stamp).toSec() > g_track_timeout) {
    g_track_valid = false;
    g_track_id = -1;
  }

  const double predicted_position_x =
      g_position_x + g_velocity_x * g_prediction_time;
  const double predicted_position_y =
      g_position_y + g_velocity_y * g_prediction_time;
  const double predicted_position_z =
      g_position_z + g_velocity_z * g_prediction_time;

  ft_detector::Track track_message;
  track_message.header = msg->header;
  track_message.id = g_track_id;
  track_message.tracking = has_current_observation;

  track_message.position.x = g_position_x;
  track_message.position.y = g_position_y;
  track_message.position.z = g_position_z;

  track_message.velocity.x = g_velocity_x;
  track_message.velocity.y = g_velocity_y;
  track_message.velocity.z = g_velocity_z;

  track_message.position_predict.x = predicted_position_x;
  track_message.position_predict.y = predicted_position_y;
  track_message.position_predict.z = predicted_position_z;

  g_track_publisher.publish(track_message);

  visualization_msgs::Marker prediction_marker;
  prediction_marker.header = msg->header;
  prediction_marker.ns = "track";
  prediction_marker.id = 0;
  prediction_marker.type = visualization_msgs::Marker::SPHERE;
  prediction_marker.action =
      g_track_valid ? visualization_msgs::Marker::ADD
                    : visualization_msgs::Marker::DELETE;
  prediction_marker.pose.position =
      track_message.position_predict;
  prediction_marker.pose.orientation.w = 1.0;
  prediction_marker.scale.x = 0.05;
  prediction_marker.scale.y = 0.05;
  prediction_marker.scale.z = 0.05;
  prediction_marker.color.r = 1.0;
  prediction_marker.color.g = 0.0;
  prediction_marker.color.b = 0.0;
  prediction_marker.color.a = 1.0;
  g_marker_publisher.publish(prediction_marker);
}

int main(int argc, char** argv)
{
  
  ros::init(argc, argv, "tracker_node");
  ros::NodeHandle node_handle;

  ros::NodeHandle private_node_handle("~");

  private_node_handle.param(
      "track_alpha", g_tracking_alpha, g_tracking_alpha);
  private_node_handle.param(
      "track_beta", g_tracking_beta, g_tracking_beta);
  private_node_handle.param(
      "track_gate", g_association_gate, g_association_gate);
  private_node_handle.param(
      "track_predict_T", g_prediction_time, g_prediction_time);
  private_node_handle.param(
      "track_timeout", g_track_timeout, g_track_timeout);

  string detection_topic;
  string track_topic;
  string track_marker_topic;
  int message_queue_size = 1;

  private_node_handle.param(
      "detection_topic",
      detection_topic,
      string("/ft/detection"));
  private_node_handle.param(
      "track_topic", track_topic, string("/ft/track"));
  private_node_handle.param(
      "track_marker_topic",
      track_marker_topic,
      string("/ft/debug/marker"));
  private_node_handle.param(
      "message_queue_size", message_queue_size, 1);

  g_track_publisher =
      node_handle.advertise<ft_detector::Track>(
          track_topic, message_queue_size);
  g_marker_publisher =
      node_handle.advertise<visualization_msgs::Marker>(
          track_marker_topic, message_queue_size);
  ros::Subscriber detection_subscriber =
      node_handle.subscribe(
          detection_topic,
          message_queue_size,
          detectionCallback);

  ros::spin();
  return 0;
}
