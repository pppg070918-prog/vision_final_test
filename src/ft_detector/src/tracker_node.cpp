#include <ros/ros.h>
#include <ft_detector/Detections.h>
#include <ft_detector/Track.h>
#include <visualization_msgs/Marker.h>
#include <cmath>

ros::Publisher g_track_pub;
ros::Publisher g_marker_pub;

double g_alpha = 0.2;
double g_beta  = 0.003;
double g_T     = 0.1;
double g_gate  = 1.0;
double g_timeout = 0.5;

bool g_valid = false;
int g_id = -1;
int g_next_id = 1;

double g_px = 0, g_py = 0, g_pz = 0;
double g_vx = 0, g_vy = 0, g_vz = 0;

ros::Time g_last_stamp;
ros::Time g_last_seen;

void detectionCb(const ft_detector::DetectionsConstPtr& msg)
{
  double dt = 0.0;
  bool time_jump = false;

  if (!g_last_stamp.isZero()) {
  dt = (msg->header.stamp - g_last_stamp).toSec();
  if (dt < 0.0 || dt > 0.2) {
    time_jump = true;
  }
}

if (time_jump) {
  g_valid = false;
  g_id = -1;

  g_px = g_py = g_pz = 0.0;
  g_vx = g_vy = g_vz = 0.0;
  g_last_seen = ros::Time();

  dt = 0.0;
}

g_last_stamp = msg->header.stamp;

  if (g_valid && dt > 0.0) {
    g_px += g_vx * dt;
    g_py += g_vy * dt;
    g_pz += g_vz * dt;
  }

  int best = -1;
  double best_dist = 1e9;

  if (!g_valid) {
    if (!msg->detections.empty())
      best = 0;
  } else {
    for (size_t i = 0; i < msg->detections.size(); ++i) {
      const auto& d = msg->detections[i];
      double dx = d.pose.position.x - g_px;
      double dy = d.pose.position.y - g_py;
      double dz = d.pose.position.z - g_pz;
      double dist = sqrt(dx * dx + dy * dy + dz * dz);
      if (dist < best_dist) {
        best_dist = dist;
        best = (int)i;
      }
    }
  }

  bool tracking = false;

  if (best >= 0 && (!g_valid || best_dist < g_gate)) {
    const auto& d = msg->detections[best];

    if (!g_valid) {
      g_px = d.pose.position.x;
      g_py = d.pose.position.y;
      g_pz = d.pose.position.z;
      g_vx = g_vy = g_vz = 0.0;
      g_valid = true;
      g_id = g_next_id++;
    } else {
      double rx = d.pose.position.x - g_px;
      double ry = d.pose.position.y - g_py;
      double rz = d.pose.position.z - g_pz;

      g_px += g_alpha * rx;
      g_py += g_alpha * ry;
      g_pz += g_alpha * rz;

      if (dt > 1e-4) {
        g_vx += g_beta * rx / dt;
        g_vy += g_beta * ry / dt;
        g_vz += g_beta * rz / dt;
      }
    }

    g_last_seen = msg->header.stamp;
    tracking = true;
  }

  if (g_valid && !tracking &&
      (msg->header.stamp - g_last_seen).toSec() > g_timeout) {
    g_valid = false;
    g_id = -1;
  }

  double px_pred = g_px + g_vx * g_T;
  double py_pred = g_py + g_vy * g_T;
  double pz_pred = g_pz + g_vz * g_T;

  ft_detector::Track out;
  out.header = msg->header;
  out.id = g_id;
  out.tracking = tracking;

  out.position.x = g_px;
  out.position.y = g_py;
  out.position.z = g_pz;

  out.velocity.x = g_vx;
  out.velocity.y = g_vy;
  out.velocity.z = g_vz;

  out.position_predict.x = px_pred;
  out.position_predict.y = py_pred;
  out.position_predict.z = pz_pred;

  g_track_pub.publish(out);

  visualization_msgs::Marker m;
  m.header = msg->header;
  m.ns = "track";
  m.id = 0;
  m.type = visualization_msgs::Marker::SPHERE;
  m.action = g_valid ? visualization_msgs::Marker::ADD
                     : visualization_msgs::Marker::DELETE;
  m.pose.position = out.position_predict;
  m.pose.orientation.w = 1.0;
  m.scale.x = m.scale.y = m.scale.z = 0.05;
  m.color.r = 1.0;
  m.color.g = 0.0;
  m.color.b = 0.0;
  m.color.a = 1.0;
  g_marker_pub.publish(m);
}

int main(int argc, char** argv)
{
  
  ros::init(argc, argv, "tracker_node");
  ros::NodeHandle nh;

  ros::NodeHandle pnh("~");

  pnh.param("track_alpha", g_alpha, g_alpha);
  pnh.param("track_beta", g_beta, g_beta);
  pnh.param("track_gate", g_gate, g_gate);
  pnh.param("track_predict_T", g_T, g_T);
  pnh.param("track_timeout", g_timeout, g_timeout);

  g_track_pub = nh.advertise<ft_detector::Track>("/ft/track", 1);
  g_marker_pub = nh.advertise<visualization_msgs::Marker>("/ft/debug/marker", 1);
  ros::Subscriber sub = nh.subscribe("/ft/detection", 1, detectionCb);

  ros::spin();
  return 0;
}
