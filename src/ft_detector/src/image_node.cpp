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

using namespace cv;  
using namespace std;  

image_transport::Publisher g_pub;
sensor_msgs::CameraInfoConstPtr g_info;
ros::Publisher g_det_pub;

struct Bar {
  RotatedRect rect;
  Point2f c;
  float w, h, angle;
  bool red;
};  
Scalar g_blue_lo(85, 40, 60);
Scalar g_blue_hi(135, 255, 255);
int g_blue_min_area = 15;

Scalar g_red_lo1(0, 50, 140), g_red_hi1(30, 255, 255);
Scalar g_red_lo2(170, 50, 140), g_red_hi2(180, 255, 255);
int g_red_min_area = 20;

double g_pair_height_ratio = 0.4f;
double g_pair_dy_ratio = 0.5f;
double g_pair_angle_max = 10.0f;
double g_pair_dx_min = 1.8f;
double g_pair_dx_max = 8.6f;
double g_large_ratio = 3.9f;

float angleDiff(float a, float b)
{  
  float d = fabs(a - b);
  return d < 180.0f - d ? d : 180.0f - d;
}  

void findBars(const Mat& mask, bool red, vector<Bar>& out, double min_area)
{ 
  vector<vector<Point>> contours;
  findContours(mask.clone(), contours, RETR_EXTERNAL, CHAIN_APPROX_SIMPLE);

  for (const auto& c : contours) {
    if (contourArea(c) < min_area)
      continue;  

    RotatedRect r = minAreaRect(c);
    float w = r.size.width, h = r.size.height, a = r.angle;  
    if (w > h) {  
      swap(w, h);  
      a += 90.0f;  
    } 
    while (a >= 90.0f)  
      a -= 180.0f;  
    while (a < -90.0f) 
      a += 180.0f; 

    if (h / w < 2.0f)
      continue; 
    if (contourArea(c) / (w * h) < 0.3f)
      continue;  

    Bar b;
    b.rect = r;
    b.c = r.center;
    b.w = w;
    b.h = h;
    b.angle = a;
    b.red = red;
    out.push_back(b);
  } 
}  
struct Armor { 
  Rect box;
  bool red;
  bool large;
  Point2f pts[4];
};  

void barEnds(const Bar& b, Point2f& top, Point2f& bottom)
{
  Point2f p[4];
  b.rect.points(p);

  float e01 = norm(p[0] - p[1]);
  float e12 = norm(p[1] - p[2]);

  if (e01 < e12) {
    top = 0.5f * (p[0] + p[1]);
    bottom = 0.5f * (p[2] + p[3]);
  } else {
    top = 0.5f * (p[1] + p[2]);
    bottom = 0.5f * (p[3] + p[0]);
  }

  if (top.y > bottom.y) swap(top, bottom);
}

void pairBars(const vector<Bar>& bars, vector<Armor>& out)
{ 
  struct Cand { int i, j; float score; float ratio; };
  vector<Cand> cand;

  for (size_t i = 0; i < bars.size(); ++i) {
    for (size_t j = i + 1; j < bars.size(); ++j) {
      const Bar& a = bars[i];
      const Bar& b = bars[j];
      if (a.red != b.red)
        continue;

      float avg_h = 0.5f * (a.h + b.h);
      if (fabs(a.h - b.h) / avg_h > g_pair_height_ratio)
        continue;  
      if (fabs(a.c.y - b.c.y) > g_pair_dy_ratio * avg_h)
        continue;  
      if (angleDiff(a.angle, b.angle) > g_pair_angle_max)
        continue;  

      float dx = fabs(a.c.x - b.c.x);
      if (dx < g_pair_dx_min * avg_h || dx > g_pair_dx_max * avg_h)
        continue;  

      float lo = a.c.x < b.c.x ? a.c.x : b.c.x;
      float hi = a.c.x > b.c.x ? a.c.x : b.c.x;
      float mid_y = 0.5f * (a.c.y + b.c.y);
      bool crossed = false;
      for (size_t k = 0; k < bars.size(); ++k) {
        if (k == i || k == j) 
	    continue;
        if (bars[k].red != a.red) 
	    continue;
        if (bars[k].c.x > lo && bars[k].c.x < hi &&
            fabs(bars[k].c.y - mid_y) < avg_h) {
          crossed = true;
          break;
        }
      }
      if (crossed) 
	      continue;

      float ratio = dx / avg_h;
      float score = angleDiff(a.angle, b.angle)
                  + 0.5f * fabs(a.c.y - b.c.y) / avg_h
                  + fabs(ratio - 3.8f);
      cand.push_back({(int)i, (int)j, score, ratio});
    }
  }

  sort(cand.begin(), cand.end(),
       [](const Cand& x, const Cand& y) { return x.score < y.score; });

  vector<bool> used(bars.size(), false);
  for (const auto& c : cand) {
    if (used[c.i] || used[c.j]) 
	continue;
    used[c.i] = used[c.j] = true;

    Armor a;
    a.box = bars[c.i].rect.boundingRect() | bars[c.j].rect.boundingRect();
    a.red = bars[c.i].red;
    a.large = c.ratio >= g_large_ratio;
    
    const Bar& left = bars[c.i].c.x < bars[c.j].c.x ? bars[c.i] : bars[c.j];
    const Bar& right = bars[c.i].c.x < bars[c.j].c.x ? bars[c.j] : bars[c.i];

    Point2f lt, lb, rt, rb;
    barEnds(left, lt, lb);
    barEnds(right, rt, rb);

    a.pts[0] = lt;
    a.pts[1] = rt;
    a.pts[2] = rb;
    a.pts[3] = lb;

    out.push_back(a);
  }
}  



void infoCb(const sensor_msgs::CameraInfoConstPtr& msg)
{  
  g_info = msg;
  ROS_INFO_STREAM_ONCE("CameraInfo " << msg->width << "x" << msg->height
    << " frame=" << msg->header.frame_id
    << " fx=" << msg->K[0] << " fy=" << msg->K[4]
    << " cx=" << msg->K[2] << " cy=" << msg->K[5]
    << " D_size=" << msg->D.size());
} 

void imageCb(const sensor_msgs::ImageConstPtr& msg)
{  
  cv_bridge::CvImageConstPtr cv_ptr;
 
  try {
    cv_ptr = cv_bridge::toCvShare(msg, "bgr8");
  } catch (const cv_bridge::Exception& e) {
    ROS_ERROR("cv_bridge: %s", e.what());
    return;  
  }

  ROS_INFO_STREAM_ONCE("image " << cv_ptr->image.cols << "x" << cv_ptr->image.rows
    << " info_cached=" << (g_info ? "yes" : "no"));

  Mat debug = cv_ptr->image.clone();
  Mat hsv, blue_mask, red_mask, red1, red2;

  cvtColor(cv_ptr->image, hsv, COLOR_BGR2HSV);

  inRange(hsv, g_blue_lo, g_blue_hi, blue_mask);

  inRange(hsv, g_red_lo1, g_red_hi1, red1);
  inRange(hsv, g_red_lo2, g_red_hi2, red2);
  bitwise_or(red1, red2, red_mask);

  Mat k3 = getStructuringElement(MORPH_RECT, Size(3, 3));
  Mat k5 = getStructuringElement(MORPH_RECT, Size(5, 5));

  morphologyEx(blue_mask, blue_mask, MORPH_OPEN, k3);
  morphologyEx(blue_mask, blue_mask, MORPH_CLOSE, k5);
  morphologyEx(red_mask, red_mask, MORPH_OPEN, k3);
  morphologyEx(red_mask, red_mask, MORPH_CLOSE, k5);

  vector<Bar> bars;
  findBars(blue_mask, false, bars, g_blue_min_area);
  findBars(red_mask, true, bars, g_red_min_area);

  vector<Armor> armors;
  pairBars(bars, armors);

  vector<Point3f> obj_small = {
    Point3f(-0.060f, -0.0625f, 0),
    Point3f( 0.060f, -0.0625f, 0),
    Point3f( 0.060f,  0.0625f, 0),
    Point3f(-0.060f,  0.0625f, 0)
  };

  vector<Point3f> obj_large = {
    Point3f(-0.1175f, -0.0635f, 0),
    Point3f( 0.1175f, -0.0635f, 0),
    Point3f( 0.1175f,  0.0635f, 0),
    Point3f(-0.1175f,  0.0635f, 0)
  };

  
  Mat K, D;
  if (g_info) {
    K = Mat(3, 3, CV_64F, const_cast<double*>(g_info->K.data())).clone();
    D = Mat(g_info->D).clone();
  }

 

  ft_detector::Detections dets;
  dets.header = msg->header;

  int id = 0;
  for (auto& a : armors) {

        int armor_id = ++id;

	if (g_info) {
      	  vector<Point2f> img_pts(a.pts, a.pts + 4);
      	        Mat rvec_s, tvec_s, rvec_l, tvec_l;
      solvePnP(obj_small, img_pts, K, D, rvec_s, tvec_s, false, SOLVEPNP_IPPE);
      solvePnP(obj_large, img_pts, K, D, rvec_l, tvec_l, false, SOLVEPNP_IPPE);

      vector<Point2f> proj_s, proj_l;
      projectPoints(obj_small, rvec_s, tvec_s, K, D, proj_s);
      projectPoints(obj_large, rvec_l, tvec_l, K, D, proj_l);

      double err_s = norm(img_pts, proj_s, NORM_L2);
      double err_l = norm(img_pts, proj_l, NORM_L2);

      Mat rvec, tvec;
      if (err_s <= err_l) {
        a.large = false;
        rvec = rvec_s;
        tvec = tvec_s;
      } else {
        a.large = true;
        rvec = rvec_l;
        tvec = tvec_l;
      }

      ROS_INFO_STREAM_THROTTLE(0.5, "z=" << tvec.at<double>(2)
        << " err_s=" << err_s << " err_l=" << err_l
        << " large=" << a.large);
	 
      vector<Point3f> axis = {
      Point3f(0, 0, 0),
      Point3f(0.05f, 0, 0),
      Point3f(0, 0.05f, 0),
      Point3f(0, 0, 0.05f)
      };
      
      vector<Point2f> axis_img;
      
      projectPoints(axis, rvec, tvec, K, D, axis_img);
      line(debug, axis_img[0], axis_img[1], Scalar(0, 0, 255), 2);
      line(debug, axis_img[0], axis_img[2], Scalar(0, 255, 0), 2);
      line(debug, axis_img[0], axis_img[3], Scalar(255, 0, 0), 2);

            Mat R;
      Rodrigues(rvec, R);

      tf2::Matrix3x3 tf_R(
        R.at<double>(0,0), R.at<double>(0,1), R.at<double>(0,2),
        R.at<double>(1,0), R.at<double>(1,1), R.at<double>(1,2),
        R.at<double>(2,0), R.at<double>(2,1), R.at<double>(2,2));

      tf2::Quaternion q;
      tf_R.getRotation(q);
      q.normalize();

      geometry_msgs::TransformStamped tf_msg;
      tf_msg.header.stamp = msg->header.stamp;
      tf_msg.header.frame_id = g_info->header.frame_id;
      tf_msg.child_frame_id = "armor_" + to_string(armor_id);
      tf_msg.transform.translation.x = tvec.at<double>(0);
      tf_msg.transform.translation.y = tvec.at<double>(1);
      tf_msg.transform.translation.z = tvec.at<double>(2);
      tf_msg.transform.rotation.x = q.x();
      tf_msg.transform.rotation.y = q.y();
      tf_msg.transform.rotation.z = q.z();
      tf_msg.transform.rotation.w = q.w();

            ft_detector::Detection d;
      d.header = dets.header;
      d.id = armor_id;
      d.is_red = a.red;
      d.is_large_armor = a.large;
      d.pose.position.x = tvec.at<double>(0);
      d.pose.position.y = tvec.at<double>(1);
      d.pose.position.z = tvec.at<double>(2);
      d.pose.orientation.x = q.x();
      d.pose.orientation.y = q.y();
      d.pose.orientation.z = q.z();
      d.pose.orientation.w = q.w();
      dets.detections.push_back(d);

      static tf2_ros::TransformBroadcaster tf_broadcaster;
      tf_broadcaster.sendTransform(tf_msg);
	}  
   
    Scalar color = a.red ? Scalar(0, 0, 255) : Scalar(255, 0, 0);
    rectangle(debug, a.box, color, 2);
    string label = to_string(armor_id) + (a.large ? "L" : "S");
    putText(debug, label, Point(a.box.x, a.box.y - 5),
            FONT_HERSHEY_SIMPLEX, 0.7, color, 2);
  }

  for (const auto& b : bars) {
    Point2f p[4];
    b.rect.points(p);
    for (int i = 0; i < 4; ++i)
      line(debug, p[i], p[(i + 1) % 4],
           b.red ? Scalar(0, 0, 255) : Scalar(0, 255, 0), 1);
  }

  g_det_pub.publish(dets);

  g_pub.publish(*cv_bridge::CvImage(msg->header, "bgr8", debug).toImageMsg());
}

void reconfigureCb(ft_detector::DetectorConfig& config, uint32_t level)
{
  g_blue_lo = Scalar(config.blue_h_min, config.blue_s_min, config.blue_v_min);
  g_blue_hi = Scalar(config.blue_h_max, config.blue_s_max, config.blue_v_max);
  g_red_lo1 = Scalar(config.red_h1_min, config.red_s_min, config.red_v_min);
  g_red_hi1 = Scalar(config.red_h1_max, config.red_s_max, config.red_v_max);
  g_red_lo2 = Scalar(config.red_h2_min, config.red_s_min, config.red_v_min);
  g_red_hi2 = Scalar(config.red_h2_max, config.red_s_max, config.red_v_max);

  g_blue_min_area = config.blue_min_area;
  g_red_min_area = config.red_min_area;
  g_pair_angle_max = config.pair_angle_max;
  g_pair_dx_max = config.pair_dx_max;
}

int main(int argc, char** argv)
{
  ros::init(argc, argv, "image_node");
  ros::NodeHandle nh;

    ros::NodeHandle pnh("~");
  vector<int> v;

  if (pnh.getParam("blue_lo", v) && v.size() == 3)
    g_blue_lo = Scalar(v[0], v[1], v[2]);
  if (pnh.getParam("blue_hi", v) && v.size() == 3)
    g_blue_hi = Scalar(v[0], v[1], v[2]);
  if (pnh.getParam("red_lo1", v) && v.size() == 3)
    g_red_lo1 = Scalar(v[0], v[1], v[2]);
  if (pnh.getParam("red_hi1", v) && v.size() == 3)
    g_red_hi1 = Scalar(v[0], v[1], v[2]);
  if (pnh.getParam("red_lo2", v) && v.size() == 3)
    g_red_lo2 = Scalar(v[0], v[1], v[2]);
  if (pnh.getParam("red_hi2", v) && v.size() == 3)
    g_red_hi2 = Scalar(v[0], v[1], v[2]);

  pnh.param("blue_min_area", g_blue_min_area, 15);
  pnh.param("red_min_area", g_red_min_area, 20);
  pnh.param("pair_height_ratio", g_pair_height_ratio, 0.4);
  pnh.param("pair_dy_ratio", g_pair_dy_ratio, 0.5);
  pnh.param("pair_angle_max", g_pair_angle_max, 10.0);
  pnh.param("pair_dx_min", g_pair_dx_min, 1.8);
  pnh.param("pair_dx_max", g_pair_dx_max, 8.6);
  pnh.param("large_ratio", g_large_ratio, 3.9);

  image_transport::ImageTransport it(nh);

  g_pub = it.advertise("/ft/debug/image", 1);
  g_det_pub = nh.advertise<ft_detector::Detections>("/ft/detection", 1);

  image_transport::TransportHints hints("compressed", ros::TransportHints(), nh);
  image_transport::Subscriber sub_img =
  it.subscribe("/hk_camera/image_raw", 1, imageCb, hints);
  ros::Subscriber sub_info = nh.subscribe("/hk_camera/camera_info", 1, infoCb);
  dynamic_reconfigure::Server<ft_detector::DetectorConfig> server;
  server.setCallback(boost::bind(&reconfigureCb, _1, _2));

  ros::spin();
  return 0; 
}  
