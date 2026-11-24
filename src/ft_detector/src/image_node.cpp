#include <ros/ros.h>  
#include <sensor_msgs/Image.h> 
#include <sensor_msgs/CameraInfo.h> 
#include <cv_bridge/cv_bridge.h>    // ROS 图像与 Mat 转换
#include <image_transport/image_transport.h>  // 图像传输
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

image_transport::Publisher g_pub;  // 调试图像发布者
sensor_msgs::CameraInfoConstPtr g_info;  // 缓存最新相机内参
ros::Publisher g_det_pub;

struct Bar {  // 灯条结构体
  RotatedRect rect;  // 灯条的最小外接旋转矩形
  Point2f c;        // 灯条中心点
  float w, h, angle;     // 短边、长边、角度
  bool red;  //true 红色 false 蓝色
};  

//蓝红色HSV上下限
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

float angleDiff(float a, float b)  // 算两个角度的最小差值
{  
  float d = fabs(a - b);     //取绝对差
  return d < 180.0f - d ? d : 180.0f - d;     //折算到 0~90 度
}  

void findBars(const Mat& mask, bool red, vector<Bar>& out, double min_area)  // 从掩膜提取灯条
{ 
  vector<vector<Point>> contours;      //轮廓
  findContours(mask.clone(), contours, RETR_EXTERNAL, CHAIN_APPROX_SIMPLE);  // 只找最外层轮廓

  for (const auto& c : contours) {  // 遍历轮廓
    if (contourArea(c) < min_area)  //面积低于 min_area 的不要
      continue;  

    RotatedRect r = minAreaRect(c);  // 求最小外接旋转矩形
    float w = r.size.width, h = r.size.height, a = r.angle;  
    if (w > h) {  
      swap(w, h);  
      a += 90.0f;  
    } 
    while (a >= 90.0f)  
      a -= 180.0f;  
    while (a < -90.0f) 
      a += 180.0f; 

    if (h / w < 2.0f)  // 长宽比不够细长
      continue; 
    if (contourArea(c) / (w * h) < 0.3f)  // 填充率太低
      continue;  

    Bar b;  // 新建灯条对象
    b.rect = r;  // 保存旋转矩形
    b.c = r.center;  // 保存中心点
    b.w = w;  // 保存短边
    b.h = h;  // 保存长边
    b.angle = a;  // 保存归一化角度
    b.red = red;  // 保存颜色标记
    out.push_back(b);  // 加入灯条列表
  } 
}  

//装甲板
struct Armor { 
  Rect box;  // 装甲板外接矩形
  bool red;  // 颜色标记
  bool large;  // 是否大装甲板
  Point2f pts[4];  // 左上、右上、右下、左下
};  

void barEnds(const Bar& b, Point2f& top, Point2f& bottom)
{
  Point2f p[4];
  b.rect.points(p);

  float e01 = norm(p[0] - p[1]);  // p0-p1 的边长
  float e12 = norm(p[1] - p[2]);  // p1-p2 的边长

  if (e01 < e12) {  // p0-p1 是短边
    top = 0.5f * (p[0] + p[1]);
    bottom = 0.5f * (p[2] + p[3]);
  } else {  // p1-p2 是短边
    top = 0.5f * (p[1] + p[2]);
    bottom = 0.5f * (p[3] + p[0]);
  }

  if (top.y > bottom.y) swap(top, bottom);  // 保证 top 在上
}

void pairBars(const vector<Bar>& bars, vector<Armor>& out)  // 把灯条配对成装甲板
{ 
  struct Cand { int i, j; float score; float ratio; };  // 候选配对结构
  vector<Cand> cand;  // 保存所有候选

  for (size_t i = 0; i < bars.size(); ++i) {  // 第一根灯条
    for (size_t j = i + 1; j < bars.size(); ++j) {  // 第二根灯条
      const Bar& a = bars[i];  // 引用第一根灯条
      const Bar& b = bars[j];  // 引用第二根灯条
      if (a.red != b.red)  // 颜色不同
        continue;    //不能配对

      float avg_h = 0.5f * (a.h + b.h);  // 两根灯条的平均高度
      if (fabs(a.h - b.h) / avg_h > g_pair_height_ratio)  // 高度差太大
        continue;  
      if (fabs(a.c.y - b.c.y) > g_pair_dy_ratio * avg_h)  // y 方向错位太大
        continue;  
      if (angleDiff(a.angle, b.angle) > g_pair_angle_max)  // 角度差太大
        continue;  

      float dx = fabs(a.c.x - b.c.x);  // 两根灯条的水平间距
      if (dx < g_pair_dx_min * avg_h || dx > g_pair_dx_max * avg_h)  // 间距不在合理范围
        continue;  

      float lo = a.c.x < b.c.x ? a.c.x : b.c.x;  // 配对左端的 x
      float hi = a.c.x > b.c.x ? a.c.x : b.c.x;  // 配对右端的x
      float mid_y = 0.5f * (a.c.y + b.c.y);  // 配对中心的 y
      bool crossed = false;  // 中间是否隔着别的灯条
      for (size_t k = 0; k < bars.size(); ++k) {  // 检查第三根灯条
        if (k == i || k == j) 
	    continue;  // 跳过配对的两根
        if (bars[k].red != a.red) 
	    continue;  // 只看同色灯条
        if (bars[k].c.x > lo && bars[k].c.x < hi &&  // 落在两根灯条之间
            fabs(bars[k].c.y - mid_y) < avg_h) {  // 而且高度接近
          crossed = true;  // 说明跨板了
          break;  // 不用继续找
        }  // 第三根灯条判断结束
      }  // 第三根灯条循环结束
      if (crossed) 
	      continue;  // 中间隔着灯条，不能配对

      float ratio = dx / avg_h;  // 间距与灯条高度的比值
      float score = angleDiff(a.angle, b.angle)  // 角度差评分
                  + 0.5f * fabs(a.c.y - b.c.y) / avg_h  // y 错位评分
                  + fabs(ratio - 3.8f);  // 间距比偏离评分
      cand.push_back({(int)i, (int)j, score, ratio});  // 记录候选配对
    }  // 第二根灯条循环结束
  }  // 第一根灯条循环结束

  sort(cand.begin(), cand.end(),  // 按评分排序
       [](const Cand& x, const Cand& y) { return x.score < y.score; });  // 分低者优先

  vector<bool> used(bars.size(), false);  // 标记灯条是否已使用
  for (const auto& c : cand) {  // 遍历候选配对
    if (used[c.i] || used[c.j]) 
	continue;  // 任意一根已用过
    used[c.i] = used[c.j] = true;  // 标记两根灯条已使用

    Armor a;  // 新建装甲板对象
    a.box = bars[c.i].rect.boundingRect() | bars[c.j].rect.boundingRect();  // 合并两个灯条矩形
    a.red = bars[c.i].red;  // 继承颜色
    a.large = c.ratio >= g_large_ratio;  // 暂定分界，最终用 PnP 的三维宽度确认
    
    const Bar& left = bars[c.i].c.x < bars[c.j].c.x ? bars[c.i] : bars[c.j];  // 左边灯条
    const Bar& right = bars[c.i].c.x < bars[c.j].c.x ? bars[c.j] : bars[c.i];  // 右边灯条

    Point2f lt, lb, rt, rb;
    barEnds(left, lt, lb);
    barEnds(right, rt, rb);

    a.pts[0] = lt;  // 左上
    a.pts[1] = rt;  // 右上
    a.pts[2] = rb;  // 右下
    a.pts[3] = lb;  // 左下

    out.push_back(a);  // 加入装甲板列表
  }  // 候选配对遍历结束
}  



void infoCb(const sensor_msgs::CameraInfoConstPtr& msg)  // 相机内参回调
{  
  g_info = msg;  // 缓存最新内参
  ROS_INFO_STREAM_ONCE("CameraInfo " << msg->width << "x" << msg->height  // 打印图像尺寸
    << " frame=" << msg->header.frame_id  // 打印相机坐标系
    << " fx=" << msg->K[0] << " fy=" << msg->K[4]  // 打印焦距
    << " cx=" << msg->K[2] << " cy=" << msg->K[5]  // 打印主点
    << " D_size=" << msg->D.size());  // 打印畸变系数个数
} 

void imageCb(const sensor_msgs::ImageConstPtr& msg)  // 图像回调
{  
  cv_bridge::CvImageConstPtr cv_ptr;  // 保存转换后的图像
 
  try {  // 捕获转换异常
    cv_ptr = cv_bridge::toCvShare(msg, "bgr8");  // 共享内存转成 BGR 图像
  } catch (const cv_bridge::Exception& e) {  // 转换失败
    ROS_ERROR("cv_bridge: %s", e.what());  // 打印错误
    return;  
  }  // try-catch 结束

  ROS_INFO_STREAM_ONCE("image " << cv_ptr->image.cols << "x" << cv_ptr->image.rows  // 打印图像宽高
    << " info_cached=" << (g_info ? "yes" : "no"));  // 打印内参缓存状态

  Mat debug = cv_ptr->image.clone();  // 克隆一张图画框
  Mat hsv, blue_mask, red_mask, red1, red2;  // HSV 和颜色掩膜

  cvtColor(cv_ptr->image, hsv, COLOR_BGR2HSV);  // BGR 转 HSV

  inRange(hsv, g_blue_lo, g_blue_hi, blue_mask);  // 提取蓝色区域

  inRange(hsv, g_red_lo1, g_red_hi1, red1);  // 提取红色第一段
  inRange(hsv, g_red_lo2, g_red_hi2, red2);  // 提取红色第二段
  bitwise_or(red1, red2, red_mask);  // 合并两段红色掩膜

  Mat k3 = getStructuringElement(MORPH_RECT, Size(3, 3));  // 3×3 形态学核
  Mat k5 = getStructuringElement(MORPH_RECT, Size(5, 5));  // 5×5 形态学核

  morphologyEx(blue_mask, blue_mask, MORPH_OPEN, k3);  // 蓝色开运算去噪
  morphologyEx(blue_mask, blue_mask, MORPH_CLOSE, k5);  // 蓝色闭运算补断口
  morphologyEx(red_mask, red_mask, MORPH_OPEN, k3);  // 红色开运算去噪
  morphologyEx(red_mask, red_mask, MORPH_CLOSE, k5);  // 红色闭运算补断口

  vector<Bar> bars;  // 保存所有灯条
  findBars(blue_mask, false, bars, g_blue_min_area);  // 提取蓝色灯条，远处小灯条放宽到 15，不然框会跳
  findBars(red_mask, true, bars, g_red_min_area);  // 提取红色灯条

  vector<Armor> armors;  // 保存配对后的装甲板
  pairBars(bars, armors);  // 灯条配对

  vector<Point3f> obj_small = {  // 小装甲板物体点，单位米
    Point3f(-0.060f, -0.0625f, 0),  // 左上
    Point3f( 0.060f, -0.0625f, 0),  // 右上
    Point3f( 0.060f,  0.0625f, 0),  // 右下
    Point3f(-0.060f,  0.0625f, 0)   // 左下
  };

  vector<Point3f> obj_large = {  // 大装甲板物体点，单位米
    Point3f(-0.1175f, -0.0635f, 0),  // 左上
    Point3f( 0.1175f, -0.0635f, 0),  // 右上
    Point3f( 0.1175f,  0.0635f, 0),  // 右下
    Point3f(-0.1175f,  0.0635f, 0)   // 左下
  };

  static vector<Armor> last_armors;  // 上一帧的装甲板
  
  Mat K, D;  // 相机内参和畸变系数
  if (g_info) {  // 内参已经缓存
    K = Mat(3, 3, CV_64F, const_cast<double*>(g_info->K.data())).clone();  // 3×3 相机内参
    D = Mat(g_info->D).clone();  // 畸变系数
  }

  static ros::Time last_seen;  // 上一次检测到目标的时间
  double dt = (msg->header.stamp - last_seen).toSec();  // 距离上次检测的时间
  if (!armors.empty()) {  // 本帧有检测结果
    last_armors = armors;  // 更新缓存
    last_seen = msg->header.stamp;  // 更新时间
  } else if (!last_armors.empty() && dt >= 0.0 && dt < 0.5) {  // 短暂丢失且不到 0.5 秒
    armors = last_armors;  // 保持上一帧的框，避免闪烁
  }  // 保持逻辑结束

  ft_detector::Detections dets;  // 当前帧所有检测
  dets.header = msg->header;  // 用图像时间戳和相机 frame

  int id = 0;  // 当前帧的装甲板编;号
  for (auto& a : armors) {  // 遍历每块装甲板

        int armor_id = ++id;   //当前的装甲板编号

	if (g_info) {  // 有内参才解算
      	  vector<Point2f> img_pts(a.pts, a.pts + 4);  // 四个灯条端点
      	        Mat rvec_s, tvec_s, rvec_l, tvec_l;  // 小/大两种解
      solvePnP(obj_small, img_pts, K, D, rvec_s, tvec_s, false, SOLVEPNP_IPPE);  // 小尺寸
      solvePnP(obj_large, img_pts, K, D, rvec_l, tvec_l, false, SOLVEPNP_IPPE);  // 大尺寸

      vector<Point2f> proj_s, proj_l;  // 两种尺寸的重投影点
      projectPoints(obj_small, rvec_s, tvec_s, K, D, proj_s);  // 小尺寸重投影
      projectPoints(obj_large, rvec_l, tvec_l, K, D, proj_l);  // 大尺寸重投影

      double err_s = norm(img_pts, proj_s, NORM_L2);  // 小尺寸误差
      double err_l = norm(img_pts, proj_l, NORM_L2);  // 大尺寸误差

      Mat rvec, tvec;  // 最终选中的位姿
      if (err_s <= err_l) {  // 小尺寸更贴合
        a.large = false;  // 判为小装甲板
        rvec = rvec_s;
        tvec = tvec_s;
      } else {  // 大尺寸更贴合
        a.large = true;  // 判为大装甲板
        rvec = rvec_l;
        tvec = tvec_l;
      }

      ROS_INFO_STREAM_THROTTLE(0.5, "z=" << tvec.at<double>(2)
        << " err_s=" << err_s << " err_l=" << err_l
        << " large=" << a.large);  // 打印距离和两种误差     
	 
      vector<Point3f> axis = {  // 坐标轴：原点、X、Y、Z
      Point3f(0, 0, 0),  // 原点
      Point3f(0.05f, 0, 0),  // X 轴，5 cm
      Point3f(0, 0.05f, 0),  // Y 轴，5 cm
      Point3f(0, 0, 0.05f)  // Z 轴，5 cm
      };
      
      vector<Point2f> axis_img;  // 投影后的像素坐标
      
      projectPoints(axis, rvec, tvec, K, D, axis_img);  // 把坐标轴投回图像
      line(debug, axis_img[0], axis_img[1], Scalar(0, 0, 255), 2);  // X 轴红色
      line(debug, axis_img[0], axis_img[2], Scalar(0, 255, 0), 2);  // Y 轴绿色
      line(debug, axis_img[0], axis_img[3], Scalar(255, 0, 0), 2);  // Z 轴蓝色

            Mat R;  // 旋转矩阵
      Rodrigues(rvec, R);  // 旋转向量转旋转矩阵

      tf2::Matrix3x3 tf_R(  // 转成 tf2 的矩阵
        R.at<double>(0,0), R.at<double>(0,1), R.at<double>(0,2),
        R.at<double>(1,0), R.at<double>(1,1), R.at<double>(1,2),
        R.at<double>(2,0), R.at<double>(2,1), R.at<double>(2,2));

      tf2::Quaternion q;  // 四元数
      tf_R.getRotation(q);  // 矩阵转四元数
      q.normalize();  // 归一化

      geometry_msgs::TransformStamped tf_msg;  // TF 消息
      tf_msg.header.stamp = msg->header.stamp;  // 用图像时间戳
      tf_msg.header.frame_id = g_info->header.frame_id;  // 父坐标系：相机
      tf_msg.child_frame_id = "armor_" + to_string(armor_id);  // 子坐标系：装甲板
      tf_msg.transform.translation.x = tvec.at<double>(0);  // x，米
      tf_msg.transform.translation.y = tvec.at<double>(1);  // y，米
      tf_msg.transform.translation.z = tvec.at<double>(2);  // z，米
      tf_msg.transform.rotation.x = q.x();  // 四元数 x
      tf_msg.transform.rotation.y = q.y();  // 四元数 y
      tf_msg.transform.rotation.z = q.z();  // 四元数 z
      tf_msg.transform.rotation.w = q.w();  // 四元数 w

            ft_detector::Detection d;  // 单个装甲板
      d.header = dets.header;  // 图像时间戳
      d.id = armor_id;  // 当前帧编号
      d.is_red = a.red;  // 红/蓝
      d.is_large_armor = a.large;  // 大/小
      d.pose.position.x = tvec.at<double>(0);  // x，米
      d.pose.position.y = tvec.at<double>(1);  // y，米
      d.pose.position.z = tvec.at<double>(2);  // z，米
      d.pose.orientation.x = q.x();  // 四元数 x
      d.pose.orientation.y = q.y();  // 四元数 y
      d.pose.orientation.z = q.z();  // 四元数 z
      d.pose.orientation.w = q.w();  // 四元数 w
      dets.detections.push_back(d);  // 加入本帧结果

      static tf2_ros::TransformBroadcaster tf_broadcaster;  // 只创建一次
      tf_broadcaster.sendTransform(tf_msg);  // 发布 TF
	}  
   
    Scalar color = a.red ? Scalar(0, 0, 255) : Scalar(255, 0, 0);  // 红色板红框，蓝色板蓝框
    rectangle(debug, a.box, color, 2);  // 画装甲板外框
    string label = to_string(armor_id) + (a.large ? "L" : "S");  // 生成编号和大小标签
    putText(debug, label, Point(a.box.x, a.box.y - 5),  // 在框左上角画标签
            FONT_HERSHEY_SIMPLEX, 0.7, color, 2);  // 字体、大小、颜色、线宽
  }  // 装甲板遍历结束

  for (const auto& b : bars) {  // 遍历每根灯条
    Point2f p[4];  // 保存旋转矩形的四个顶点
    b.rect.points(p);  // 取出四个顶点
    for (int i = 0; i < 4; ++i)  // 依次连接四个顶点
      line(debug, p[i], p[(i + 1) % 4],  // 画灯条边框
           b.red ? Scalar(0, 0, 255) : Scalar(0, 255, 0), 1);  // 红灯条红色，蓝灯条绿色
  }  // 灯条遍历结束

  g_det_pub.publish(dets);  // 发布 /ft/detection

  g_pub.publish(*cv_bridge::CvImage(msg->header, "bgr8", debug).toImageMsg());  // 发布调试图
}  // imageCb 结束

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

int main(int argc, char** argv)  // 主函数
{
  ros::init(argc, argv, "image_node");  // 初始化 ROS 节点
  ros::NodeHandle nh;  // 创建节点句柄

    ros::NodeHandle pnh("~");  // 节点私有命名空间
  vector<int> v;  // 临时保存三元组

  if (pnh.getParam("blue_lo", v) && v.size() == 3)
    g_blue_lo = Scalar(v[0], v[1], v[2]);  // 读蓝色下限
  if (pnh.getParam("blue_hi", v) && v.size() == 3)
    g_blue_hi = Scalar(v[0], v[1], v[2]);  // 读蓝色上限
  if (pnh.getParam("red_lo1", v) && v.size() == 3)
    g_red_lo1 = Scalar(v[0], v[1], v[2]);
  if (pnh.getParam("red_hi1", v) && v.size() == 3)
    g_red_hi1 = Scalar(v[0], v[1], v[2]);
  if (pnh.getParam("red_lo2", v) && v.size() == 3)
    g_red_lo2 = Scalar(v[0], v[1], v[2]);
  if (pnh.getParam("red_hi2", v) && v.size() == 3)
    g_red_hi2 = Scalar(v[0], v[1], v[2]);

  pnh.param("blue_min_area", g_blue_min_area, 15);  // 蓝色最小面积
  pnh.param("red_min_area", g_red_min_area, 20);
  pnh.param("pair_height_ratio", g_pair_height_ratio, 0.4);
  pnh.param("pair_dy_ratio", g_pair_dy_ratio, 0.5);
  pnh.param("pair_angle_max", g_pair_angle_max, 10.0);
  pnh.param("pair_dx_min", g_pair_dx_min, 1.8);
  pnh.param("pair_dx_max", g_pair_dx_max, 8.6);
  pnh.param("large_ratio", g_large_ratio, 3.9);

  image_transport::ImageTransport it(nh);  // 创建图像传输对象

  g_pub = it.advertise("/ft/debug/image", 1);  // 发布调试图像
  g_det_pub = nh.advertise<ft_detector::Detections>("/ft/detection", 1);

  image_transport::TransportHints hints("compressed", ros::TransportHints(), nh);  // 指定压缩传输
  image_transport::Subscriber sub_img =  // 创建图像订阅者
  it.subscribe("/hk_camera/image_raw", 1, imageCb, hints);  // 订阅压缩图像
  ros::Subscriber sub_info = nh.subscribe("/hk_camera/camera_info", 1, infoCb);  // 订阅相机内参
  dynamic_reconfigure::Server<ft_detector::DetectorConfig> server;
  server.setCallback(boost::bind(&reconfigureCb, _1, _2));

  ros::spin();  // 循环处理回调
  return 0; 
}  
