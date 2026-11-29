# ROS 1 Noetic 装甲板视觉最终考核

本项目实现从 ROS bag 图像输入到装甲板检测、PnP 位姿、单目标跟踪、旋转目标预测和最终目标选择的感知链路。

同一套 PnP、TF、ROS 消息和跟踪代码支持以下两种检测模式：

- 传统 OpenCV：HSV 分割、灯条筛选和灯条配对。
- 神经网络：ONNX Runtime 加载 `armor.onnx`。

模式通过 YAML 切换，一条 launch 可同时启动检测、跟踪、目标选择和 RViz。

## 环境

已在以下环境验证：

| 项目 | 版本 |
|---|---|
| Ubuntu | 20.04 |
| ROS | Noetic 1.17.4 |
| OpenCV | 4.2.0 |
| ONNX Runtime | 1.21.0 |
| C++ | C++17 |

ROS 依赖：

```text
roscpp rospy cv_bridge image_transport sensor_msgs tf2 tf2_ros
geometry_msgs visualization_msgs dynamic_reconfigure
```

## 目录

```text
vision_final_test/
├── README.md
├── ai_usage.md
├── docs/
│   ├── traditional.png
│   ├── nn.png
│   └── rqt_graph.png
└── src/
    └── ft_detector/
        ├── cfg/Detector.cfg
        ├── config/
        │   ├── armor.onnx
        │   ├── detect.rviz
        │   └── ft_detector.yaml
        ├── launch/detect.launch
        ├── msg/
        │   ├── Detection.msg
        │   ├── Detections.msg
        │   ├── TargetSelect.msg
        │   └── Track.msg
        └── src/
            ├── image_node.cpp
            ├── nn_detector.cpp
            ├── nn_detector.h
            ├── onnx_probe.cpp
            ├── target_node.cpp
            └── tracker_node.cpp
```

## ONNX Runtime 安装

模型 `armor.onnx` 使用 ONNX IR 10 和 opset 22。ONNX Runtime 1.20 以下版本不能完整加载该模型，本项目固定使用 1.21.0。

可从 NuGet 安装：

```bash
mkdir -p /tmp/ort-install

curl -L -C - --fail \
  -o /tmp/ort-install/onnxruntime.nupkg \
  'https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime/1.21.0/microsoft.ml.onnxruntime.1.21.0.nupkg'

python3 -m zipfile \
  -e /tmp/ort-install/onnxruntime.nupkg \
  /tmp/ort-install/package

mkdir -p /usr/local/include/onnxruntime
cp /tmp/ort-install/package/build/native/include/*.h \
   /usr/local/include/onnxruntime/

cp /tmp/ort-install/package/runtimes/linux-x64/native/libonnxruntime.so \
   /usr/local/lib/libonnxruntime.so.1.21.0

ln -sf /usr/local/lib/libonnxruntime.so.1.21.0 \
       /usr/local/lib/libonnxruntime.so.1
ln -sf /usr/local/lib/libonnxruntime.so.1.21.0 \
       /usr/local/lib/libonnxruntime.so

ldconfig
```

## 构建

```bash
source /opt/ros/noetic/setup.bash
cd /root/ws
catkin_make --pkg ft_detector --force-cmake -DBUILD_ONNX_PROBE=ON
source /root/ws/devel/setup.bash
```

模型探针：

```bash
./devel/lib/ft_detector/onnx_probe \
  src/vision_final_test/src/ft_detector/config/armor.onnx
```

正常输出：

```text
input name: images
input shape: [1, 3, 480, 640]
output name: output0
output shape: [1, 21, 6300]
inference succeeded
```

## 运行

终端 1：

```bash
source /opt/ros/noetic/setup.bash
source /root/ws/devel/setup.bash
roslaunch ft_detector detect.launch
```

终端 2：

```bash
source /opt/ros/noetic/setup.bash
rosbag play --clock -l /root/ws/bags/blue_1.bag
```

红色数据：

```bash
rosbag play --clock -l '/root/ws/bags/red_1&3.bag'
```

一条 launch 同时启动：

```text
image_node
tracker_node
target_node
rviz
```

一次只播放一个 bag，避免 `/clock` 和相机话题互相覆盖。

## 模式切换

配置文件：

```text
src/ft_detector/config/ft_detector.yaml
```

传统模式：

```yaml
detector_mode: traditional
```

神经网络模式：

```yaml
detector_mode: nn
```

修改 YAML 后重新执行 `roslaunch`，不需要重新编译。

当前默认模式为：

```yaml
detector_mode: nn
```

## 主要参数

话题、队列长度和图像传输方式均可配置：

```yaml
image_topic: /hk_camera/image_raw
camera_info_topic: /hk_camera/camera_info
image_transport_hint: compressed
debug_image_topic: /ft/debug/image
detection_topic: /ft/detection
track_topic: /ft/track
track_marker_topic: /ft/debug/marker
target_topic: /ft/target
target_marker_topic: /ft/debug/target_markers
message_queue_size: 1
```

PnP 尺寸和坐标轴长度：

```yaml
small_armor_width: 0.120
small_armor_height: 0.125
large_armor_width: 0.235
large_armor_height: 0.127
pnp_axis_length: 0.05
```

跟踪参数：

```yaml
track_alpha: 0.2
track_beta: 0.003
track_gate: 1.0
track_predict_T: 0.1
track_timeout: 0.5
```

旋转目标参数：

```yaml
target_radius: 0.25
target_gate: 1.0
target_timeout: 0.8
target_predict_T: 0.2
target_phase_alpha: 0.5
target_omega_alpha: 0.3
target_center_gain: 0.15
target_velocity_gain: 0.10
target_armor_velocity_gain: 0.20
```

## 传统 OpenCV 识别

传统模式流程：

```text
压缩图像
→ 解码 BGR
→ HSV 转换
→ 红蓝颜色分割
→ 形态学去噪
→ 轮廓和旋转矩形
→ 灯条长宽比/填充率筛选
→ 同色灯条配对
→ 左上、右上、右下、左下四点
```

HSV、最小面积、配对高度差、垂直错位、角度差和间距均可从 YAML 与 dynamic_reconfigure 调整。

## 神经网络识别

### 输入

```text
名称：images
类型：float32
形状：[1, 3, 480, 640]
```

预处理步骤：

1. 按 `scale = min(640 / width, 480 / height)` 等比缩放。
2. 创建 640×480 画布，使用 BGR `(124, 124, 124)` 补边。
3. 将缩放图居中放入画布。
4. 保存 `horizontal_padding` 和 `vertical_padding`。
5. BGR 转 RGB。
6. 像素除以 255。
7. HWC 转 CHW。

角点还原：

```text
x_original = (x_model - horizontal_padding) / scale
y_original = (y_model - vertical_padding) / scale
```

### 输出

```text
名称：output0
类型：float32
形状：[1, 21, 6300]
```

每个候选有 21 个数值：

| 通道 | 含义 |
|---|---|
| 0 | 蓝色分数 |
| 1 | 红色分数 |
| 2 | 熄灭分数 |
| 3 | 其他类，忽略 |
| 4 | 哨兵编号分数 |
| 5 | 编号 1 分数 |
| 6 | 编号 2 分数 |
| 7 | 编号 3 分数 |
| 8 | 编号 4 分数 |
| 9 | 编号 5 分数 |
| 10 | 前哨站编号分数 |
| 11 | 基地编号分数 |
| 12 | 基地编号分数 |
| 13-14 | 左上角点 |
| 15-16 | 左下角点 |
| 17-18 | 右下角点 |
| 19-20 | 右上角点 |

模型角点顺序：

```text
左上、左下、右下、右上
```

PnP 顺序：

```text
左上、右上、右下、左下
```

转换关系：

```text
PnP[0] = 模型[0]
PnP[1] = 模型[3]
PnP[2] = 模型[2]
PnP[3] = 模型[1]
```

### 筛选和 NMS

```text
color_score >= 0.5
number_score >= 0.5
confidence = color_score × number_score
confidence >= 0.5
NMS IoU > 0.45 时删除重复候选
```

NMS 按综合置信度从高到低排序，只对颜色和编号相同的候选计算四点外接框 IoU。

## PnP 与 TF

图像点和物体点顺序均为：

```text
左上 → 右上 → 右下 → 左下
```

每块装甲板分别使用本体小尺寸和大尺寸执行 PnP，再比较重投影误差，选择更小的结果。

TF 父坐标系使用 `camera_info.header.frame_id`，子坐标系为：

```text
armor_<当前帧检测编号>
```

所有消息和 TF 均使用输入图像时间戳。

## 消息和话题

| 话题 | 类型 | 说明 |
|---|---|---|
| `/hk_camera/image_raw/compressed` | `sensor_msgs/CompressedImage` | 输入图像 |
| `/hk_camera/camera_info` | `sensor_msgs/CameraInfo` | 相机参数 |
| `/ft/debug/image` | `sensor_msgs/Image` | 检测框、四点和坐标轴 |
| `/ft/detection` | `ft_detector/Detections` | 当前帧装甲板 |
| `/ft/track` | `ft_detector/Track` | 单装甲板跟踪 |
| `/ft/debug/marker` | `visualization_msgs/Marker` | 跟踪预测 marker |
| `/ft/target` | `ft_detector/TargetSelect` | 旋转目标预测结果 |
| `/ft/debug/target_markers` | `visualization_msgs/MarkerArray` | 车体、当前装甲板和预测位置 |

传统模式：

```text
number = -1
confidence = 1.0
```

神经网络模式输出模型编号和综合置信度。

## 单装甲板跟踪

状态：

```text
[x, y, z, vx, vy, vz]
```

使用 Alpha-Beta Filter：

```text
位置修正系数 alpha = 0.2
速度修正系数 beta = 0.003
关联门限 gate = 1.0 m
提前量 T = 0.1 s
丢检超时 = 0.5 s
```

丢检时继续预测并发布 `tracking=false`。超过 0.5 秒后删除轨迹并发布 `id=-1`。

bag 时间回绕时清空旧轨迹，避免上一轮结束时间影响下一轮。

## 旋转目标建模

使用水平圆周简化模型：

```text
x = center_x + R × cos(phase)
y = center_y
z = center_z + R × sin(phase)
```

状态：

- 车体中心 `(center_x, center_y, center_z)`
- 旋转相位 `phase`
- 角速度 `angular_velocity`
- 车体平移速度
- 当前装甲板线性速度

模型假设：

- 装甲板中心近似位于围绕车体中心的水平圆上。
- 旋转半径固定，由 `target_radius` 配置。
- 只建模水平旋转，不估计车体俯仰和横滚。
- 相同颜色和车体中心门限内的检测才允许关联。
- 装甲板换面时允许切换到同一车辆附近的另一块装甲板。

相位差处理：

```text
delta_phase = atan2(sin(measured_phase - phase),
                    cos(measured_phase - phase))
```

目标节点输出两种预测：

- `position_predict`：按角速度预测的圆周位置。
- `position_predict_linear`：基础匀速模型预测位置。

短时遮挡继续预测。超过 `target_timeout` 后输出：

```text
valid = false
target_id = -1
```

`target_id` 由目标节点单独维护，不使用 `/ft/detection.id` 作为跨帧 ID。

RViz 中：

- 黄色：车体中心
- 绿色：当前装甲板
- 红色：圆周预测
- 蓝色：线性预测

## 传统与神经网络对比

以下两图使用同一张 `sample_1.jpg`。

传统 OpenCV：

![传统 OpenCV](docs/traditional.png)

传统模式识别出 `T1L` 和 `T2L`。

神经网络：

![神经网络](docs/nn.png)

神经网络模式识别出 `NN R#1 60%` 和 `NN R#3 88%`，并绘制模型输出四点框。

## 全链路性能

测试条件：

- `blue_1.bag`
- 1440×1080 输入
- RViz、tracker、target 同时运行
- 同时缓存 `message_queue_size=1`
- 每 100 帧计算一次平均和 P95

统计范围包括：

```text
图像转换
传统检测或 NN 推理
PnP
TF
消息构造和发布
调试图绘制和发布
```

实测代表值：

| 模式 | 平均单帧耗时 | P95 单帧耗时 |
|---|---:|---:|
| 传统 OpenCV | 12.3 ms | 14.9 ms |
| ONNX Runtime | 56.4 ms | 59.4 ms |

NN 模式中，`NN time` 实测约 49.4 至 49.8 ms，占完整单帧耗时的大部分。主要瓶颈是 ONNX Runtime 推理、输出解码和 NMS；PnP、TF 和消息发布约 6 至 7 ms。

日志示例：

```text
Pipeline latency mode=traditional count=100 avg=12.3167 ms p95=14.8854 ms
Pipeline latency mode=nn count=100 avg=56.3524 ms p95=59.3531 ms
```

未设置固定 CPU 耗时门槛。

## 节点连接图

![rqt_graph](docs/rqt_graph.png)

数据流：

```text
bag
→ image_node
→ /ft/detection
→ tracker_node → /ft/track
→ target_node  → /ft/target
```

调试图、跟踪 marker 和目标 marker 由 RViz 订阅。

## 已知问题

- 传统方法受光照、HSV 阈值和地面反光影响。
- 平面 PnP 在部分角度会出现旋转解翻转，TF 坐标轴偶尔跳动。
- 神经网络单帧耗时明显高于传统模式。
- 旋转目标模型使用固定半径和简化水平圆周假设。
- 连续切换可见装甲板时，相位和角速度会短暂跳变。
- `red_4.bag` 的相机 frame 是 `hk_camera_ca`，RViz Fixed Frame 需要相应修改。

## 提交

提交 tag：

```text
vision-final-test-submit
```

仓库不应包含：

```text
build/
devel/
日志
bag
```
