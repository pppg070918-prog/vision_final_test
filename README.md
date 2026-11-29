# ROS 1 Noetic 装甲板视觉最终考核

本项目实现从 ROS bag 图像到装甲板检测、PnP、跟踪和提前量预测的感知链路。传统 OpenCV 与神经网络模式共用同一套 PnP、TF、消息和跟踪代码，可通过 YAML 切换。

## 环境与后端

- Ubuntu 20.04
- ROS Noetic
- OpenCV 4.2.0
- C++17
- ONNX Runtime C++ 1.21.0

模型 `armor.onnx` 使用 ONNX IR 10、opset 22，必须使用 ONNX Runtime 1.20 或更高版本。

ONNX Runtime 安装：

```bash
curl -L -C - --fail \
  -o /tmp/onnxruntime.nupkg \
  'https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime/1.21.0/microsoft.ml.onnxruntime.1.21.0.nupkg'

python3 -m zipfile -e /tmp/onnxruntime.nupkg /tmp/onnxruntime-package

mkdir -p /usr/local/include/onnxruntime
cp /tmp/onnxruntime-package/build/native/include/*.h \
   /usr/local/include/onnxruntime/
cp /tmp/onnxruntime-package/runtimes/linux-x64/native/libonnxruntime.so \
   /usr/local/lib/libonnxruntime.so.1.21.0
ln -sf /usr/local/lib/libonnxruntime.so.1.21.0 \
       /usr/local/lib/libonnxruntime.so.1
ln -sf /usr/local/lib/libonnxruntime.so.1.21.0 \
       /usr/local/lib/libonnxruntime.so
ldconfig
```

## 构建与运行

```bash
source /opt/ros/noetic/setup.bash
cd /root/ws
catkin_make --pkg ft_detector --force-cmake -DBUILD_ONNX_PROBE=ON
source /root/ws/devel/setup.bash
```

启动检测、跟踪和 RViz：

```bash
roslaunch ft_detector detect.launch
```

播放 bag：

```bash
rosbag play --clock -l /root/ws/bags/blue_1.bag
```

红色数据使用：

```bash
rosbag play --clock -l '/root/ws/bags/red_1&3.bag'
```

模式切换在 `src/ft_detector/config/ft_detector.yaml`：

```yaml
detector_mode: traditional
# detector_mode: nn
```

修改后重新 `roslaunch`，不需要重新编译。

## 模型预处理

模型输入：

```text
images
float32
[1, 3, 480, 640]
```

预处理步骤：

1. 按 `scale = min(640/w, 480/h)` 等比缩放。
2. 放入 640×480 画布并居中补边，补边值 124。
3. BGR 转 RGB，像素除以 255。
4. HWC 转为 CHW，组成 `[1,3,480,640]`。
5. 保存 `scale`、`pad_x`、`pad_y`，用于还原角点。

还原公式：

```text
x_original = (x_model - pad_x) / scale
y_original = (y_model - pad_y) / scale
```

## 模型输出

模型固定输出：

```text
output0
float32
[1, 21, 6300]
```

`6300` 是这个模型固定的候选数量，不是 PDF 额外规定的值。6300 个候选中的每一个都有 21 个数值：

| 通道 | 含义 |
|---|---|
| 0-2 | 蓝、红、熄灭分数 |
| 3 | 其他类，忽略 |
| 4-12 | 装甲板编号分数 |
| 13-20 | 四角点 `(x,y)` |

编号通道依次为哨兵、1、2、3、4、5、前哨站、基地、基地。

模型角点顺序是：

```text
左上、左下、右下、右上
```

PnP 需要：

```text
左上、右上、右下、左下
```

两者不同，**必须转换**：

```text
PnP[0] = 模型[0]  // 左上
PnP[1] = 模型[3]  // 右上
PnP[2] = 模型[2]  // 右下
PnP[3] = 模型[1]  // 左下
```

如果不转换，图像点和物体点对应错误，PnP 位姿会严重错误。当前代码已在 `nn_detector.cpp` 中完成转换。

## 筛选与去重

```text
颜色分数 >= 0.5
编号分数 >= 0.5
综合置信度 = 颜色分数 × 编号分数
综合置信度 >= 0.5
NMS IoU > 0.45 时删除重复候选
```

NMS 先按置信度从高到低排序，保留最高分候选，再删除与其颜色、编号相同且四点外接框重叠过高的候选。

## 输出话题

| 话题 | 说明 |
|---|---|
| `/ft/debug/image` | 检测框、四点和 PnP 坐标轴 |
| `/ft/detection` | 装甲板位置、姿态、编号和置信度 |
| `/ft/track` | 单目标跟踪及 `T=0.1 s` 提前量 |
| `/ft/debug/marker` | RViz 中的预测位置 marker |

传统模式输出 `number=-1`、`confidence=1.0`；神经网络模式输出模型编号和综合置信度。

## 传统与神经网络同画面对比

两张图使用同一张 `sample_1.jpg`。

传统 OpenCV 模式：

![传统 OpenCV 模式](docs/traditional.png)

神经网络模式：

![神经网络模式](docs/nn.png)

传统模式识别出 `T1L`、`T2L`。神经网络模式识别出 `NN R#1 60%`、`NN R#3 88%`，并绘制模型输出的四点框。

## 单帧耗时

神经网络处理范围包括预处理、推理、输出解码和 NMS。

在 1440×1080 输入、2 个 CPU intra-op 线程下，预热后的平均耗时约为：

```text
45.9 ms/帧
```

同时运行 RViz、tracker 和 bag 时，该阶段约 58 至 68 ms，输出频率约 12 至 13 Hz。未设置固定 CPU 耗时门槛。

## 已知问题

- 传统方法受光照、HSV 阈值和地面反光影响。
- 平面 PnP 在部分角度可能出现旋转解翻转，TF 坐标轴偶尔跳动。
- 神经网络检测频率低于传统方法。
- 使用 `red_4.bag` 时 RViz Fixed Frame 应改为 `hk_camera_ca`。

## 旋转目标建模与目标选择

本部分在基础单装甲板匀速跟踪之上，增加简化的水平圆周模型。目标状态至少包含：

- 车体中心 `(center_x, center_y, center_z)`
- 旋转相位 `phase`
- 角速度 `angular_velocity`

装甲板位置按以下模型计算：

```text
x = center_x + R * cos(phase)
y = center_y
z = center_z + R * sin(phase)
```
