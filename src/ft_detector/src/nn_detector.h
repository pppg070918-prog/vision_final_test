#pragma once

#include <onnxruntime_cxx_api.h>
#include <opencv2/opencv.hpp>

#include <memory>
#include <string>
#include <vector>

struct NNCandidate {
  cv::Point2f corners[4];       // 左上、右上、右下、左下
  cv::Rect2f bounding_box;      // 四点外接框，用于 NMS
  bool is_red;
  int armor_number;             // 0~8，对应模型编号通道
  float color_score;
  float number_score;
  float confidence;
};

class NNDetector {
public:
  NNDetector(const std::string& model_path,
             float color_threshold,
             float number_threshold,
             float confidence_threshold,
             float nms_iou,
             int threads = 2);

  void detect(const cv::Mat& image,
              std::vector<NNCandidate>& candidates);

  float lastInferenceMs() const { return last_inference_ms_; }

private:
  Ort::Env runtime_environment_;
  std::unique_ptr<Ort::Session> inference_session_;

  std::string input_tensor_name_;
  std::string output_tensor_name_;

  float color_threshold_;
  float number_threshold_;
  float confidence_threshold_;
  float nms_iou_threshold_;
  float last_inference_ms_ = 0.0f;
};
