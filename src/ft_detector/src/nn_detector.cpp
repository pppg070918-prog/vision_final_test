#include "nn_detector.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

using namespace cv;
using namespace std;

namespace {
constexpr int kInputWidth = 640;
constexpr int kInputHeight = 480;

struct LetterboxTransform {
  float scale;
  int horizontal_padding;
  int vertical_padding;
};

void createModelInput(const Mat& image,
                vector<float>& model_input,
                LetterboxTransform& letterbox)
{
  const float scale = min(
      static_cast<float>(kInputWidth) / image.cols,
      static_cast<float>(kInputHeight) / image.rows);

  const int resized_width = max(1, cvRound(image.cols * scale));
  const int resized_height = max(1, cvRound(image.rows * scale));

  letterbox.scale = scale;
  letterbox.horizontal_padding =
      (kInputWidth - resized_width) / 2;
  letterbox.vertical_padding =
      (kInputHeight - resized_height) / 2;

  Mat letterbox_canvas(kInputHeight, kInputWidth, CV_8UC3,
             Scalar(124, 124, 124));

  Mat resized_image;
  resize(image, resized_image, Size(resized_width, resized_height),
         0, 0, INTER_LINEAR);

  resized_image.copyTo(letterbox_canvas(Rect(
                             letterbox.horizontal_padding,
                             letterbox.vertical_padding,
                             resized_width, resized_height)));

  Mat rgb_image;
  cvtColor(letterbox_canvas, rgb_image, COLOR_BGR2RGB);

  Mat normalized_rgb_image;
  rgb_image.convertTo(
      normalized_rgb_image, CV_32FC3, 1.0 / 255.0);

  const int channel_plane_size = kInputWidth * kInputHeight;
  model_input.assign(3 * channel_plane_size, 0.0f);

  for (int y = 0; y < kInputHeight; ++y) {
    for (int x = 0; x < kInputWidth; ++x) {
      const Vec3f pixel = normalized_rgb_image.at<Vec3f>(y, x);
      const int pixel_index = y * kInputWidth + x;

      model_input[0 * channel_plane_size + pixel_index] =
          pixel[0];
      model_input[1 * channel_plane_size + pixel_index] =
          pixel[1];
      model_input[2 * channel_plane_size + pixel_index] =
          pixel[2];
    }
  }
}

float intersectionOverUnion(const Rect2f& first_box,
                            const Rect2f& second_box)
{
  const float x1 = max(first_box.x, second_box.x);
  const float y1 = max(first_box.y, second_box.y);
  const float x2 =
      min(first_box.x + first_box.width,
          second_box.x + second_box.width);
  const float y2 =
      min(first_box.y + first_box.height,
          second_box.y + second_box.height);

  const float intersection_width = max(0.0f, x2 - x1);
  const float intersection_height = max(0.0f, y2 - y1);
  const float intersection_area =
      intersection_width * intersection_height;

  const float union_area =
      first_box.width * first_box.height +
      second_box.width * second_box.height -
      intersection_area;

  return union_area > 0.0f
      ? intersection_area / union_area
      : 0.0f;
}

Point2f mapModelPointToImage(const Point2f& point,
                     const LetterboxTransform& letterbox,
                     const Mat& image)
{
  float original_x =
      (point.x - letterbox.horizontal_padding) /
      letterbox.scale;
  float original_y =
      (point.y - letterbox.vertical_padding) /
      letterbox.scale;

  original_x = max(
      0.0f,
      min(original_x, static_cast<float>(image.cols - 1)));
  original_y = max(
      0.0f,
      min(original_y, static_cast<float>(image.rows - 1)));

  return Point2f(original_x, original_y);
}

void suppressOverlappingCandidates(
    const vector<NNCandidate>& input_candidates,
    float iou_threshold,
    vector<NNCandidate>& output_candidates)
{
  vector<NNCandidate> sorted_candidates = input_candidates;

  sort(sorted_candidates.begin(), sorted_candidates.end(),
       [](const NNCandidate& first_candidate,
          const NNCandidate& second_candidate) {
         return first_candidate.confidence >
                second_candidate.confidence;
       });

  output_candidates.clear();

  for (const auto& candidate : sorted_candidates) {
    bool should_keep = true;

    for (const auto& selected : output_candidates) {
      // 只有颜色和编号都相同的候选才互相抑制
      const bool same_detection_class =
          candidate.is_red == selected.is_red &&
          candidate.armor_number == selected.armor_number;

      if (same_detection_class &&
          intersectionOverUnion(
              candidate.bounding_box,
              selected.bounding_box) > iou_threshold) {
        should_keep = false;
        break;
      }
    }

    if (should_keep)
      output_candidates.push_back(candidate);
  }
}
}  // namespace

NNDetector::NNDetector(const string& model_path,
                       float color_threshold,
                       float number_threshold,
                       float confidence_threshold,
                       float nms_iou,
                       int threads)
  : runtime_environment_(ORT_LOGGING_LEVEL_WARNING, "ft_detector_nn"),
    color_threshold_(color_threshold),
    number_threshold_(number_threshold),
    confidence_threshold_(confidence_threshold),
    nms_iou_threshold_(nms_iou)
{
  Ort::SessionOptions session_options;
  session_options.SetIntraOpNumThreads(max(1, threads));
  session_options.SetInterOpNumThreads(1);
  session_options.SetGraphOptimizationLevel(
      GraphOptimizationLevel::ORT_ENABLE_ALL);

  inference_session_ = make_unique<Ort::Session>(
      runtime_environment_,
      model_path.c_str(),
      session_options);

  Ort::AllocatorWithDefaultOptions allocator;

  auto allocated_input_name =
      inference_session_->GetInputNameAllocated(0, allocator);
  auto allocated_output_name =
      inference_session_->GetOutputNameAllocated(0, allocator);

  input_tensor_name_ = allocated_input_name.get();
  output_tensor_name_ = allocated_output_name.get();
}

void NNDetector::detect(const Mat& image,
                        vector<NNCandidate>& output_candidates)
{
  output_candidates.clear();

  if (image.empty())
    return;

  const auto start_time = chrono::steady_clock::now();

  vector<float> model_input_data;
  LetterboxTransform letterbox;
  createModelInput(image, model_input_data, letterbox);

  const array<int64_t, 4> model_input_shape = {1, 3, 480, 640};

  Ort::MemoryInfo cpu_memory_info =
      Ort::MemoryInfo::CreateCpu(OrtArenaAllocator,
                                 OrtMemTypeDefault);

  Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
      cpu_memory_info,
      model_input_data.data(),
      model_input_data.size(),
      model_input_shape.data(),
      model_input_shape.size());

  const char* input_names[] = {input_tensor_name_.c_str()};
  const char* output_names[] = {output_tensor_name_.c_str()};

  auto output_tensors = inference_session_->Run(
      Ort::RunOptions{nullptr},
      input_names,
      &input_tensor,
      1,
      output_names,
      1);

  if (output_tensors.empty())
    throw runtime_error("ONNX Runtime returned no output");

  auto output_tensor_info = output_tensors[0].GetTensorTypeAndShapeInfo();
  const auto output_tensor_shape = output_tensor_info.GetShape();

  if (output_tensor_shape.size() != 3 ||
      output_tensor_shape[0] != 1 ||
      output_tensor_shape[1] != 21) {
    throw runtime_error("unexpected model output shape");
  }

  if (output_tensor_info.GetElementType() !=
      ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
    throw runtime_error("model output is not float32");
  }

  const int candidate_count =
      static_cast<int>(output_tensor_shape[2]);

  const float* output_data = output_tensors[0].GetTensorData<float>();

  vector<NNCandidate> filtered_candidates;

  for (int candidate_index = 0;
       candidate_index < candidate_count;
       ++candidate_index) {
    int color_class = 0;
    float color_score =
        output_data[0 * candidate_count + candidate_index];

    for (int color_index = 1;
         color_index <= 2;
         ++color_index) {
      const float score =
          output_data[color_index * candidate_count +
                      candidate_index];
      if (score > color_score) {
        color_score = score;
        color_class = color_index;
      }
    }

    // 2 表示熄灭，不作为有效装甲板
    if (color_class == 2)
      continue;

    if (color_score < color_threshold_)
      continue;

    int number_class = 0;
    float number_score =
        output_data[(4 + 0) * candidate_count +
                    candidate_index];

    for (int number_index = 1;
         number_index < 9;
         ++number_index) {
      const float score =
          output_data[(4 + number_index) * candidate_count +
                      candidate_index];

      if (score > number_score) {
        number_score = score;
        number_class = number_index;
      }
    }

    if (number_score < number_threshold_)
      continue;

    const float confidence = color_score * number_score;
    if (confidence < confidence_threshold_)
      continue;

    const Point2f top_left(
        output_data[13 * candidate_count + candidate_index],
        output_data[14 * candidate_count + candidate_index]);

    const Point2f bottom_left(
        output_data[15 * candidate_count + candidate_index],
        output_data[16 * candidate_count + candidate_index]);

    const Point2f bottom_right(
        output_data[17 * candidate_count + candidate_index],
        output_data[18 * candidate_count + candidate_index]);

    const Point2f top_right(
        output_data[19 * candidate_count + candidate_index],
        output_data[20 * candidate_count + candidate_index]);

    NNCandidate candidate;
    candidate.corners[0] =
        mapModelPointToImage(top_left, letterbox, image);
    candidate.corners[1] =
        mapModelPointToImage(top_right, letterbox, image);
    candidate.corners[2] =
        mapModelPointToImage(bottom_right, letterbox, image);
    candidate.corners[3] =
        mapModelPointToImage(bottom_left, letterbox, image);

    candidate.is_red = color_class == 1;
    candidate.armor_number = number_class;
    candidate.color_score = color_score;
    candidate.number_score = number_score;
    candidate.confidence = confidence;

    const vector<Point2f> corner_points(
        candidate.corners, candidate.corners + 4);

    const Rect candidate_box = boundingRect(corner_points);
    candidate.bounding_box = Rect2f(candidate_box);

    if (candidate_box.width < 2 || candidate_box.height < 2)
      continue;

    // 角点必须基本落在原图内
    bool corners_inside_image = true;
    for (const auto& point : corner_points) {
      if (point.x < 0 || point.y < 0 ||
          point.x >= image.cols ||
          point.y >= image.rows) {
        corners_inside_image = false;
        break;
      }
    }

    if (corners_inside_image)
      filtered_candidates.push_back(candidate);
  }

  suppressOverlappingCandidates(filtered_candidates, nms_iou_threshold_, output_candidates);

  const auto end_time = chrono::steady_clock::now();
  last_inference_ms_ =
      chrono::duration<float, milli>(end_time - start_time).count();
}
