#include <onnxruntime_cxx_api.h>

#include <algorithm>
#include <array>
#include <iostream>
#include <limits>
#include <vector>

int main(int argc, char** argv)
{
  if (argc != 2) {
    std::cerr << "用法: onnx_probe <model.onnx>" << std::endl;
    return 1;
  }

  try {
    Ort::Env runtime_environment(
        ORT_LOGGING_LEVEL_WARNING, "onnx_probe");
    Ort::SessionOptions session_options;
    session_options.SetIntraOpNumThreads(2);
    session_options.SetGraphOptimizationLevel(
        GraphOptimizationLevel::ORT_ENABLE_ALL);

    Ort::Session session(
        runtime_environment, argv[1], session_options);
    Ort::AllocatorWithDefaultOptions allocator;

    auto allocated_input_name =
        session.GetInputNameAllocated(0, allocator);
    auto allocated_output_name =
        session.GetOutputNameAllocated(0, allocator);

    const auto input_tensor_shape = session.GetInputTypeInfo(0)
      .GetTensorTypeAndShapeInfo()
      .GetShape();

    const auto declared_output_shape = session.GetOutputTypeInfo(0)
      .GetTensorTypeAndShapeInfo()
      .GetShape();

    std::cout << "input name: "
              << allocated_input_name.get() << std::endl;
    std::cout << "input shape: [";
    for (size_t dimension_index = 0;
         dimension_index < input_tensor_shape.size();
         ++dimension_index) {
      if (dimension_index != 0)
        std::cout << ", ";
      std::cout << input_tensor_shape[dimension_index];
    }
    std::cout << "]" << std::endl;

    std::cout << "output name: "
              << allocated_output_name.get() << std::endl;
    std::cout << "output shape: [";
    for (size_t dimension_index = 0;
         dimension_index < declared_output_shape.size();
         ++dimension_index) {
      if (dimension_index != 0)
        std::cout << ", ";
      std::cout << declared_output_shape[dimension_index];
    }
    std::cout << "]" << std::endl;

    const std::array<int64_t, 4> input_dimensions =
        {1, 3, 480, 640};
    std::vector<float> zero_input_data(
        1 * 3 * 480 * 640, 0.0f);

    auto cpu_memory_info = Ort::MemoryInfo::CreateCpu(
        OrtArenaAllocator, OrtMemTypeDefault);

    auto input_tensor = Ort::Value::CreateTensor<float>(
        cpu_memory_info,
        zero_input_data.data(),
        zero_input_data.size(),
        input_dimensions.data(),
        input_dimensions.size());

    const char* input_tensor_names[] =
        {allocated_input_name.get()};
    const char* output_tensor_names[] =
        {allocated_output_name.get()};

    auto output_tensors = session.Run(
        Ort::RunOptions{nullptr},
        input_tensor_names,
        &input_tensor,
        1,
        output_tensor_names,
        1);

    auto output_tensor_info =
        output_tensors[0].GetTensorTypeAndShapeInfo();
    const auto actual_output_shape =
        output_tensor_info.GetShape();

    std::cout << "inference succeeded, output shape: [";
    for (size_t dimension_index = 0;
         dimension_index < actual_output_shape.size();
         ++dimension_index) {
      if (dimension_index != 0)
        std::cout << ", ";
      std::cout << actual_output_shape[dimension_index];
    }
    std::cout << "]" << std::endl;

    if (output_tensor_info.GetElementType() ==
        ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
      const float* output_data =
          output_tensors[0].GetTensorData<float>();
      const size_t element_count =
          output_tensor_info.GetElementCount();

      float min_value = std::numeric_limits<float>::max();
      float max_value = std::numeric_limits<float>::lowest();

      for (size_t element_index = 0;
           element_index < element_count;
           ++element_index) {
        min_value = std::min(
            min_value, output_data[element_index]);
        max_value = std::max(
            max_value, output_data[element_index]);
      }

      std::cout << "output float range: "
                << min_value << " ~ " << max_value << std::endl;
    } else {
      std::cout << "output is not float32, skip range print" << std::endl;
    }

    return 0;
  } catch (const Ort::Exception& e) {
    std::cerr << "ONNX Runtime error: " << e.what() << std::endl;
    return 1;
  }
}
