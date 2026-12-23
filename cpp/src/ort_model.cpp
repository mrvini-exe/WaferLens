#include "waferlens/ort_model.hpp"

#include <array>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include <onnxruntime_cxx_api.h>

namespace waferlens {
namespace {

// ONNX Runtime wants one environment per process, alive as long as any session.
Ort::Env& environment() {
  static Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "waferlens");
  return env;
}

Ort::SessionOptions session_options(int intra_op_threads) {
  if (intra_op_threads < 1) throw std::invalid_argument("intra_op_threads must be positive");
  Ort::SessionOptions options;
  options.SetIntraOpNumThreads(intra_op_threads);
  options.SetInterOpNumThreads(1);  // the network is a chain, nothing runs side by side
  options.SetExecutionMode(ORT_SEQUENTIAL);
  options.SetGraphOptimizationLevel(ORT_ENABLE_ALL);
  return options;
}

std::vector<std::int64_t> tensor_shape(const Ort::TypeInfo& info) {
  const auto tensor = info.GetTensorTypeAndShapeInfo();
  if (tensor.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
    throw std::runtime_error("model input and output must be float32");
  }
  return tensor.GetShape();
}

}  // namespace

struct OrtModel::Impl {
  Impl(const std::filesystem::path& path, int threads)
      : session(environment(), path.c_str(), session_options(threads)),
        memory(Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault)) {
    const auto in = tensor_shape(session.GetInputTypeInfo(0));
    const auto out = tensor_shape(session.GetOutputTypeInfo(0));
    if (session.GetInputCount() != 1 || session.GetOutputCount() != 1 || in.size() != 4 ||
        out.size() != 2 || in[1] <= 0 || in[2] <= 0 || in[3] <= 0 || out[1] <= 0) {
      throw std::runtime_error(path.string() + ": expected (N, C, H, W) in and (N, classes) out");
    }
    input_shape = {1, in[1], in[2], in[3]};
    input_size = static_cast<std::size_t>(in[1] * in[2] * in[3]);
    classes = static_cast<std::size_t>(out[1]);
    Ort::AllocatorWithDefaultOptions allocator;
    input_name = session.GetInputNameAllocated(0, allocator).get();
    output_name = session.GetOutputNameAllocated(0, allocator).get();
  }

  Ort::Session session;
  Ort::MemoryInfo memory;
  std::array<std::int64_t, 4> input_shape{};
  std::size_t input_size = 0;
  std::size_t classes = 0;
  std::string input_name, output_name;
};

OrtModel::OrtModel(const std::filesystem::path& path, int intra_op_threads)
    : impl_(std::make_unique<Impl>(path, intra_op_threads)) {}
OrtModel::~OrtModel() = default;
OrtModel::OrtModel(OrtModel&&) noexcept = default;
OrtModel& OrtModel::operator=(OrtModel&&) noexcept = default;

std::size_t OrtModel::input_size() const noexcept { return impl_->input_size; }
std::size_t OrtModel::num_classes() const noexcept { return impl_->classes; }

void OrtModel::run(const float* input, std::size_t batch, float* logits) const {
  auto shape = impl_->input_shape;
  shape[0] = static_cast<std::int64_t>(batch);
  const std::array<std::int64_t, 2> out_shape{shape[0],
                                              static_cast<std::int64_t>(impl_->classes)};
  // The C API has no const input tensor, but Run() does not write to its inputs.
  const Ort::Value in =
      Ort::Value::CreateTensor<float>(impl_->memory, const_cast<float*>(input),
                                      batch * impl_->input_size, shape.data(), shape.size());
  Ort::Value out = Ort::Value::CreateTensor<float>(impl_->memory, logits, batch * impl_->classes,
                                                   out_shape.data(), out_shape.size());
  const char* in_name = impl_->input_name.c_str();
  const char* out_name = impl_->output_name.c_str();
  impl_->session.Run(Ort::RunOptions{nullptr}, &in_name, &in, 1, &out_name, &out, 1);
}

Tensor<float> OrtModel::run(const Tensor<float>& input) const {
  const auto& s = input.shape();
  const auto& expected = impl_->input_shape;
  if (s.size() != 4 || s[0] == 0 || s[1] != static_cast<std::size_t>(expected[1]) ||
      s[2] != static_cast<std::size_t>(expected[2]) ||
      s[3] != static_cast<std::size_t>(expected[3])) {
    throw std::invalid_argument("input shape does not match the model");
  }
  Tensor<float> logits({s[0], impl_->classes});
  run(input.data(), s[0], logits.data());
  return logits;
}

std::optional<std::string> OrtModel::metadata(const std::string& key) const {
  Ort::AllocatorWithDefaultOptions allocator;
  const auto value =
      impl_->session.GetModelMetadata().LookupCustomMetadataMapAllocated(key.c_str(), allocator);
  if (!value) return std::nullopt;
  return std::string(value.get());
}

std::optional<double> OrtModel::metadata_number(const std::string& key) const {
  const auto text = metadata(key);
  if (!text) return std::nullopt;
  std::size_t used = 0;
  const double value = std::stod(*text, &used);
  if (used != text->size()) throw std::runtime_error("metadata " + key + " is not a number");
  return value;
}

}  // namespace waferlens
