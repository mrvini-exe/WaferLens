#pragma once

#include <cstddef>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>

#include "waferlens/tensor.hpp"

namespace waferlens {

// An ONNX model on ONNX Runtime's CPU backend. Works for FP32 and INT8 (QDQ)
// files alike, since both take and return float32.
//
// run() may be called from several threads at once on the same object, so
// workers can share one copy of the weights.
class OrtModel {
 public:
  explicit OrtModel(const std::filesystem::path& path, int intra_op_threads = 1);
  ~OrtModel();
  OrtModel(OrtModel&&) noexcept;
  OrtModel& operator=(OrtModel&&) noexcept;

  std::size_t input_size() const noexcept;  // floats per wafer
  std::size_t num_classes() const noexcept;

  // Classify `batch` wafers. Reads batch * input_size() floats and writes
  // batch * num_classes() logits, both in place without copies.
  void run(const float* input, std::size_t batch, float* logits) const;
  Tensor<float> run(const Tensor<float>& input) const;

  // Custom metadata of the ONNX file. Values are stored as JSON.
  std::optional<std::string> metadata(const std::string& key) const;
  std::optional<double> metadata_number(const std::string& key) const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace waferlens
