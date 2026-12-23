#pragma once

#include <cstddef>
#include <functional>
#include <string>
#include <vector>

#include "waferlens/cpu_features.hpp"
#include "waferlens/gemm.hpp"
#include "waferlens/ops.hpp"
#include "waferlens/tensor.hpp"
#include "waferlens/wafer.hpp"
#include "waferlens/wlbin.hpp"

namespace waferlens {

// How convolutions are computed. Each step keeps the results within 1e-5 of
// PyTorch and changes one thing.
enum class Kernel {
  kNaive,      // six nested loops
  kIjk,        // im2col, then a matrix product in i-j-k order
  kIkjScalar,  // i-k-j order, auto-vectorization off
  kIkj,        // i-k-j order
  kBlocked,    // cache blocks, packed operands, 6x16 register tile, baseline SSE2
  kSimd,       // the same with the best micro-kernel for this CPU (AVX2 + FMA)
  kFused,      // the same, but im2col writes straight into the packed blocks; threads
};

std::string to_string(Kernel kernel);
Kernel kernel_from_string(const std::string& name);  // throws std::invalid_argument

struct RuntimeOptions {
  Kernel kernel = Kernel::kFused;
  int threads = 1;  // OpenMP threads inside one inference; kFused only
  // What the kernels may use. Tests clear flags to reach the fallbacks.
  CpuFeatures cpu = detect_cpu_features();
};

// The FP32 model on our own kernels, without any third-party library.
// run() is const and may be called from several threads at once.
class CpuModel {
 public:
  // Called after each layer (activation included) with its index and output.
  using Observer = std::function<void(std::size_t layer, const float* y, std::size_t size)>;

  explicit CpuModel(WlbinModel model, RuntimeOptions options = {});

  std::size_t input_size() const noexcept { return input_size_; }
  std::size_t num_classes() const noexcept { return model_.num_classes; }
  const std::vector<Layer>& layers() const noexcept { return model_.layers; }
  const std::vector<ConvShape>& shapes() const noexcept { return shapes_; }
  OperatingPoint operating_point() const;

  // One wafer: input_size() floats in, num_classes() logits out.
  void run(const float* input, float* logits, const Observer& observer = {}) const;
  // A batch of shape (N, C, H, W), one wafer after the other.
  Tensor<float> run(const Tensor<float>& input) const;

 private:
  WlbinModel model_;
  RuntimeOptions options_;
  std::vector<ConvShape> shapes_;  // one per layer; pooling and linear layers fill what applies
  std::vector<PackedWeights> packed_;  // one per layer, empty where not needed
  std::size_t input_size_ = 0;
};

}  // namespace waferlens
