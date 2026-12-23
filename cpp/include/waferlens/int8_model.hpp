#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <string>
#include <vector>

#include "waferlens/cpu_features.hpp"
#include "waferlens/ops.hpp"
#include "waferlens/tensor.hpp"
#include "waferlens/wafer.hpp"
#include "waferlens/wlbin.hpp"

namespace waferlens {

// real = scale * (q - zero), with q in [0, 255]
struct ActivationScale {
  float scale = 1;
  std::int32_t zero = 0;
};

struct Int8Layer {
  LayerOp op{};
  std::uint32_t in_channels = 0, out_channels = 0, kernel = 0, stride = 0, padding = 0;
  ActivationScale in, out;
  Tensor<std::int8_t> weight;   // OIHW or (out, in), symmetric
  Tensor<float> weight_scale;   // one per output channel
  Tensor<std::int32_t> bias;    // scale in.scale * weight_scale
};

struct Int8File {
  std::uint32_t in_channels = 0, in_height = 0, in_width = 0, num_classes = 0;
  OperatingPoint operating_point;
  std::vector<Int8Layer> layers;
};

// Read and validate a .wlint8 file (docs/ARCHITECTURE.md, section 9). Throws
// std::runtime_error for anything damaged or inconsistent.
Int8File load_wlint8(const std::filesystem::path& path);

enum class Int8Kernel {
  kReference,  // plain loops over the integers
  kPacked,     // packed operands and an 8x16 tile, portable C++
  kSimd,       // the same with the best micro-kernel for this CPU
};

std::string to_string(Int8Kernel kernel);
Int8Kernel int8_kernel_from_string(const std::string& name);

struct Int8Options {
  Int8Kernel kernel = Int8Kernel::kSimd;
  int threads = 1;  // not for kReference
  CpuFeatures cpu = detect_cpu_features();
};

// The quantized model on our own kernels. Activations are uint8 and weights int8;
// products are summed in int32, and each layer rounds once at its end, with the
// same formula as ONNX Runtime. All kernels give identical integers.
class Int8Model {
 public:
  explicit Int8Model(Int8File file, Int8Options options = {});

  std::size_t input_size() const noexcept { return input_size_; }
  std::size_t num_classes() const noexcept { return file_.num_classes; }
  const std::vector<Int8Layer>& layers() const noexcept { return file_.layers; }
  const std::vector<ConvShape>& shapes() const noexcept { return shapes_; }
  const OperatingPoint& operating_point() const noexcept { return file_.operating_point; }
  const char* instruction_set() const;  // of the micro-kernel in use

  // Called after each layer with its index and its quantized output.
  using Observer = std::function<void(std::size_t layer, const std::uint8_t* y, std::size_t size)>;

  void run(const float* input, float* logits, const Observer& observer = {}) const;
  Tensor<float> run(const Tensor<float>& input) const;

 private:
  struct Prepared {
    std::vector<float> multiplier;   // in.scale * weight_scale / out.scale
    std::vector<std::int32_t> bias;  // minus in.zero * sum of the channel's weights
    Tensor<std::int8_t> packed;      // see int8_kernels.hpp
  };

  Int8File file_;
  Int8Options options_;
  std::vector<ConvShape> shapes_;
  std::vector<Prepared> prepared_;
  std::size_t input_size_ = 0;
};

}  // namespace waferlens
