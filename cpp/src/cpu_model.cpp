#include "waferlens/cpu_model.hpp"

#include <algorithm>
#include <stdexcept>
#include <utility>

#include "conv_fused.hpp"
#include "gemm_packed.hpp"
#include "kernels.hpp"
#include "waferlens/gemm.hpp"

namespace waferlens {
namespace {

constexpr std::pair<Kernel, const char*> kKernelNames[] = {
    {Kernel::kNaive, "naive"},
    {Kernel::kIjk, "ijk"},
    {Kernel::kIkjScalar, "ikj_scalar"},
    {Kernel::kIkj, "ikj"},
    {Kernel::kBlocked, "blocked"},
    {Kernel::kSimd, "simd"},
    {Kernel::kFused, "fused"},
};

bool uses_packing(Kernel kernel) { return kernel >= Kernel::kBlocked; }

void convolve(const RuntimeOptions& options, const ConvShape& s, const Layer& layer, const PackedWeights& packed,
              const float* x, float* y) {
  const Kernel kernel = options.kernel;
  if (kernel == Kernel::kNaive) {
    conv2d_naive(s, x, layer.weight.data(), layer.bias.data(), y);
    return;
  }
  if (kernel == Kernel::kFused) {
    Tensor<float> scratch({fused_scratch_size(s, options.threads)});
    conv2d_fused(s, x, packed, layer.bias.data(), layer.relu, select_float_kernel(options.cpu),
                 options.threads, scratch.data(), y);
    return;
  }
  Tensor<float> columns({s.patch(), s.out_pixels()});
  im2col(s, x, columns.data());
  const std::size_t pixels = s.out_pixels();
  for (std::size_t c = 0; c < s.out_channels; ++c) {
    std::fill_n(y + c * pixels, pixels, layer.bias[c]);
  }
  if (uses_packing(kernel)) {
    Tensor<float> scratch({packed_scratch_size(s.patch(), pixels)});
    const FloatMicroKernel micro_kernel =
        kernel == Kernel::kSimd ? select_float_kernel(options.cpu) : float_kernel_generic;
    gemm_packed(packed, 0, s.out_channels, 0, pixels, y, pixels, micro_kernel, scratch.data(),
                MatrixColumns{columns.data(), pixels});
    return;
  }
  auto* gemm = kernel == Kernel::kIjk         ? gemm_ijk
               : kernel == Kernel::kIkjScalar ? gemm_ikj_scalar
                                              : gemm_ikj;
  gemm(s.out_channels, pixels, s.patch(), layer.weight.data(), columns.data(), y);
}

}  // namespace

std::string to_string(Kernel kernel) {
  for (const auto& [value, name] : kKernelNames) {
    if (value == kernel) return name;
  }
  throw std::invalid_argument("unknown kernel");
}

Kernel kernel_from_string(const std::string& name) {
  for (const auto& [value, text] : kKernelNames) {
    if (name == text) return value;
  }
  throw std::invalid_argument("unknown kernel: " + name);
}

CpuModel::CpuModel(WlbinModel model, RuntimeOptions options)
    : model_(std::move(model)), options_(options) {
  if (options_.threads < 1 || options_.threads > 256) {
    throw std::invalid_argument("threads must be between 1 and 256");
  }
  if (options_.threads > 1 && options_.kernel != Kernel::kFused) {
    throw std::invalid_argument("only the fused kernel is multithreaded");
  }
  if (model_.layers.empty()) throw std::invalid_argument("model without layers");
  std::size_t height = model_.in_height, width = model_.in_width;
  input_size_ = model_.in_channels * height * width;
  for (const Layer& layer : model_.layers) {
    ConvShape s{layer.in_channels, layer.out_channels, height, width,
                layer.kernel,      layer.stride,       layer.padding};
    switch (layer.op) {
      case LayerOp::kConv2d:
        validate(s);
        height = s.out_height();
        width = s.out_width();
        break;
      case LayerOp::kGlobalAvgPool:
        if (layer.in_channels != layer.out_channels) {
          throw std::invalid_argument("pooling keeps the channels");
        }
        height = width = 1;
        break;
      case LayerOp::kLinear:
        if (height != 1 || width != 1) {
          throw std::invalid_argument("a linear layer needs pooled features");
        }
        break;
    }
    shapes_.push_back(s);
    packed_.push_back(layer.op == LayerOp::kConv2d && uses_packing(options_.kernel)
                          ? PackedWeights(s.out_channels, s.patch(), layer.weight.data())
                          : PackedWeights());
  }
  if (height != 1 || width != 1) throw std::invalid_argument("model does not end in one vector");
}

OperatingPoint CpuModel::operating_point() const {
  OperatingPoint point;
  point.temperature = model_.temperature;
  point.energy_threshold = model_.energy_threshold;
  return point;
}

void CpuModel::run(const float* input, float* logits, const Observer& observer) const {
  Tensor<float> current;
  const float* x = input;
  for (std::size_t i = 0; i < model_.layers.size(); ++i) {
    const Layer& layer = model_.layers[i];
    const ConvShape& s = shapes_[i];
    const bool conv = layer.op == LayerOp::kConv2d;
    Tensor<float> next({conv ? s.out_size() : layer.out_channels});
    switch (layer.op) {
      case LayerOp::kConv2d:
        convolve(options_, s, layer, packed_[i], x, next.data());
        break;
      case LayerOp::kGlobalAvgPool:
        global_avg_pool(x, s.in_channels, s.in_height * s.in_width, next.data());
        break;
      case LayerOp::kLinear:
        linear(x, layer.weight.data(), layer.bias.data(), s.in_channels, s.out_channels,
               next.data());
        break;
    }
    const bool relu_done = conv && options_.kernel == Kernel::kFused;
    if (layer.relu && !relu_done) relu(next.data(), next.size());
    if (observer) observer(i, next.data(), next.size());
    current = std::move(next);
    x = current.data();
  }
  std::copy(current.begin(), current.end(), logits);
}

Tensor<float> CpuModel::run(const Tensor<float>& input) const {
  const Shape& shape = input.shape();
  if (shape.size() != 4 || shape[1] != model_.in_channels || shape[2] != model_.in_height ||
      shape[3] != model_.in_width) {
    throw std::invalid_argument("input must have the model's shape (N, C, H, W)");
  }
  Tensor<float> logits({shape[0], num_classes()});
  for (std::size_t n = 0; n < shape[0]; ++n) {
    run(input.data() + n * input_size_, logits.data() + n * num_classes());
  }
  return logits;
}

}  // namespace waferlens
