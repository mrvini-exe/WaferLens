#include "waferlens/int8_model.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <utility>

#include "file_io.hpp"
#include "int8_kernels.hpp"

namespace waferlens {
namespace {

using detail::fail;

constexpr char kMagic[8] = {'W', 'L', 'I', 'N', 'T', '8', '\0', '\0'};

// Both structs mirror the file byte for byte (little-endian, no padding).
struct Header {
  char magic[8];
  std::uint32_t version, layer_count;
  std::uint32_t in_channels, in_height, in_width, num_classes;
  float temperature, energy_threshold;
  std::uint64_t payload_offset, payload_bytes;
  std::uint32_t payload_crc32;
  float msp_threshold;
};
struct Record {
  std::uint32_t op, in_channels, out_channels, kernel, stride, padding;
  std::int32_t in_zero, out_zero;
  float in_scale, out_scale;
  std::uint64_t weight_offset, weight_scale_offset, bias_offset;
};
static_assert(sizeof(Header) == 64 && offsetof(Header, payload_offset) == 40);
static_assert(sizeof(Record) == 64 && offsetof(Record, weight_offset) == 40);

constexpr std::pair<Int8Kernel, const char*> kNames[] = {
    {Int8Kernel::kReference, "int8_reference"},
    {Int8Kernel::kPacked, "int8_packed"},
    {Int8Kernel::kSimd, "int8_simd"},
};

bool usable_scale(float scale) { return std::isfinite(scale) && scale > 0; }

// The definition, written out: one int32 sum per output, rounded once.
void conv2d_int8_reference(const ConvShape& s, const Int8Layer& layer,
                           const std::vector<float>& multiplier, const std::uint8_t* x,
                           std::uint8_t* y) {
  const std::size_t height = s.out_height(), width = s.out_width();
  for (std::size_t out = 0; out < s.out_channels; ++out) {
    for (std::size_t row = 0; row < height; ++row) {
      for (std::size_t col = 0; col < width; ++col) {
        std::int32_t sum = layer.bias[out];
        for (std::size_t in = 0; in < s.in_channels; ++in) {
          for (std::size_t ky = 0; ky < s.kernel; ++ky) {
            for (std::size_t kx = 0; kx < s.kernel; ++kx) {
              const std::size_t py = row * s.stride + ky, px = col * s.stride + kx;
              if (py < s.padding || px < s.padding || py - s.padding >= s.in_height ||
                  px - s.padding >= s.in_width) {
                continue;
              }
              const std::int32_t value =
                  x[(in * s.in_height + py - s.padding) * s.in_width + px - s.padding];
              sum += layer.weight[((out * s.in_channels + in) * s.kernel + ky) * s.kernel + kx] *
                     (value - layer.in.zero);
            }
          }
        }
        y[(out * height + row) * width + col] =
            requantize_one(sum, multiplier[out], layer.out.zero);
      }
    }
  }
}

}  // namespace

std::string to_string(Int8Kernel kernel) {
  for (const auto& [value, name] : kNames) {
    if (value == kernel) return name;
  }
  throw std::invalid_argument("unknown INT8 kernel");
}

Int8Kernel int8_kernel_from_string(const std::string& name) {
  for (const auto& [value, text] : kNames) {
    if (name == text) return value;
  }
  throw std::invalid_argument("unknown INT8 kernel: " + name);
}

Int8File load_wlint8(const std::filesystem::path& path) {
  const std::string blob = detail::read_file(path);
  if (blob.size() < sizeof(kMagic) || std::memcmp(blob.data(), kMagic, sizeof(kMagic)) != 0) {
    fail(path, "wrong magic, not a .wlint8 file");
  }
  if (blob.size() < sizeof(Header)) fail(path, "truncated header");
  Header h;
  std::memcpy(&h, blob.data(), sizeof(h));
  if (h.version != 1) fail(path, "unsupported version " + std::to_string(h.version));
  if (h.payload_offset > blob.size() || h.payload_bytes != blob.size() - h.payload_offset) {
    fail(path, "truncated or oversized file");
  }
  if (h.payload_offset != sizeof(Header) + std::uint64_t{h.layer_count} * sizeof(Record)) {
    fail(path, "layer count does not match the payload offset");
  }
  const char* payload = blob.data() + h.payload_offset;
  if (detail::crc32(payload, h.payload_bytes) != h.payload_crc32) {
    fail(path, "payload CRC mismatch, the file is corrupt");
  }
  if (!usable_scale(h.temperature) || !std::isfinite(h.energy_threshold) ||
      !std::isfinite(h.msp_threshold)) {
    fail(path, "bad temperature or threshold");
  }

  // Compares sizes before allocating, because the CRC does not cover the records.
  const auto read = [&](auto& tensor, std::uint64_t offset, Shape shape) {
    using T = std::remove_reference_t<decltype(tensor[0])>;
    if (offset % kTensorAlignment != 0) fail(path, "misaligned tensor");
    if (offset > h.payload_bytes) fail(path, "tensor lies outside the payload");
    const std::uint64_t available = (h.payload_bytes - offset) / sizeof(T);
    std::uint64_t count = 1;
    for (std::size_t extent : shape) {
      if (extent == 0 || count > available / extent) fail(path, "tensor lies outside the payload");
      count *= extent;
    }
    tensor = std::remove_reference_t<decltype(tensor)>(std::move(shape));
    std::memcpy(tensor.data(), payload + offset, tensor.bytes());
  };

  Int8File file;
  file.in_channels = h.in_channels;
  file.in_height = h.in_height;
  file.in_width = h.in_width;
  file.num_classes = h.num_classes;
  file.operating_point = {h.temperature, h.energy_threshold, h.msp_threshold};
  std::uint32_t channels = h.in_channels;
  for (std::uint32_t i = 0; i < h.layer_count; ++i) {
    Record r;
    std::memcpy(&r, blob.data() + sizeof(Header) + i * sizeof(Record), sizeof(r));
    if (r.in_channels != channels) fail(path, "layer channels do not chain");
    channels = r.out_channels;
    if (!usable_scale(r.in_scale) || !usable_scale(r.out_scale) || r.in_zero < 0 ||
        r.in_zero > 255 || r.out_zero < 0 || r.out_zero > 255) {
      fail(path, "bad activation scale or zero point");
    }
    Int8Layer layer;
    layer.op = static_cast<LayerOp>(r.op);
    layer.in_channels = r.in_channels;
    layer.out_channels = r.out_channels;
    layer.kernel = r.kernel;
    layer.stride = r.stride;
    layer.padding = r.padding;
    layer.in = {r.in_scale, r.in_zero};
    layer.out = {r.out_scale, r.out_zero};
    switch (layer.op) {
      case LayerOp::kConv2d:
        if (r.kernel == 0 || r.stride == 0) fail(path, "convolution without kernel or stride");
        read(layer.weight, r.weight_offset, {r.out_channels, r.in_channels, r.kernel, r.kernel});
        break;
      case LayerOp::kLinear:
        read(layer.weight, r.weight_offset, {r.out_channels, r.in_channels});
        break;
      case LayerOp::kGlobalAvgPool:
        if (r.in_channels != r.out_channels) fail(path, "pooling keeps the channels");
        break;
      default:
        fail(path, "unknown layer op " + std::to_string(r.op));
    }
    if (!layer.weight.empty()) {
      read(layer.weight_scale, r.weight_scale_offset, {r.out_channels});
      read(layer.bias, r.bias_offset, {r.out_channels});
      if (!std::all_of(layer.weight_scale.begin(), layer.weight_scale.end(), usable_scale)) {
        fail(path, "bad weight scale");
      }
    }
    if (i > 0 && (layer.in.scale != file.layers.back().out.scale ||
                  layer.in.zero != file.layers.back().out.zero)) {
      fail(path, "a layer's input scale differs from the previous output scale");
    }
    file.layers.push_back(std::move(layer));
  }
  if (channels != h.num_classes) fail(path, "last layer does not produce num_classes outputs");
  return file;
}

Int8Model::Int8Model(Int8File file, Int8Options options)
    : file_(std::move(file)), options_(options) {
  if (options_.threads < 1 || options_.threads > 256) {
    throw std::invalid_argument("threads must be between 1 and 256");
  }
  if (options_.threads > 1 && options_.kernel == Int8Kernel::kReference) {
    throw std::invalid_argument("the reference kernel runs on one thread");
  }
  if (file_.layers.empty()) throw std::invalid_argument("model without layers");
  std::size_t height = file_.in_height, width = file_.in_width;
  input_size_ = file_.in_channels * height * width;
  for (const Int8Layer& layer : file_.layers) {
    ConvShape s{layer.in_channels, layer.out_channels, height, width,
                layer.kernel,      layer.stride,       layer.padding};
    Prepared p;
    if (layer.op == LayerOp::kConv2d) {
      validate(s);
      height = s.out_height();
      width = s.out_width();
    } else if (layer.op == LayerOp::kGlobalAvgPool) {
      p.multiplier = {layer.in.scale / (layer.out.scale * static_cast<float>(height * width))};
      height = width = 1;
    } else if (height != 1 || width != 1) {
      throw std::invalid_argument("a linear layer needs pooled features");
    }
    if (!layer.weight.empty()) {
      const std::size_t patch = layer.weight.size() / layer.out_channels;
      for (std::size_t c = 0; c < layer.out_channels; ++c) {
        std::int64_t sum = 0, magnitude = 0;
        for (std::size_t i = 0; i < patch; ++i) {
          const std::int64_t w = layer.weight[c * patch + i];
          sum += w;
          magnitude += std::abs(w);
        }
        // sum w (x - z) = sum w x - z sum w, so the zero point moves into the bias.
        const std::int64_t bias = layer.bias[c] - layer.in.zero * sum;
        // No input can overflow the int32 sums, at any point of the addition.
        if (255 * magnitude + std::abs(bias) + std::abs(std::int64_t{layer.bias[c]}) >
            std::numeric_limits<std::int32_t>::max()) {
          throw std::invalid_argument("a channel's sum could overflow int32");
        }
        p.bias.push_back(static_cast<std::int32_t>(bias));
        p.multiplier.push_back(layer.in.scale * layer.weight_scale[c] / layer.out.scale);
      }
      if (layer.op == LayerOp::kConv2d && options_.kernel != Int8Kernel::kReference) {
        p.packed = Tensor<std::int8_t>({packed_int8_size(layer.out_channels, patch)});
        pack_int8_weights(layer.out_channels, patch, layer.weight.data(), p.packed.data());
      }
    }
    shapes_.push_back(s);
    prepared_.push_back(std::move(p));
  }
  if (height != 1 || width != 1) throw std::invalid_argument("model does not end in one vector");
}

const char* Int8Model::instruction_set() const {
  return options_.kernel == Int8Kernel::kSimd ? select_int8_kernels(options_.cpu).name
                                              : kInt8Generic.name;
}

void Int8Model::run(const float* input, float* logits, const Observer& observer) const {
  const Int8Kernels& kernels =
      options_.kernel == Int8Kernel::kSimd ? select_int8_kernels(options_.cpu) : kInt8Generic;
  const ActivationScale in = file_.layers.front().in;
  Tensor<std::uint8_t> current({input_size_});
  for (std::size_t i = 0; i < input_size_; ++i) {
    const float code = std::nearbyint(input[i] / in.scale) + static_cast<float>(in.zero);
    current[i] = static_cast<std::uint8_t>(std::min(std::max(code, 0.0f), 255.0f));
  }
  for (std::size_t i = 0; i < file_.layers.size(); ++i) {
    const Int8Layer& layer = file_.layers[i];
    const Prepared& p = prepared_[i];
    const ConvShape& s = shapes_[i];
    const std::uint8_t* x = current.data();
    Tensor<std::uint8_t> next({layer.op == LayerOp::kConv2d ? s.out_size() : layer.out_channels});
    switch (layer.op) {
      case LayerOp::kConv2d:
        if (options_.kernel == Int8Kernel::kReference) {
          conv2d_int8_reference(s, layer, p.multiplier, x, next.data());
        } else {
          Tensor<std::uint8_t> scratch({int8_scratch_size(s, options_.threads)});
          conv2d_int8(s, x,
                      {p.packed.data(), p.bias.data(), p.multiplier.data(), layer.in.zero,
                       layer.out.zero},
                      kernels, options_.threads, scratch.data(), next.data());
        }
        break;
      case LayerOp::kGlobalAvgPool: {
        const std::size_t pixels = s.in_height * s.in_width;
        for (std::size_t c = 0; c < layer.out_channels; ++c) {
          std::int64_t sum = 0;
          for (std::size_t j = 0; j < pixels; ++j) sum += x[c * pixels + j] - layer.in.zero;
          next[c] = requantize_one(sum, p.multiplier[0], layer.out.zero);
        }
        break;
      }
      case LayerOp::kLinear:
        for (std::size_t o = 0; o < layer.out_channels; ++o) {
          std::int32_t sum = p.bias[o];
          for (std::size_t j = 0; j < layer.in_channels; ++j) {
            sum += std::int32_t{layer.weight[o * layer.in_channels + j]} * x[j];
          }
          next[o] = requantize_one(sum, p.multiplier[o], layer.out.zero);
        }
        break;
    }
    if (observer) observer(i, next.data(), next.size());
    current = std::move(next);
  }
  const ActivationScale out = file_.layers.back().out;
  for (std::size_t i = 0; i < current.size(); ++i) {
    logits[i] = static_cast<float>(current[i] - out.zero) * out.scale;
  }
}

Tensor<float> Int8Model::run(const Tensor<float>& input) const {
  const Shape& shape = input.shape();
  if (shape.size() != 4 || shape[1] != file_.in_channels || shape[2] != file_.in_height ||
      shape[3] != file_.in_width) {
    throw std::invalid_argument("input must have the model's shape (N, C, H, W)");
  }
  Tensor<float> logits({shape[0], num_classes()});
  for (std::size_t n = 0; n < shape[0]; ++n) {
    run(input.data() + n * input_size_, logits.data() + n * num_classes());
  }
  return logits;
}

}  // namespace waferlens
