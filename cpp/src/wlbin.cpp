#include "waferlens/wlbin.hpp"

#include <array>
#include <cstddef>
#include <cstring>
#include <string>
#include <utility>

#include "file_io.hpp"

namespace waferlens {
namespace {

using detail::fail;

constexpr char kMagic[8] = {'W', 'L', 'B', 'I', 'N', '\0', '\0', '\0'};
constexpr std::uint32_t kVersion = 1;

// Both structs mirror the file byte for byte (little-endian, no padding).
struct Header {
  char magic[8];
  std::uint32_t version, layer_count;
  std::uint32_t in_channels, in_height, in_width, num_classes;
  float temperature, energy_threshold;
  std::uint64_t payload_offset, payload_bytes;
  std::uint32_t payload_crc32, reserved;
};
struct Record {
  std::uint32_t op, in_channels, out_channels, kernel, stride, padding, relu, reserved;
  std::uint64_t weight_offset, weight_count, bias_offset, bias_count;
};
static_assert(sizeof(Header) == 64 && offsetof(Header, payload_offset) == 40);
static_assert(sizeof(Record) == 64 && offsetof(Record, weight_offset) == 32);

// The CRC-32 used by zlib and PNG (reflected polynomial 0xEDB88320).
std::uint32_t crc32(const char* data, std::size_t size) {
  static const auto table = [] {
    std::array<std::uint32_t, 256> t{};
    for (std::uint32_t i = 0; i < 256; ++i) {
      std::uint32_t c = i;
      for (int bit = 0; bit < 8; ++bit) c = (c & 1u) ? 0xEDB88320u ^ (c >> 1) : c >> 1;
      t[i] = c;
    }
    return t;
  }();
  std::uint32_t crc = 0xFFFFFFFFu;
  for (std::size_t i = 0; i < size; ++i) {
    crc = table[(crc ^ static_cast<unsigned char>(data[i])) & 0xFFu] ^ (crc >> 8);
  }
  return ~crc;
}

}  // namespace

WlbinModel load_wlbin(const std::filesystem::path& path) {
  const std::string blob = detail::read_file(path);
  if (blob.size() < sizeof(kMagic) || std::memcmp(blob.data(), kMagic, sizeof(kMagic)) != 0) {
    fail(path, "wrong magic, not a .wlbin file");
  }
  if (blob.size() < sizeof(Header)) fail(path, "truncated header");
  Header h;
  std::memcpy(&h, blob.data(), sizeof(h));  // memcpy, since the bytes may be unaligned
  if (h.version != kVersion) fail(path, "unsupported version " + std::to_string(h.version));
  // Compared by subtraction, so that huge values cannot overflow the sum.
  if (h.payload_offset > blob.size() || h.payload_bytes != blob.size() - h.payload_offset) {
    fail(path, "truncated or oversized file");
  }
  if (h.payload_offset != sizeof(Header) + std::uint64_t{h.layer_count} * sizeof(Record)) {
    fail(path, "layer count does not match the payload offset");
  }
  const char* payload = blob.data() + h.payload_offset;
  if (crc32(payload, h.payload_bytes) != h.payload_crc32) {
    fail(path, "payload CRC mismatch, the file is corrupt");
  }

  const auto tensor = [&](std::uint64_t offset, std::uint64_t count, Shape shape) {
    if (offset % kTensorAlignment != 0) fail(path, "misaligned tensor");
    if (offset > h.payload_bytes || count > (h.payload_bytes - offset) / sizeof(float)) {
      fail(path, "tensor lies outside the payload");
    }
    // The CRC does not cover the records, so compare sizes before allocating.
    std::uint64_t expected = 1;
    for (std::size_t extent : shape) {
      if (extent != 0 && expected > count / extent) {
        fail(path, "tensor size does not match the layer's shape");
      }
      expected *= extent;
    }
    if (expected != count) fail(path, "tensor size does not match the layer's shape");
    Tensor<float> t(std::move(shape));
    if (!t.empty()) std::memcpy(t.data(), payload + offset, t.bytes());
    return t;
  };

  WlbinModel model;
  model.in_channels = h.in_channels;
  model.in_height = h.in_height;
  model.in_width = h.in_width;
  model.num_classes = h.num_classes;
  model.temperature = h.temperature;
  model.energy_threshold = h.energy_threshold;
  std::uint32_t channels = h.in_channels;
  for (std::uint32_t i = 0; i < h.layer_count; ++i) {
    Record r;
    std::memcpy(&r, blob.data() + sizeof(Header) + i * sizeof(Record), sizeof(r));
    if (r.in_channels != channels) fail(path, "layer channels do not chain");
    channels = r.out_channels;

    Layer layer;
    layer.op = static_cast<LayerOp>(r.op);
    layer.in_channels = r.in_channels;
    layer.out_channels = r.out_channels;
    layer.kernel = r.kernel;
    layer.stride = r.stride;
    layer.padding = r.padding;
    layer.relu = r.relu != 0;
    Shape weight_shape;
    switch (layer.op) {
      case LayerOp::kConv2d:
        if (r.kernel == 0 || r.stride == 0) fail(path, "convolution without kernel or stride");
        weight_shape = {r.out_channels, r.in_channels, r.kernel, r.kernel};
        break;
      case LayerOp::kLinear:
        weight_shape = {r.out_channels, r.in_channels};
        break;
      case LayerOp::kGlobalAvgPool:
        break;
      default:
        fail(path, "unknown layer op " + std::to_string(r.op));
    }
    if (!weight_shape.empty()) {
      layer.weight = tensor(r.weight_offset, r.weight_count, weight_shape);
      layer.bias = tensor(r.bias_offset, r.bias_count, {r.out_channels});
    } else if (r.weight_count != 0 || r.bias_count != 0) {
      fail(path, "pooling layer with weights");
    }
    model.layers.push_back(std::move(layer));
  }
  if (channels != h.num_classes) fail(path, "last layer does not produce num_classes outputs");
  return model;
}

}  // namespace waferlens
