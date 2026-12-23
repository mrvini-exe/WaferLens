#pragma once

#include <cstdint>
#include <filesystem>
#include <vector>

#include "waferlens/tensor.hpp"

namespace waferlens {

enum class LayerOp : std::uint32_t { kConv2d = 1, kGlobalAvgPool = 2, kLinear = 3 };

struct Layer {
  LayerOp op{};
  std::uint32_t in_channels = 0;
  std::uint32_t out_channels = 0;
  std::uint32_t kernel = 0;
  std::uint32_t stride = 0;
  std::uint32_t padding = 0;
  bool relu = false;
  Tensor<float> weight;  // OIHW for convolutions, (out, in) for linear layers
  Tensor<float> bias;
};

struct WlbinModel {
  std::uint32_t in_channels = 0;
  std::uint32_t in_height = 0;
  std::uint32_t in_width = 0;
  std::uint32_t num_classes = 0;
  float temperature = 1.0f;
  float energy_threshold = 0.0f;
  std::vector<Layer> layers;
};

// Read and validate a .wlbin file (docs/ARCHITECTURE.md, section 6).
// Throws std::runtime_error for anything damaged or inconsistent.
WlbinModel load_wlbin(const std::filesystem::path& path);

}  // namespace waferlens
