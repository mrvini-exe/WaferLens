#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

namespace waferlens {

inline constexpr std::size_t kImageSize = 64;
inline constexpr std::size_t kInputFloats = 3 * kImageSize * kImageSize;

// A wafer map at its native resolution: 0 = no die, 1 = pass, 2 = fail, row by row.
struct WaferMap {
  std::size_t height = 0;
  std::size_t width = 0;
  std::vector<std::uint8_t> dies;
};

// Resize to 64x64 with nearest neighbour and write the (3, 64, 64) one-hot
// tensor. Same integer rule as python/src/waferlens/data/encode.py. Throws
// std::invalid_argument for a bad size or die value.
void encode_wafer(const WaferMap& wafer, float* out);

struct OperatingPoint {
  double temperature = 1.0;               // for the confidence only
  std::optional<double> energy_threshold;  // unknown if energy is above it
  std::optional<double> msp_threshold;     // unknown if 1 - max softmax is above it
};

struct Decision {
  std::size_t predicted = 0;
  double confidence = 0;  // temperature-scaled probability of `predicted`
  double energy = 0;      // higher means more likely unknown
  double msp = 0;         // 1 - max softmax at T = 1; higher means more likely unknown
  bool unknown_by_energy = false;
  bool unknown_by_msp = false;
};

Decision decide(const float* logits, std::size_t classes, const OperatingPoint& point);

}  // namespace waferlens
