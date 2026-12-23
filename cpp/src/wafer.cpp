#include "waferlens/wafer.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace waferlens {
namespace {

// floor((i + 0.5) * source / target) in exact integer arithmetic.
constexpr std::size_t nearest(std::size_t i, std::size_t source) {
  return (2 * i + 1) * source / (2 * kImageSize);
}

// log(sum(exp(z / t))) over all classes except `skip`. Subtracting the maximum
// first keeps exp() from overflowing.
double log_sum_exp(const float* z, std::size_t n, double t, std::size_t skip) {
  double top = -INFINITY;
  for (std::size_t i = 0; i < n; ++i) {
    if (i != skip) top = std::max(top, z[i] / t);
  }
  double sum = 0;
  for (std::size_t i = 0; i < n; ++i) {
    if (i != skip) sum += std::exp(z[i] / t - top);
  }
  return top + std::log(sum);
}

}  // namespace

void encode_wafer(const WaferMap& wafer, float* out) {
  if (wafer.height == 0 || wafer.width == 0 || wafer.dies.size() != wafer.height * wafer.width) {
    throw std::invalid_argument("wafer map size does not match its height and width");
  }
  // Every die, not only the sampled ones: a bad value means a damaged map.
  if (std::any_of(wafer.dies.begin(), wafer.dies.end(), [](std::uint8_t d) { return d > 2; })) {
    throw std::invalid_argument("die values must be 0, 1 or 2");
  }
  std::fill_n(out, kInputFloats, 0.0f);
  constexpr std::size_t plane = kImageSize * kImageSize;
  for (std::size_t row = 0; row < kImageSize; ++row) {
    const std::uint8_t* source = &wafer.dies[nearest(row, wafer.height) * wafer.width];
    for (std::size_t col = 0; col < kImageSize; ++col) {
      const std::size_t die = source[nearest(col, wafer.width)];
      out[die * plane + row * kImageSize + col] = 1.0f;
    }
  }
}

Decision decide(const float* logits, std::size_t classes, const OperatingPoint& point) {
  if (classes < 2) throw std::invalid_argument("need at least two classes");
  if (!std::all_of(logits, logits + classes, [](float z) { return std::isfinite(z); })) {
    throw std::runtime_error("model produced a logit that is not finite");
  }
  Decision d;
  d.predicted = static_cast<std::size_t>(std::max_element(logits, logits + classes) - logits);
  const double all = log_sum_exp(logits, classes, 1.0, classes);
  d.energy = -all;
  // Sum the other classes instead of 1 - max, which rounds to 0 when confident.
  d.msp = std::exp(log_sum_exp(logits, classes, 1.0, d.predicted) - all);
  d.confidence = std::exp(logits[d.predicted] / point.temperature -
                          log_sum_exp(logits, classes, point.temperature, classes));
  d.unknown_by_energy = point.energy_threshold && d.energy > *point.energy_threshold;
  d.unknown_by_msp = point.msp_threshold && d.msp > *point.msp_threshold;
  return d;
}

}  // namespace waferlens
