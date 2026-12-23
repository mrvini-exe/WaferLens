#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace waferlens {

// Nearest-rank percentile: the smallest sample that at least `percent` percent
// of samples do not exceed. It is always a latency that really happened.
inline double percentile(std::vector<double> samples, double percent) {
  if (samples.empty()) throw std::invalid_argument("percentile of no samples");
  if (!(percent > 0 && percent <= 100)) throw std::invalid_argument("percent must be in (0, 100]");
  const double exact = percent / 100.0 * static_cast<double>(samples.size());
  // The small tolerance undoes rounding such as 0.95 * 100 = 95.00000000000001.
  const auto rank = static_cast<std::size_t>(std::ceil(exact - 1e-9));
  const auto at = samples.begin() + static_cast<std::ptrdiff_t>(rank - 1);
  std::nth_element(samples.begin(), at, samples.end());
  return *at;
}

}  // namespace waferlens
