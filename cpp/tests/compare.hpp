#pragma once

#include <cmath>
#include <cstddef>

// Largest difference. Written so that a NaN on either side is returned, not lost.
inline float max_abs_diff(const float* a, const float* b, std::size_t n) {
  float worst = 0;
  for (std::size_t i = 0; i < n; ++i) {
    const float diff = std::fabs(a[i] - b[i]);
    if (!(diff <= worst)) worst = diff;
    if (std::isnan(worst)) break;
  }
  return worst;
}
