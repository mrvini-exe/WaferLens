#include "waferlens/gemm.hpp"

#include <algorithm>

namespace waferlens {

void im2col(const ConvShape& s, const float* x, float* out) {
  const std::size_t height = s.out_height(), width = s.out_width();
  for (std::size_t c = 0; c < s.in_channels; ++c) {
    const float* plane = x + c * s.in_height * s.in_width;
    for (std::size_t ky = 0; ky < s.kernel; ++ky) {
      for (std::size_t kx = 0; kx < s.kernel; ++kx) {
        for (std::size_t row = 0; row < height; ++row, out += width) {
          const std::size_t py = row * s.stride + ky;  // position in the padded image
          if (py < s.padding || py - s.padding >= s.in_height) {
            std::fill_n(out, width, 0.0f);
            continue;
          }
          const float* source = plane + (py - s.padding) * s.in_width;
          for (std::size_t col = 0; col < width; ++col) {
            const std::size_t px = col * s.stride + kx;
            const bool inside = px >= s.padding && px - s.padding < s.in_width;
            out[col] = inside ? source[px - s.padding] : 0.0f;
          }
        }
      }
    }
  }
}

void gemm_ijk(std::size_t m, std::size_t n, std::size_t k, const float* a, const float* b,
              float* c) {
  for (std::size_t i = 0; i < m; ++i) {
    for (std::size_t j = 0; j < n; ++j) {
      float sum = c[i * n + j];
      for (std::size_t p = 0; p < k; ++p) sum += a[i * k + p] * b[p * n + j];
      c[i * n + j] = sum;
    }
  }
}

void gemm_ikj(std::size_t m, std::size_t n, std::size_t k, const float* a, const float* b,
              float* c) {
  for (std::size_t i = 0; i < m; ++i) {
    for (std::size_t p = 0; p < k; ++p) {
      const float weight = a[i * k + p];
      for (std::size_t j = 0; j < n; ++j) c[i * n + j] += weight * b[p * n + j];
    }
  }
}

#if defined(__GNUC__) && !defined(__clang__)
__attribute__((optimize("no-tree-vectorize")))
#endif
void gemm_ikj_scalar(std::size_t m, std::size_t n, std::size_t k, const float* a, const float* b,
                     float* c) {
  for (std::size_t i = 0; i < m; ++i) {
    for (std::size_t p = 0; p < k; ++p) {
      const float weight = a[i * k + p];
      for (std::size_t j = 0; j < n; ++j) c[i * n + j] += weight * b[p * n + j];
    }
  }
}

}  // namespace waferlens
