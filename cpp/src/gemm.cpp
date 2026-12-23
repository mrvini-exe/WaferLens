#include "waferlens/gemm.hpp"

#include <algorithm>
#include <cstring>

#include "gemm_packed.hpp"
#include "kernels.hpp"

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

std::size_t columns_per_block(std::size_t depth) {
  return std::max<std::size_t>(1, kPackedBytes / (depth * sizeof(float)) / kNr) * kNr;
}

std::size_t packed_scratch_size(std::size_t k, std::size_t n) {
  std::size_t largest = 0;
  for (std::size_t p = 0; p < k; p += kMaxDepth) {
    const std::size_t depth = std::min(kMaxDepth, k - p);
    largest = std::max(largest, depth * std::min(columns_per_block(depth), (n + kNr - 1) / kNr * kNr));
  }
  return largest;
}

PackedWeights::PackedWeights(std::size_t m, std::size_t k, const float* a)
    : m_(m), k_(k), padded_rows_((m + kMr - 1) / kMr * kMr), data_({padded_rows_, k}) {
  float* out = data_.data();
  for (std::size_t p0 = 0; p0 < k; p0 += kMaxDepth) {
    const std::size_t p1 = std::min(k, p0 + kMaxDepth);
    for (std::size_t i = 0; i < m; i += kMr) {
      for (std::size_t p = p0; p < p1; ++p) {
        for (std::size_t r = 0; r < kMr; ++r) *out++ = i + r < m ? a[(i + r) * k + p] : 0.0f;
      }
    }
  }
}

namespace {

// Four floats, a type that GCC and Clang map to the baseline registers (SSE2 on
// x86-64). Written with plain arrays, GCC 15 left this loop scalar.
using Float4 = float __attribute__((vector_size(16)));

Float4 load4(const float* p) {
  Float4 v;
  std::memcpy(&v, p, sizeof(v));
  return v;
}

// `Rows` rows of the tile at once. There are 16 registers of 4 floats, so the
// whole 6x16 tile (24 registers) would spill to memory at every step. Two rows
// need 8, which is also what hides the latency of the additions.
template <std::size_t Rows>
void accumulate_rows(std::size_t kc, const float* a, const float* b, float (*acc)[kNr]) {
  constexpr std::size_t kVectors = kNr / 4;
  Float4 sum[Rows][kVectors] = {};
  for (std::size_t p = 0; p < kc; ++p, a += kMr, b += kNr) {
    for (std::size_t v = 0; v < kVectors; ++v) {
      const Float4 column = load4(b + 4 * v);
      for (std::size_t r = 0; r < Rows; ++r) sum[r][v] += a[r] * column;
    }
  }
  std::memcpy(&acc[0][0], &sum[0][0], sizeof(sum));
}

}  // namespace

// The fallback for CPUs without AVX2.
void float_kernel_generic(std::size_t kc, const float* a, const float* b, float* c,
                          std::size_t ldc, std::size_t rows, bool accumulate) {
  float acc[kMr][kNr];
  std::size_t r = 0;
  for (; r + 2 <= rows; r += 2) accumulate_rows<2>(kc, a + r, b, acc + r);
  if (r < rows) accumulate_rows<1>(kc, a + r, b, acc + r);
  for (r = 0; r < rows; ++r) {
    float* out = c + r * ldc;
    for (std::size_t j = 0; j < kNr; ++j) out[j] = accumulate ? out[j] + acc[r][j] : acc[r][j];
  }
}

}  // namespace waferlens
