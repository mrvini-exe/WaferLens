// Compiled with -mavx2 -mfma, so nothing here may run before the CPU check in
// kernels.cpp. Only intrinsics and internal functions: an inline function from a
// standard header could be compiled with AVX2 here and then be picked by the
// linker for the whole program.
#include <immintrin.h>

#include "kernels.hpp"

namespace waferlens {
namespace {

// 2 x Rows accumulators, 2 registers for B and 1 for the broadcast weight: with
// 6 rows that is 15 of the 16 registers.
template <int Rows>
inline void tile(std::size_t kc, const float* a, const float* b, float* c, std::size_t ldc,
                 bool accumulate) {
  // The arrays must live in registers, which needs every loop over them unrolled.
  __m256 left[Rows], right[Rows];
#pragma GCC unroll 6
  for (int r = 0; r < Rows; ++r) left[r] = right[r] = _mm256_setzero_ps();
  for (std::size_t p = 0; p < kc; ++p, a += kMr, b += kNr) {
    const __m256 b0 = _mm256_load_ps(b), b1 = _mm256_load_ps(b + 8);
#pragma GCC unroll 6
    for (int r = 0; r < Rows; ++r) {
      const __m256 weight = _mm256_broadcast_ss(a + r);
      left[r] = _mm256_fmadd_ps(weight, b0, left[r]);
      right[r] = _mm256_fmadd_ps(weight, b1, right[r]);
    }
  }
#pragma GCC unroll 6
  for (int r = 0; r < Rows; ++r, c += ldc) {
    if (accumulate) {
      left[r] = _mm256_add_ps(left[r], _mm256_loadu_ps(c));
      right[r] = _mm256_add_ps(right[r], _mm256_loadu_ps(c + 8));
    }
    _mm256_storeu_ps(c, left[r]);
    _mm256_storeu_ps(c + 8, right[r]);
  }
}

}  // namespace

void float_kernel_avx2(std::size_t kc, const float* a, const float* b, float* c, std::size_t ldc,
                       std::size_t rows, bool accumulate) {
  switch (rows) {
    case 6: return tile<6>(kc, a, b, c, ldc, accumulate);
    case 5: return tile<5>(kc, a, b, c, ldc, accumulate);
    case 4: return tile<4>(kc, a, b, c, ldc, accumulate);
    case 3: return tile<3>(kc, a, b, c, ldc, accumulate);
    case 2: return tile<2>(kc, a, b, c, ldc, accumulate);
    case 1: return tile<1>(kc, a, b, c, ldc, accumulate);
    default: return;
  }
}

}  // namespace waferlens
