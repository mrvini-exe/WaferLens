#pragma once

#include <cstddef>

#include "waferlens/cpu_features.hpp"

// Internal: micro-kernels and the choice between them.
namespace waferlens {

// Register tile: 6 rows of C (output channels) by 16 columns (pixels).
inline constexpr std::size_t kMr = 6;
inline constexpr std::size_t kNr = 16;

// C[rows x 16] = A * B, or += if `accumulate`.
//   a: kc groups of 6 weights, one per row      (packed, see PackedWeights)
//   b: kc groups of 16 values, one per column   (packed, 64-byte aligned)
// rows is 1 to 6. C is row-major with `ldc` floats from one row to the next.
using FloatMicroKernel = void (*)(std::size_t kc, const float* a, const float* b, float* c,
                                  std::size_t ldc, std::size_t rows, bool accumulate);

void float_kernel_generic(std::size_t kc, const float* a, const float* b, float* c,
                          std::size_t ldc, std::size_t rows, bool accumulate);
#if defined(__x86_64__)
void float_kernel_avx2(std::size_t kc, const float* a, const float* b, float* c, std::size_t ldc,
                       std::size_t rows, bool accumulate);
#endif

// The fastest kernel that `cpu` can run.
FloatMicroKernel select_float_kernel(const CpuFeatures& cpu);

}  // namespace waferlens
