#pragma once

#include <algorithm>
#include <cstddef>

#include "kernels.hpp"
#include "waferlens/gemm.hpp"

// Internal: the blocked matrix product (Goto and van de Geijn, 2008).
namespace waferlens {

// Packs columns [j0, j0 + count) of a row-major k x n matrix, rows [p0, p0 + depth).
struct MatrixColumns {
  const float* b;
  std::size_t n;

  void pack(std::size_t p0, std::size_t depth, std::size_t j0, std::size_t count,
            float* out) const {
    for (std::size_t j = j0; j < j0 + count; j += kNr) {
      const std::size_t width = std::min(kNr, j0 + count - j);
      for (std::size_t p = p0; p < p0 + depth; ++p, out += kNr) {
        std::copy_n(b + p * n + j, width, out);
        std::fill(out + width, out + kNr, 0.0f);
      }
    }
  }
};

// C[row0:row1, first:last] += A[row0:row1, :] * B[:, first:last]
//
//   for each block of columns      packed B fits L2
//     for each block of depth      one sliver of B and one of A fit L1
//       pack B
//       for each 16 columns
//         for each 6 rows          micro-kernel
//
// `columns` provides pack(). `scratch` holds packed_scratch_size(k, last - first)
// floats and is 64-byte aligned. row0 is a multiple of 6.
template <typename Columns>
void gemm_packed(const PackedWeights& a, std::size_t row0, std::size_t row1, std::size_t first, std::size_t last, float* c,
                 std::size_t ldc, FloatMicroKernel kernel, float* scratch,
                 const Columns& columns) {
  const std::size_t k = a.depth();
  // The first depth block is the deepest, so its column count fits all of them.
  const std::size_t block = columns_per_block(std::min(kMaxDepth, k));
  for (std::size_t j0 = first; j0 < last; j0 += block) {
    const std::size_t count = std::min(block, last - j0);
    for (std::size_t p = 0; p < k; p += kMaxDepth) {
      const std::size_t depth = std::min(kMaxDepth, k - p);
      columns.pack(p, depth, j0, count, scratch);
      for (std::size_t j = 0; j < count; j += kNr) {
        const std::size_t width = std::min(kNr, count - j);
        const float* b = scratch + j * depth;
        for (std::size_t i = row0; i < row1; i += kMr) {
          const std::size_t rows = std::min(kMr, row1 - i);
          float* out = c + i * ldc + j0 + j;
          if (width == kNr) {
            kernel(depth, a.sliver(p, i, depth), b, out, ldc, rows, true);
            continue;
          }
          // The kernel always writes 16 columns, so the last few go through a buffer.
          alignas(64) float edge[kMr * kNr];
          kernel(depth, a.sliver(p, i, depth), b, edge, kNr, rows, false);
          for (std::size_t r = 0; r < rows; ++r) {
            for (std::size_t w = 0; w < width; ++w) out[r * ldc + w] += edge[r * kNr + w];
          }
        }
      }
    }
  }
}

}  // namespace waferlens
