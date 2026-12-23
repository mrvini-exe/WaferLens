#pragma once

#include <cstddef>

#include "waferlens/ops.hpp"
#include "waferlens/tensor.hpp"

namespace waferlens {

// Write every receptive field as one column:
//
//   out[(c * K + ky) * K + kx][row * W_out + col] = x[c][row*stride + ky - pad][col*stride + kx - pad]
//
// `out` has s.patch() rows and s.out_pixels() columns. A convolution is then the
// matrix product  Y[C_out x pixels] = W[C_out x patch] * out[patch x pixels].
void im2col(const ConvShape& s, const float* x, float* out);

// C += A * B for row-major matrices: A is m x k, B is k x n, C is m x n.
//
// i-j-k computes one element of C at a time and walks down a column of B, which
// touches a new cache line at every step.
void gemm_ijk(std::size_t m, std::size_t n, std::size_t k, const float* a, const float* b,
              float* c);
// i-k-j does the same work but walks along rows of B and C.
void gemm_ikj(std::size_t m, std::size_t n, std::size_t k, const float* a, const float* b,
              float* c);
// i-k-j compiled without auto-vectorization, to tell the two effects apart: a
// better access pattern, and a loop that the compiler can vectorize.
void gemm_ikj_scalar(std::size_t m, std::size_t n, std::size_t k, const float* a, const float* b,
                     float* c);

// Cache blocking for this project's CPU (i5-1135G7, per core: 48 KiB L1d, 1.25 MiB L2).
//
// The innermost loops touch one sliver of B (16 columns) and one of A (6 rows),
// each `depth` deep:  288 * (16 + 6) * 4 B = 24.8 KiB, about half of L1.
inline constexpr std::size_t kMaxDepth = 288;
// The packed block of B stays in L2, next to the packed weights (at most 144 KiB
// per depth block in WaferNet-Mini) and the block of C being written.
inline constexpr std::size_t kPackedBytes = 512 * 1024;

// Columns of B packed at once, for a block `depth` deep. A multiple of 16.
std::size_t columns_per_block(std::size_t depth);

// The m x k weight matrix, cut into depth blocks and slivers of 6 rows so that
// the micro-kernel reads it strictly in sequence. Weights never change, so this
// happens once, when the model is loaded.
class PackedWeights {
 public:
  PackedWeights() = default;
  PackedWeights(std::size_t m, std::size_t k, const float* a);

  std::size_t rows() const noexcept { return m_; }
  std::size_t depth() const noexcept { return k_; }
  // Sliver starting at row `i` (a multiple of 6) of the depth block starting at `p`.
  const float* sliver(std::size_t p, std::size_t i, std::size_t block_depth) const noexcept {
    return data_.data() + padded_rows_ * p + i * block_depth;
  }

 private:
  std::size_t m_ = 0, k_ = 0, padded_rows_ = 0;
  Tensor<float> data_;
};

// Floats of scratch space that gemm_packed needs for k x n columns.
std::size_t packed_scratch_size(std::size_t k, std::size_t n);

}  // namespace waferlens
