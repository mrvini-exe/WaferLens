#pragma once

#include <cstddef>

#include "waferlens/ops.hpp"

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

}  // namespace waferlens
