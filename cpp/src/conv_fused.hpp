#pragma once

#include <cstddef>

#include "kernels.hpp"
#include "waferlens/gemm.hpp"

namespace waferlens {

// Internal: convolution that gathers im2col columns directly into packed form.
//
// One im2col matrix of WaferNet-Mini is up to 1.1 MiB. Writing it to memory and
// reading it back only to pack it is wasted work, so each thread gathers the
// columns of its own block of pixels straight into its packed buffer. Bias and
// ReLU are applied to a block while it is still in the cache.

// Floats of scratch space for `threads` threads.
std::size_t fused_scratch_size(const ConvShape& s, int threads);

// `scratch` must be 64-byte aligned.
void conv2d_fused(const ConvShape& s, const float* x, const PackedWeights& weight,
                  const float* bias, bool relu, FloatMicroKernel kernel, int threads,
                  float* scratch, float* y);

}  // namespace waferlens
