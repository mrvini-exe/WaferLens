#pragma once

#include <cstddef>
#include <cstdint>

#include "waferlens/cpu_features.hpp"
#include "waferlens/ops.hpp"

// Internal: quantized micro-kernels.
//
// The tile is 8 output channels by 16 pixels. Both operands are packed in groups
// of 4 consecutive depth steps, because the VNNI instruction multiplies 4 byte
// pairs and adds the products to one int32:
//
//   a: groups of [8 rows][4 weights]      int8
//   b: groups of [16 pixels][4 values]    uint8
//
// One sliver of b is at most 576 x 16 = 9 KiB, so unlike FP32 it needs no depth
// blocks to fit L1. A sliver is packed, used for all output channels, and
// overwritten by the next one.
namespace waferlens {

inline constexpr std::size_t kMr8 = 8;
inline constexpr std::size_t kNr8 = 16;

struct Int8Kernels {
  const char* name;
  // acc[8][16] = A * B over `groups` groups of 4. Only `rows` rows are needed.
  void (*multiply)(std::size_t groups, const std::int8_t* a, const std::uint8_t* b,
                   std::int32_t* acc, std::size_t rows);
  // out[j] = clamp(round((acc[j] + bias) * multiplier) + zero, 0, 255) for 16 values.
  // Rounds halves to even, as ONNX Runtime does.
  void (*requantize)(const std::int32_t* acc, std::int32_t bias, float multiplier,
                     std::int32_t zero, std::uint8_t* out);
};

extern const Int8Kernels kInt8Generic;
#if defined(__x86_64__)
extern const Int8Kernels kInt8Avx2;
#endif
const Int8Kernels& select_int8_kernels(const CpuFeatures& cpu);

std::uint8_t requantize_one(std::int64_t acc, float multiplier, std::int32_t zero);

// Packed form of m x k weights: slivers of 8 rows, k rounded up to a multiple of 4.
std::size_t packed_int8_size(std::size_t m, std::size_t k);
void pack_int8_weights(std::size_t m, std::size_t k, const std::int8_t* w, std::int8_t* out);

struct Int8ConvArgs {
  const std::int8_t* packed_weight;
  const std::int32_t* bias;  // zero-point correction already included
  const float* multiplier;
  std::int32_t in_zero, out_zero;
};

// Bytes of scratch space, 64-byte aligned.
std::size_t int8_scratch_size(const ConvShape& s, int threads);
void conv2d_int8(const ConvShape& s, const std::uint8_t* x, const Int8ConvArgs& args,
                 const Int8Kernels& kernels, int threads, std::uint8_t* scratch, std::uint8_t* y);

}  // namespace waferlens
