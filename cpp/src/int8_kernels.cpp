#include "int8_kernels.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

#include "parallel.hpp"
#include "waferlens/tensor.hpp"

#if defined(__SSE2__)
#include <emmintrin.h>
#endif

namespace waferlens {
namespace {

std::size_t round_up(std::size_t n, std::size_t step) { return (n + step - 1) / step * step; }

void multiply_generic(std::size_t groups, const std::int8_t* a, const std::uint8_t* b,
                      std::int32_t* acc, std::size_t rows) {
  std::fill_n(acc, kMr8 * kNr8, 0);
  for (std::size_t g = 0; g < groups; ++g, a += 4 * kMr8, b += 4 * kNr8) {
    for (std::size_t r = 0; r < rows; ++r) {
      for (std::size_t j = 0; j < kNr8; ++j) {
        std::int32_t sum = 0;
        for (std::size_t q = 0; q < 4; ++q) sum += std::int32_t{a[4 * r + q]} * b[4 * j + q];
        acc[r * kNr8 + j] += sum;
      }
    }
  }
}

void requantize_generic(const std::int32_t* acc, std::int32_t bias, float multiplier,
                        std::int32_t zero, std::uint8_t* out) {
  for (std::size_t j = 0; j < kNr8; ++j) {
    out[j] = requantize_one(std::int64_t{acc[j]} + bias, multiplier, zero);
  }
}

#if defined(__SSE2__)
// 16 bytes, `stride` (1 or 2) apart, without reading past the last one.
inline __m128i gather16(const std::uint8_t* source, std::size_t stride) {
  const auto load = [](const std::uint8_t* p) {
    return _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
  };
  if (stride == 1) return load(source);
  const __m128i low = _mm_and_si128(load(source), _mm_set1_epi16(0x00FF));  // 0, 2, ... 14
  const __m128i high = _mm_srli_epi16(load(source + 15), 8);                // 16, 18, ... 30
  return _mm_packus_epi16(low, high);
}
inline __m128i gather8(const std::uint8_t* source, std::size_t stride) {
  const auto load = [](const std::uint8_t* p) {
    return _mm_loadl_epi64(reinterpret_cast<const __m128i*>(p));
  };
  if (stride == 1) return load(source);
  const __m128i low = _mm_and_si128(load(source), _mm_set1_epi16(0x00FF));  // 0, 2, 4, 6
  const __m128i high = _mm_srli_epi16(load(source + 7), 8);                 // 8, 10, 12, 14
  const __m128i both = _mm_unpacklo_epi64(low, high);
  return _mm_packus_epi16(both, both);
}
// Bytes of 4 rows, regrouped so that the 4 values of one pixel are neighbours.
inline void store_interleaved(const __m128i* row, std::uint8_t* out) {
  const __m128i ab0 = _mm_unpacklo_epi8(row[0], row[1]), ab1 = _mm_unpackhi_epi8(row[0], row[1]);
  const __m128i cd0 = _mm_unpacklo_epi8(row[2], row[3]), cd1 = _mm_unpackhi_epi8(row[2], row[3]);
  auto* to = reinterpret_cast<__m128i*>(out);
  _mm_store_si128(to, _mm_unpacklo_epi16(ab0, cd0));
  _mm_store_si128(to + 1, _mm_unpackhi_epi16(ab0, cd0));
  _mm_store_si128(to + 2, _mm_unpacklo_epi16(ab1, cd1));
  _mm_store_si128(to + 3, _mm_unpackhi_epi16(ab1, cd1));
}
#endif

struct PaddedBytes {
  const ConvShape& s;
  const std::uint8_t* image;
  std::size_t height, width;  // with padding

  // Pack pixels [j, j + 16) of all im2col rows; pixels beyond the end become 0.
  void pack(std::size_t j, std::uint8_t* out) const {
    const std::size_t patch = s.patch(), pixels = s.out_pixels(), out_width = s.out_width();
    const std::size_t columns = std::min(kNr8, pixels - j);
    const auto offset = [&](std::size_t pixel) {
      return (pixel / out_width * width + pixel % out_width) * s.stride;
    };
    const auto source = [&](std::size_t p) {
      const std::size_t kx = p % s.kernel, ky = p / s.kernel % s.kernel;
      return image + (p / (s.kernel * s.kernel) * height + ky) * width + kx;
    };
    std::size_t p = 0;
#if defined(__SSE2__)
    const std::size_t col = j % out_width;
    const bool full = columns == kNr8 && col + kNr8 <= out_width;
    const bool halves = columns == kNr8 && !full && out_width % 8 == 0 && col % 8 == 0;
    if (s.stride <= 2 && (full || halves)) {
      const std::size_t first = offset(j), second = offset(j + 8);
      for (; p < patch; p += 4, out += 4 * kNr8) {
        __m128i row[4];
        for (std::size_t q = 0; q < 4; ++q) {
          if (p + q >= patch) {
            row[q] = _mm_setzero_si128();
          } else if (full) {
            row[q] = gather16(source(p + q) + first, s.stride);
          } else {
            row[q] = _mm_unpacklo_epi64(gather8(source(p + q) + first, s.stride),
                                        gather8(source(p + q) + second, s.stride));
          }
        }
        store_interleaved(row, out);
      }
      return;
    }
#endif
    for (; p < patch; p += 4, out += 4 * kNr8) {
      for (std::size_t w = 0; w < kNr8; ++w) {
        for (std::size_t q = 0; q < 4; ++q) {
          out[4 * w + q] = w < columns && p + q < patch ? source(p + q)[offset(j + w)]
                                                        : std::uint8_t{0};
        }
      }
    }
  }
};

void pad_channel(const ConvShape& s, const std::uint8_t* x, std::size_t channel, std::uint8_t fill,
                 std::uint8_t* image) {
  const std::size_t width = s.in_width + 2 * s.padding, height = s.in_height + 2 * s.padding;
  std::uint8_t* out = image + channel * height * width;
  const std::uint8_t* in = x + channel * s.in_height * s.in_width;
  std::fill_n(out, height * width, fill);
  out += s.padding * width + s.padding;
  for (std::size_t row = 0; row < s.in_height; ++row, out += width, in += s.in_width) {
    std::copy_n(in, s.in_width, out);
  }
}

std::size_t padded_size(const ConvShape& s) {
  return round_up(s.in_channels * (s.in_height + 2 * s.padding) * (s.in_width + 2 * s.padding),
                  kTensorAlignment);
}
std::size_t sliver_size(const ConvShape& s) {
  return round_up(round_up(s.patch(), 4) * kNr8, kTensorAlignment);
}

}  // namespace

std::uint8_t requantize_one(std::int64_t acc, float multiplier, std::int32_t zero) {
  // Clamp before rounding, so that the conversion to integer cannot overflow.
  const float scaled = static_cast<float>(acc) * multiplier;
  const float low = static_cast<float>(-zero), high = static_cast<float>(255 - zero);
  const float clamped = std::min(std::max(scaled, low), high);
  return static_cast<std::uint8_t>(static_cast<std::int32_t>(std::nearbyint(clamped)) + zero);
}

const Int8Kernels kInt8Generic{"generic", multiply_generic, requantize_generic};

const Int8Kernels& select_int8_kernels(const CpuFeatures& cpu) {
#if defined(__x86_64__)
  if (cpu.avx2) return kInt8Avx2;
#else
  (void)cpu;
#endif
  return kInt8Generic;
}

std::size_t packed_int8_size(std::size_t m, std::size_t k) {
  return round_up(m, kMr8) * round_up(k, 4);
}

void pack_int8_weights(std::size_t m, std::size_t k, const std::int8_t* w, std::int8_t* out) {
  for (std::size_t i = 0; i < m; i += kMr8) {
    for (std::size_t p = 0; p < k; p += 4) {
      for (std::size_t r = 0; r < kMr8; ++r) {
        for (std::size_t q = 0; q < 4; ++q) {
          *out++ = i + r < m && p + q < k ? w[(i + r) * k + p + q] : std::int8_t{0};
        }
      }
    }
  }
}

std::size_t int8_scratch_size(const ConvShape& s, int threads) {
  return padded_size(s) + static_cast<std::size_t>(std::max(threads, 1)) * sliver_size(s);
}

void conv2d_int8(const ConvShape& s, const std::uint8_t* x, const Int8ConvArgs& args,
                 const Int8Kernels& kernels, int threads, std::uint8_t* scratch, std::uint8_t* y) {
  const std::uint8_t* image = x;
  if (s.padding > 0) {
    // Padding means a real 0, whose code is the zero point.
    const auto fill = static_cast<std::uint8_t>(args.in_zero);
    parallel_for(threads, s.in_channels, [&](std::size_t, std::size_t begin, std::size_t end) {
      for (std::size_t c = begin; c < end; ++c) pad_channel(s, x, c, fill, scratch);
    });
    image = scratch;
  }
  const PaddedBytes columns{s, image, s.in_height + 2 * s.padding, s.in_width + 2 * s.padding};
  std::uint8_t* const slivers = scratch + padded_size(s);
  const std::size_t groups = (s.patch() + 3) / 4, pixels = s.out_pixels();

  const auto block = [&](std::size_t t, std::size_t row0, std::size_t row1, std::size_t col0,
                         std::size_t col1) {
    std::uint8_t* const b = slivers + t * sliver_size(s);
    alignas(64) std::int32_t acc[kMr8 * kNr8];
    for (std::size_t j = col0; j < col1; j += kNr8) {
      columns.pack(j, b);
      const std::size_t width = std::min(kNr8, col1 - j);
      for (std::size_t i = row0; i < row1; i += kMr8) {
        const std::size_t rows = std::min(kMr8, row1 - i);
        kernels.multiply(groups, args.packed_weight + i * groups * 4, b, acc, rows);
        for (std::size_t r = 0; r < rows; ++r) {
          std::uint8_t* out = y + (i + r) * pixels + j;
          const float multiplier = args.multiplier[i + r];
          if (width == kNr8) {
            kernels.requantize(acc + r * kNr8, args.bias[i + r], multiplier, args.out_zero, out);
          } else {
            std::uint8_t edge[kNr8];
            kernels.requantize(acc + r * kNr8, args.bias[i + r], multiplier, args.out_zero, edge);
            std::memcpy(out, edge, width);
          }
        }
      }
    }
  };

  // Units of 64 pixels, one cache line of uint8 output, so writers never share one.
  constexpr std::size_t kUnit = kTensorAlignment;
  const std::size_t units = (pixels + kUnit - 1) / kUnit;
  if (units >= static_cast<std::size_t>(threads)) {
    parallel_for(threads, units, [&](std::size_t t, std::size_t begin, std::size_t end) {
      block(t, 0, s.out_channels, begin * kUnit, std::min(end * kUnit, pixels));
    });
    return;
  }
  const std::size_t tiles = (s.out_channels + kMr8 - 1) / kMr8;
  parallel_for(threads, tiles, [&](std::size_t t, std::size_t begin, std::size_t end) {
    block(t, begin * kMr8, std::min(end * kMr8, s.out_channels), 0, pixels);
  });
}

}  // namespace waferlens
