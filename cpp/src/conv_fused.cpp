#include "conv_fused.hpp"

#include <algorithm>
#include <cstring>

#include "gemm_packed.hpp"
#include "parallel.hpp"

namespace waferlens {
namespace {

constexpr std::size_t kLine = kTensorAlignment / sizeof(float);

std::size_t round_up(std::size_t n, std::size_t step) { return (n + step - 1) / step * step; }

using Float4 = float __attribute__((vector_size(16)));

// `Count` floats, `stride` apart. Strides 1 and 2 cover every layer we have.
template <std::size_t Count>
inline void gather(const float* source, std::size_t stride, float* out) {
  if (stride == 1) {
    std::memcpy(out, source, Count * sizeof(float));
  } else if (stride == 2) {
    for (std::size_t i = 0; i < Count; i += 4) {
      Float4 low, high;
      std::memcpy(&low, source + 2 * i, sizeof(low));
      // Ends at the last value needed, so it never reads past the image.
      std::memcpy(&high, source + 2 * i + 3, sizeof(high));
      const Float4 even = __builtin_shufflevector(low, high, 0, 2, 5, 7);
      std::memcpy(out + i, &even, sizeof(even));
    }
  } else {
    for (std::size_t i = 0; i < Count; ++i) out[i] = source[i * stride];
  }
}

// Columns of the im2col matrix, read from an image that already has its border
// of zeros. Row p of the matrix is input channel, kernel row and kernel column.
struct PaddedImage {
  const ConvShape& s;
  const float* image;
  std::size_t height, width;  // with padding

  void pack(std::size_t p0, std::size_t depth, std::size_t j0, std::size_t count,
            float* out) const {
    const std::size_t out_width = s.out_width();
    for (std::size_t j = j0; j < j0 + count; j += kNr) {
      const std::size_t columns = std::min(kNr, j0 + count - j);
      const std::size_t row = j / out_width, col = j % out_width;
      const auto offset = [&](std::size_t pixel) {
        return (pixel / out_width * width + pixel % out_width) * s.stride;
      };
      // 16 pixels of one output row, or 8 at the end of a row and 8 of the next.
      const bool full = columns == kNr && col + kNr <= out_width;
      const bool halves = columns == kNr && !full && out_width % 8 == 0 && col % 8 == 0;
      const std::size_t first = (row * width + col) * s.stride, second = offset(j + 8);
      for (std::size_t p = p0; p < p0 + depth; ++p, out += kNr) {
        const std::size_t kx = p % s.kernel, ky = p / s.kernel % s.kernel;
        const std::size_t channel = p / (s.kernel * s.kernel);
        const float* patch = image + (channel * height + ky) * width + kx;
        if (full) {
          gather<kNr>(patch + first, s.stride, out);
        } else if (halves) {
          gather<8>(patch + first, s.stride, out);
          gather<8>(patch + second, s.stride, out + 8);
        } else {
          for (std::size_t w = 0; w < kNr; ++w) out[w] = w < columns ? patch[offset(j + w)] : 0.0f;
        }
      }
    }
  }
};

void pad_channel(const ConvShape& s, const float* x, std::size_t channel, float* image) {
  const std::size_t width = s.in_width + 2 * s.padding, height = s.in_height + 2 * s.padding;
  float* out = image + channel * height * width;
  const float* in = x + channel * s.in_height * s.in_width;
  std::fill_n(out, s.padding * width, 0.0f);
  out += s.padding * width;
  for (std::size_t row = 0; row < s.in_height; ++row, out += width, in += s.in_width) {
    std::fill_n(out, s.padding, 0.0f);
    std::copy_n(in, s.in_width, out + s.padding);
    std::fill_n(out + s.padding + s.in_width, s.padding, 0.0f);
  }
  std::fill_n(out, s.padding * width, 0.0f);
}

std::size_t padded_size(const ConvShape& s) {
  return round_up(s.in_channels * (s.in_height + 2 * s.padding) * (s.in_width + 2 * s.padding),
                  kLine);
}

std::size_t thread_scratch(const ConvShape& s) {
  return round_up(packed_scratch_size(s.patch(), s.out_pixels()), kLine);
}

}  // namespace

std::size_t fused_scratch_size(const ConvShape& s, int threads) {
  return padded_size(s) + static_cast<std::size_t>(std::max(threads, 1)) * thread_scratch(s);
}

void conv2d_fused(const ConvShape& s, const float* x, const PackedWeights& weight,
                  const float* bias, bool relu, FloatMicroKernel kernel, int threads,
                  float* scratch, float* y) {
  const std::size_t pixels = s.out_pixels();
  const float* image = x;
  if (s.padding > 0) {
    parallel_for(threads, s.in_channels, [&](std::size_t, std::size_t begin, std::size_t end) {
      for (std::size_t c = begin; c < end; ++c) pad_channel(s, x, c, scratch);
    });
    image = scratch;
  }
  const PaddedImage columns{s, image, s.in_height + 2 * s.padding, s.in_width + 2 * s.padding};
  float* const packed = scratch + padded_size(s);
  const std::size_t per_thread = thread_scratch(s);

  const auto block = [&](std::size_t t, std::size_t row0, std::size_t row1, std::size_t col0,
                         std::size_t col1) {
    for (std::size_t c = row0; c < row1; ++c) {
      std::fill(y + c * pixels + col0, y + c * pixels + col1, bias[c]);
    }
    gemm_packed(weight, row0, row1, col0, col1, y, pixels, kernel, packed + t * per_thread,
                columns);
    if (!relu) return;
    for (std::size_t c = row0; c < row1; ++c) {
      for (std::size_t j = col0; j < col1; ++j) {
        float& value = y[c * pixels + j];
        value = std::max(value, 0.0f);
      }
    }
  };

  // Split the pixels in units of 16 floats, which is one cache line, so no two
  // threads write to the same line.
  const std::size_t units = (pixels + kNr - 1) / kNr;
  if (units >= static_cast<std::size_t>(threads)) {
    parallel_for(threads, units, [&](std::size_t t, std::size_t begin, std::size_t end) {
      block(t, 0, s.out_channels, begin * kNr, std::min(end * kNr, pixels));
    });
    return;
  }
  // Too few pixels for that (an 8x8 map has 4 units): split the output channels.
  // Every thread then packs all columns for itself.
  const std::size_t slivers = (s.out_channels + kMr - 1) / kMr;
  parallel_for(threads, slivers, [&](std::size_t t, std::size_t begin, std::size_t end) {
    block(t, begin * kMr, std::min(end * kMr, s.out_channels), 0, pixels);
  });
}

}  // namespace waferlens
