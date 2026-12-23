#include "waferlens/ops.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace waferlens {

void validate(const ConvShape& s) {
  if (s.in_channels == 0 || s.out_channels == 0 || s.in_height == 0 || s.in_width == 0 ||
      s.kernel == 0 || s.stride == 0) {
    throw std::invalid_argument("convolution with a zero size");
  }
  // With padding >= kernel an output would see padding only.
  if (s.padding >= s.kernel || s.in_height + 2 * s.padding < s.kernel ||
      s.in_width + 2 * s.padding < s.kernel) {
    throw std::invalid_argument("kernel, padding and image size do not fit together");
  }
}

void conv2d_naive(const ConvShape& s, const float* x, const float* weight, const float* bias,
                  float* y) {
  const std::size_t height = s.out_height(), width = s.out_width();
  for (std::size_t out = 0; out < s.out_channels; ++out) {
    for (std::size_t row = 0; row < height; ++row) {
      for (std::size_t col = 0; col < width; ++col) {
        float sum = bias[out];
        for (std::size_t in = 0; in < s.in_channels; ++in) {
          for (std::size_t ky = 0; ky < s.kernel; ++ky) {
            for (std::size_t kx = 0; kx < s.kernel; ++kx) {
              // Positions in the padded image; padding is zero, so skip it.
              const std::size_t py = row * s.stride + ky, px = col * s.stride + kx;
              if (py < s.padding || px < s.padding || py - s.padding >= s.in_height ||
                  px - s.padding >= s.in_width) {
                continue;
              }
              sum += weight[((out * s.in_channels + in) * s.kernel + ky) * s.kernel + kx] *
                     x[(in * s.in_height + py - s.padding) * s.in_width + px - s.padding];
            }
          }
        }
        y[(out * height + row) * width + col] = sum;
      }
    }
  }
}

void relu(float* x, std::size_t n) {
  for (std::size_t i = 0; i < n; ++i) x[i] = std::max(x[i], 0.0f);
}

void max_pool2d(const ConvShape& s, const float* x, float* y) {
  if (s.in_channels != s.out_channels) throw std::invalid_argument("pooling keeps the channels");
  const std::size_t height = s.out_height(), width = s.out_width();
  for (std::size_t c = 0; c < s.in_channels; ++c) {
    for (std::size_t row = 0; row < height; ++row) {
      for (std::size_t col = 0; col < width; ++col) {
        // Start at -inf, not 0: a window of negative values has a negative maximum.
        float top = -std::numeric_limits<float>::infinity();
        for (std::size_t ky = 0; ky < s.kernel; ++ky) {
          for (std::size_t kx = 0; kx < s.kernel; ++kx) {
            const std::size_t py = row * s.stride + ky, px = col * s.stride + kx;
            if (py < s.padding || px < s.padding || py - s.padding >= s.in_height ||
                px - s.padding >= s.in_width) {
              continue;
            }
            top = std::max(top,
                           x[(c * s.in_height + py - s.padding) * s.in_width + px - s.padding]);
          }
        }
        y[(c * height + row) * width + col] = top;
      }
    }
  }
}

void global_avg_pool(const float* x, std::size_t channels, std::size_t pixels, float* y) {
  for (std::size_t c = 0; c < channels; ++c) {
    float sum = 0;
    for (std::size_t i = 0; i < pixels; ++i) sum += x[c * pixels + i];
    y[c] = sum / static_cast<float>(pixels);
  }
}

void linear(const float* x, const float* weight, const float* bias, std::size_t in,
            std::size_t out, float* y) {
  for (std::size_t o = 0; o < out; ++o) {
    float sum = bias[o];
    for (std::size_t i = 0; i < in; ++i) sum += weight[o * in + i] * x[i];
    y[o] = sum;
  }
}

void softmax(const float* logits, std::size_t n, float temperature, float* probabilities) {
  if (n == 0) return;
  // Subtracting the maximum keeps exp() from overflowing.
  const float top = *std::max_element(logits, logits + n);
  float sum = 0;
  for (std::size_t i = 0; i < n; ++i) {
    probabilities[i] = std::exp((logits[i] - top) / temperature);
    sum += probabilities[i];
  }
  for (std::size_t i = 0; i < n; ++i) probabilities[i] /= sum;
}

}  // namespace waferlens
