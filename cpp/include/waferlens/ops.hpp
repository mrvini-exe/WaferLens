#pragma once

#include <cstddef>

namespace waferlens {

// Shape of a square-kernel convolution or pooling over one (C, H, W) image.
struct ConvShape {
  std::size_t in_channels = 0, out_channels = 0;
  std::size_t in_height = 0, in_width = 0;
  std::size_t kernel = 0, stride = 1, padding = 0;

  std::size_t out_height() const { return (in_height + 2 * padding - kernel) / stride + 1; }
  std::size_t out_width() const { return (in_width + 2 * padding - kernel) / stride + 1; }
  std::size_t in_size() const { return in_channels * in_height * in_width; }
  std::size_t out_pixels() const { return out_height() * out_width(); }
  std::size_t out_size() const { return out_channels * out_pixels(); }
  std::size_t patch() const { return in_channels * kernel * kernel; }  // weights per output
  std::size_t macs() const { return out_size() * patch(); }
};

// Throws std::invalid_argument if the kernel does not fit or a size is zero.
void validate(const ConvShape& shape);

// Reference operators: the textbook loops, one image, row-major (C, H, W).
// Every faster kernel is compared with these.
void conv2d_naive(const ConvShape& s, const float* x, const float* weight, const float* bias,
                  float* y);
void relu(float* x, std::size_t n);
void max_pool2d(const ConvShape& s, const float* x, float* y);  // padding never wins
void global_avg_pool(const float* x, std::size_t channels, std::size_t pixels, float* y);
void linear(const float* x, const float* weight, const float* bias, std::size_t in,
            std::size_t out, float* y);
void softmax(const float* logits, std::size_t n, float temperature, float* probabilities);

}  // namespace waferlens
