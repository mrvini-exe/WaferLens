#include "waferlens/gemm.hpp"

#include <random>
#include <vector>

#include <gtest/gtest.h>

#include "../src/gemm_packed.hpp"
#include "../src/kernels.hpp"
#include "compare.hpp"

namespace {

using namespace waferlens;

// Small whole numbers. Every sum stays far below 2^24, so float32 is exact, the
// order of the additions does not matter, and the tests can ask for equality.
std::vector<float> random_values(std::size_t n, unsigned seed) {
  std::mt19937 rng(seed);
  std::uniform_int_distribution<int> values(-9, 9);
  std::vector<float> out(n);
  for (float& v : out) v = static_cast<float>(values(rng));
  return out;
}

// Shapes of the real layers plus awkward ones: sizes that are no multiple of a
// SIMD width, one pixel, no padding, a kernel as large as the image.
const ConvShape kShapes[] = {
    {3, 16, 64, 64, 3, 1, 1}, {16, 32, 64, 64, 3, 2, 1}, {64, 128, 16, 16, 3, 2, 1},
    {1, 1, 1, 1, 1, 1, 0},    {5, 7, 13, 9, 3, 2, 1},    {2, 13, 11, 17, 5, 3, 2},
    {3, 5, 6, 6, 6, 1, 0},    {4, 6, 7, 31, 1, 1, 0},    {70, 3, 5, 5, 3, 1, 1},
};

TEST(Im2col, LaysOutReceptiveFieldsAsColumns) {
  const ConvShape s{1, 1, 3, 3, 2, 1, 0};
  const std::vector<float> x{1, 2, 3, 4, 5, 6, 7, 8, 9};
  std::vector<float> out(16);
  im2col(s, x.data(), out.data());
  EXPECT_EQ(out, (std::vector<float>{1, 2, 4, 5, 2, 3, 5, 6, 4, 5, 7, 8, 5, 6, 8, 9}));
}

TEST(Gemm, HandComputedAndAccumulates) {
  const std::vector<float> a{1, 2, 3, 4}, b{5, 6, 7, 8};
  for (auto* gemm : {gemm_ijk, gemm_ikj, gemm_ikj_scalar}) {
    std::vector<float> c{100, 0, 0, 0};
    gemm(2, 2, 2, a.data(), b.data(), c.data());
    EXPECT_EQ(c, (std::vector<float>{119, 22, 43, 50}));
  }
}

TEST(Gemm, Im2colTimesWeightsIsTheConvolution) {
  for (const ConvShape& s : kShapes) {
    const auto x = random_values(s.in_size(), 1);
    const auto w = random_values(s.out_channels * s.patch(), 2);
    const std::vector<float> no_bias(s.out_channels);
    std::vector<float> expected(s.out_size()), columns(s.patch() * s.out_pixels());
    conv2d_naive(s, x.data(), w.data(), no_bias.data(), expected.data());
    im2col(s, x.data(), columns.data());
    for (auto* gemm : {gemm_ijk, gemm_ikj, gemm_ikj_scalar}) {
      std::vector<float> y(s.out_size());
      gemm(s.out_channels, s.out_pixels(), s.patch(), w.data(), columns.data(), y.data());
      EXPECT_EQ(max_abs_diff(y.data(), expected.data(), y.size()), 0.0f) << s.in_channels;
    }
  }
}

TEST(PackedGemm, MatchesTheReferenceForEveryShape) {
  for (const ConvShape& s : kShapes) {
    const auto x = random_values(s.in_size(), 3);
    const auto w = random_values(s.out_channels * s.patch(), 4);
    const std::size_t m = s.out_channels, n = s.out_pixels(), k = s.patch();
    std::vector<float> columns(k * n), expected(m * n, 0.5f), y(m * n, 0.5f);
    im2col(s, x.data(), columns.data());
    gemm_ijk(m, n, k, w.data(), columns.data(), expected.data());
    const PackedWeights packed(m, k, w.data());
    Tensor<float> scratch({packed_scratch_size(k, n)});
    gemm_packed(packed, 0, n, y.data(), n, float_kernel_generic, scratch.data(),
                MatrixColumns{columns.data(), n});
    EXPECT_EQ(max_abs_diff(y.data(), expected.data(), y.size()), 0.0f) << k << "x" << n;
  }
}

TEST(PackedGemm, BlocksFitTheirCaches) {
  const std::size_t l1 = kMaxDepth * (kMr + kNr) * sizeof(float);
  EXPECT_LE(l1, 48u * 1024u * 2 / 3);
  for (std::size_t depth : {27u, 144u, 288u}) {
    const std::size_t columns = columns_per_block(depth);
    EXPECT_EQ(columns % kNr, 0u);
    EXPECT_LE(columns * depth * sizeof(float), kPackedBytes);
    EXPECT_GT((columns + kNr) * depth * sizeof(float), kPackedBytes);  // and no smaller than needed
  }
  EXPECT_EQ(columns_per_block(1'000'000), kNr);  // never zero, or the loop would not advance
}

}  // namespace
