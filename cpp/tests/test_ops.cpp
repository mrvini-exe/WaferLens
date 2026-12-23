#include "waferlens/ops.hpp"

#include <cmath>
#include <stdexcept>
#include <vector>

#include <gtest/gtest.h>

namespace {

using waferlens::ConvShape;

TEST(Conv2d, MatchesAHandComputedExample) {
  // 3x3 image, 2x2 kernel, no padding: four windows.
  const ConvShape s{1, 1, 3, 3, 2, 1, 0};
  const std::vector<float> x{1, 2, 3, 4, 5, 6, 7, 8, 9}, w{1, 0, 0, -1}, b{10};
  std::vector<float> y(4);
  waferlens::conv2d_naive(s, x.data(), w.data(), b.data(), y.data());
  EXPECT_EQ(y, (std::vector<float>{6, 6, 6, 6}));  // 10 + x[i][j] - x[i+1][j+1]
}

TEST(Conv2d, PadsWithZerosAndDoesNotFlipTheKernel) {
  const ConvShape s{1, 1, 2, 2, 3, 1, 1};
  const std::vector<float> x{1, 2, 3, 4}, w{0, 0, 0, 0, 0, 1, 0, 0, 0}, b{0};
  std::vector<float> y(4);
  waferlens::conv2d_naive(s, x.data(), w.data(), b.data(), y.data());
  EXPECT_EQ(y, (std::vector<float>{2, 0, 4, 0}));  // each pixel sees its right neighbour
}

TEST(Conv2d, StrideAndChannels) {
  const ConvShape s{2, 2, 4, 4, 1, 2, 0};
  std::vector<float> x(32);
  for (std::size_t i = 0; i < x.size(); ++i) x[i] = static_cast<float>(i);
  const std::vector<float> w{1, 0, 1, 1}, b{0, 100};
  std::vector<float> y(8);
  ASSERT_EQ(s.out_size(), y.size());
  waferlens::conv2d_naive(s, x.data(), w.data(), b.data(), y.data());
  EXPECT_EQ(y, (std::vector<float>{0, 2, 8, 10, 116, 120, 132, 136}));
}

TEST(ConvShape, RejectsWhatDoesNotFit) {
  EXPECT_NO_THROW(waferlens::validate({3, 16, 64, 64, 3, 2, 1}));
  EXPECT_THROW(waferlens::validate({3, 16, 64, 64, 3, 0, 1}), std::invalid_argument);
  EXPECT_THROW(waferlens::validate({3, 16, 2, 64, 5, 1, 1}), std::invalid_argument);
  EXPECT_THROW(waferlens::validate({3, 16, 64, 64, 3, 1, 3}), std::invalid_argument);
  EXPECT_THROW(waferlens::validate({0, 16, 64, 64, 3, 1, 1}), std::invalid_argument);
}

TEST(Relu, KeepsPositivesOnly) {
  std::vector<float> x{-1, 0, 2, -0.5f};
  waferlens::relu(x.data(), x.size());
  EXPECT_EQ(x, (std::vector<float>{0, 0, 2, 0}));
}

TEST(MaxPool2d, TakesTheLargestOfEachWindow) {
  const ConvShape s{1, 1, 4, 4, 2, 2, 0};
  const std::vector<float> x{1, 5, 2, 0, 3, 4, 1, 7, -9, -2, -1, -1, -3, -4, -6, -8};
  std::vector<float> y(4);
  waferlens::max_pool2d(s, x.data(), y.data());
  EXPECT_EQ(y, (std::vector<float>{5, 7, -2, -1}));  // negative windows stay negative
}

TEST(MaxPool2d, PaddingNeverWins) {
  const ConvShape s{1, 1, 2, 2, 3, 2, 1};
  const std::vector<float> x{-4, -3, -2, -1};
  float y = 0;
  waferlens::max_pool2d(s, x.data(), &y);
  EXPECT_EQ(y, -1);
}

TEST(GlobalAvgPool, AveragesEachChannel) {
  const std::vector<float> x{1, 2, 3, 6, -1, -1, -1, -1};
  std::vector<float> y(2);
  waferlens::global_avg_pool(x.data(), 2, 4, y.data());
  EXPECT_EQ(y, (std::vector<float>{3, -1}));
}

TEST(Linear, IsWeightTimesInputPlusBias) {
  const std::vector<float> x{1, 2, 3}, w{1, 0, 0, 1, 1, 1}, b{0.5f, -6};
  std::vector<float> y(2);
  waferlens::linear(x.data(), w.data(), b.data(), 3, 2, y.data());
  EXPECT_EQ(y, (std::vector<float>{1.5f, 0}));
}

TEST(Softmax, SumsToOneAndSurvivesLargeLogits) {
  const std::vector<float> z{1000, 1000, 0};
  std::vector<float> p(3);
  waferlens::softmax(z.data(), 3, 1.0f, p.data());
  EXPECT_EQ(p, (std::vector<float>{0.5f, 0.5f, 0}));
  const std::vector<float> two{std::log(3.0f), 0};
  waferlens::softmax(two.data(), 2, 0.5f, p.data());
  EXPECT_NEAR(p[0], 0.9f, 1e-6f);  // 3^2 / (3^2 + 1)
}

}  // namespace
