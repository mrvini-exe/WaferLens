#include "waferlens/wafer.hpp"

#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

#include <gtest/gtest.h>

#include "artifacts.hpp"
#include "waferlens/npy.hpp"

namespace {

using waferlens::decide;
using waferlens::encode_wafer;
using waferlens::kInputFloats;
using waferlens::OperatingPoint;
using waferlens::WaferMap;

int die_at(const std::vector<float>& x, std::size_t row, std::size_t col) {
  int die = -1;
  for (std::size_t c = 0; c < 3; ++c) {
    const float v = x[(c * 64 + row) * 64 + col];
    if (v == 1.0f) {
      EXPECT_EQ(die, -1) << "two channels set";
      die = static_cast<int>(c);
    } else {
      EXPECT_EQ(v, 0.0f);
    }
  }
  return die;
}

TEST(EncodeWafer, ReproducesTheGoldenInputs) {
  const auto path = artifacts_dir() / "golden" / "inputs.npy";
  SKIP_WITHOUT(path);
  const auto golden = waferlens::load_npy<float>(path);
  for (std::size_t n = 0; n < golden.shape()[0]; ++n) {
    const std::vector<float> expected(golden.data() + n * kInputFloats,
                                      golden.data() + (n + 1) * kInputFloats);
    WaferMap wafer{64, 64, std::vector<std::uint8_t>(64 * 64)};
    for (std::size_t i = 0; i < 64 * 64; ++i) {
      wafer.dies[i] = static_cast<std::uint8_t>(die_at(expected, i / 64, i % 64));
    }
    std::vector<float> actual(kInputFloats, -1.0f);  // must be overwritten completely
    encode_wafer(wafer, actual.data());
    ASSERT_EQ(actual, expected) << "wafer " << n;
  }
}

TEST(EncodeWafer, SamplesAtPixelCentres) {
  // Expected indices computed by nearest_indices(45, 64) and (200, 64) in Python.
  const std::size_t height = 45, width = 200;
  WaferMap wafer{height, width, std::vector<std::uint8_t>(height * width, 1)};
  wafer.dies[44 * width + 198] = 2;  // last row and last sampled column
  wafer.dies[0 * width + 1] = 0;     // first row and first sampled column
  std::vector<float> x(kInputFloats);
  encode_wafer(wafer, x.data());
  EXPECT_EQ(die_at(x, 63, 63), 2);
  EXPECT_EQ(die_at(x, 0, 0), 0);
  EXPECT_EQ(die_at(x, 63, 62), 1);
  EXPECT_EQ(die_at(x, 1, 0), 1);
}

TEST(EncodeWafer, RejectsBadWafers) {
  std::vector<float> x(kInputFloats);
  EXPECT_THROW(encode_wafer({0, 0, {}}, x.data()), std::invalid_argument);
  EXPECT_THROW(encode_wafer({2, 2, {1, 1, 1}}, x.data()), std::invalid_argument);
  EXPECT_THROW(encode_wafer({1, 1, {3}}, x.data()), std::invalid_argument);
  WaferMap large{200, 200, std::vector<std::uint8_t>(200 * 200, 1)};
  large.dies[0] = 9;  // row 0 is never sampled when shrinking from 200 to 64
  EXPECT_THROW(encode_wafer(large, x.data()), std::invalid_argument);
}

TEST(Decide, MatchesHandComputedScores) {
  const std::vector<float> logits{0.0f, std::log(6.0f), 0.0f};  // probabilities 1/8, 6/8, 1/8
  const auto d = decide(logits.data(), 3, {0.5, -2.0, 0.2});
  EXPECT_EQ(d.predicted, 1u);
  EXPECT_NEAR(d.energy, -std::log(8.0), 1e-6);
  EXPECT_NEAR(d.msp, 0.25, 1e-6);
  EXPECT_NEAR(d.confidence, 36.0 / 38.0, 1e-6);  // T = 0.5 squares the odds
  EXPECT_FALSE(d.unknown_by_energy);             // -2.08 is below -2.0
  EXPECT_TRUE(d.unknown_by_msp);                 // 0.25 is above 0.2
}

TEST(Decide, StaysFiniteAndOrderedForHugeLogits) {
  const std::vector<float> sure{900.0f, 870.0f}, surer{900.0f, 860.0f};
  const auto a = decide(sure.data(), 2, {}), b = decide(surer.data(), 2, {});
  EXPECT_NEAR(a.energy, -900.0, 1e-6);
  EXPECT_GT(a.msp, b.msp);
  EXPECT_GT(b.msp, 0.0);
}

TEST(Decide, WithoutThresholdsNothingIsUnknown) {
  const std::vector<float> logits{0.0f, 0.0f};
  const auto d = decide(logits.data(), 2, OperatingPoint{});
  EXPECT_FALSE(d.unknown_by_energy || d.unknown_by_msp);
}

TEST(Decide, RefusesNaN) {
  const std::vector<float> logits{0.0f, std::numeric_limits<float>::quiet_NaN()};
  EXPECT_THROW(decide(logits.data(), 2, {}), std::runtime_error);
}

}  // namespace
