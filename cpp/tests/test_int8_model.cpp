#include "waferlens/int8_model.hpp"

#include <algorithm>
#include <cstring>
#include <fstream>
#include <iterator>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "../src/int8_kernels.hpp"
#include "artifacts.hpp"
#include "compare.hpp"
#include "temp_file.hpp"
#include "waferlens/npy.hpp"

namespace {

using namespace waferlens;

std::filesystem::path golden(const std::string& name) { return artifacts_dir() / "golden" / name; }
std::filesystem::path int8_path() {
  return artifacts_dir() / "models" / "wafernet_int8_minmax.wlint8";
}

std::vector<const Int8Kernels*> usable_kernels() {
  std::vector<const Int8Kernels*> all{&kInt8Generic};
  const CpuFeatures cpu = detect_cpu_features();
  CpuFeatures step;
  for (bool CpuFeatures::*flag :
       {&CpuFeatures::avx2, &CpuFeatures::fma, &CpuFeatures::avx512f, &CpuFeatures::avx512vnni}) {
    step.*flag = cpu.*flag;
    const Int8Kernels* best = &select_int8_kernels(step);
    if (best != all.back()) all.push_back(best);
  }
  return all;
}

TEST(Requantize, RoundsHalvesToEvenAndClamps) {
  EXPECT_EQ(requantize_one(5, 0.5f, 0), 2);  // 2.5 -> 2
  EXPECT_EQ(requantize_one(7, 0.5f, 0), 4);  // 3.5 -> 4
  EXPECT_EQ(requantize_one(-5, 0.5f, 10), 8);
  EXPECT_EQ(requantize_one(-1000, 1.0f, 10), 0);
  EXPECT_EQ(requantize_one(2'000'000'000, 1000.0f, 10), 255);  // far outside int32
}

TEST(Requantize, EveryKernelAgreesWithTheScalarFormula) {
  std::mt19937 rng(1);
  std::uniform_int_distribution<std::int32_t> values(-3'000'000, 3'000'000);
  for (const Int8Kernels* kernels : usable_kernels()) {
    for (float multiplier : {0.5f, 0.25f, 1e-4f, 3.7e-3f}) {
      for (int zero : {0, 149, 255}) {
        std::int32_t acc[kNr8];
        for (int round = 0; round < 200; ++round) {
          for (std::size_t j = 0; j < kNr8; ++j) {
            acc[j] = round % 2 ? values(rng) : values(rng) % 600;  // many exact halves
          }
          std::uint8_t out[kNr8];
          kernels->requantize(acc, 17, multiplier, zero, out);
          for (std::size_t j = 0; j < kNr8; ++j) {
            ASSERT_EQ(out[j], requantize_one(std::int64_t{acc[j]} + 17, multiplier, zero))
                << kernels->name << " acc " << acc[j];
          }
        }
      }
    }
  }
}

TEST(Int8Multiply, ExtremeValuesDoNotSaturate) {
  // 255 x -128 and 255 x 127 everywhere: the case in which vpmaddubsw is wrong.
  constexpr std::size_t kGroups = 144;  // depth 576, as in conv 5
  Tensor<std::int8_t> a({kGroups * 4 * kMr8});
  Tensor<std::uint8_t> b({kGroups * 4 * kNr8});
  std::fill(b.begin(), b.end(), std::uint8_t{255});
  for (std::size_t i = 0; i < a.size(); ++i) a[i] = i / 4 % kMr8 % 2 ? 127 : -128;
  for (const Int8Kernels* kernels : usable_kernels()) {
    std::int32_t acc[kMr8 * kNr8];
    kernels->multiply(kGroups, a.data(), b.data(), acc, kMr8);
    for (std::size_t r = 0; r < kMr8; ++r) {
      for (std::size_t j = 0; j < kNr8; ++j) {
        ASSERT_EQ(acc[r * kNr8 + j], 576 * 255 * (r % 2 ? 127 : -128)) << kernels->name;
      }
    }
  }
}

// One convolution as a whole model, followed by the pooling that a model needs.
Int8File one_convolution(const ConvShape& s, int in_zero, int out_zero, unsigned seed) {
  std::mt19937 rng(seed);
  std::uniform_int_distribution<int> weights(-128, 127), biases(-20000, 20000);
  Int8File file;
  file.in_channels = static_cast<std::uint32_t>(s.in_channels);
  file.in_height = static_cast<std::uint32_t>(s.in_height);
  file.in_width = static_cast<std::uint32_t>(s.in_width);
  file.num_classes = static_cast<std::uint32_t>(s.out_channels);
  Int8Layer conv;
  conv.op = LayerOp::kConv2d;
  conv.in_channels = file.in_channels;
  conv.out_channels = file.num_classes;
  conv.kernel = static_cast<std::uint32_t>(s.kernel);
  conv.stride = static_cast<std::uint32_t>(s.stride);
  conv.padding = static_cast<std::uint32_t>(s.padding);
  conv.in = {1.0f, in_zero};
  conv.out = {1.0f, out_zero};
  conv.weight = Tensor<std::int8_t>({s.out_channels, s.in_channels, s.kernel, s.kernel});
  for (auto& w : conv.weight) w = static_cast<std::int8_t>(weights(rng));
  conv.weight_scale = Tensor<float>({s.out_channels});
  conv.bias = Tensor<std::int32_t>({s.out_channels});
  for (std::size_t c = 0; c < s.out_channels; ++c) {
    conv.weight_scale[c] = 0.001f + 0.0003f * static_cast<float>(c % 7);
    conv.bias[c] = biases(rng);
  }
  Int8Layer pool;
  pool.op = LayerOp::kGlobalAvgPool;
  pool.in_channels = pool.out_channels = file.num_classes;
  pool.in = pool.out = conv.out;
  file.layers.push_back(std::move(conv));
  file.layers.push_back(std::move(pool));
  return file;
}

Int8Options with(Int8Kernel kernel, int threads = 1) {
  Int8Options options;
  options.kernel = kernel;
  options.threads = threads;
  return options;
}

TEST(Int8Conv, EveryKernelGivesTheSameIntegersAsTheReference) {
  const ConvShape shapes[] = {
      {3, 16, 64, 64, 3, 1, 1}, {16, 32, 64, 64, 3, 2, 1}, {64, 128, 16, 16, 3, 2, 1},
      {1, 1, 1, 1, 1, 1, 0},    {5, 7, 13, 9, 3, 2, 1},    {2, 13, 11, 17, 5, 3, 2},
      {3, 5, 6, 6, 6, 1, 0},    {2, 9, 24, 24, 3, 1, 1},   {3, 4, 48, 47, 3, 2, 1},
  };
  std::mt19937 rng(9);
  std::uniform_int_distribution<int> bytes(0, 255);
  for (const ConvShape& s : shapes) {
    for (const auto& [in_zero, out_zero] : {std::pair{0, 0}, std::pair{131, 77}}) {
      std::vector<float> x(s.in_size());
      for (float& v : x) v = static_cast<float>(bytes(rng) - in_zero);
      std::vector<float> logits(s.out_channels);
      const auto first_layer = [&](Int8Options options) {
        std::vector<std::uint8_t> y;
        Int8Model(one_convolution(s, in_zero, out_zero, 4), options)
            .run(x.data(), logits.data(),
                 [&](std::size_t layer, const std::uint8_t* out, std::size_t size) {
                   if (layer == 0) y.assign(out, out + size);
                 });
        return y;
      };
      const auto expected = first_layer(with(Int8Kernel::kReference));
      ASSERT_EQ(expected.size(), s.out_size());
      EXPECT_EQ(first_layer(with(Int8Kernel::kPacked)), expected);
      for (int threads : {1, 2, 3, 4, 8}) {
        EXPECT_EQ(first_layer(with(Int8Kernel::kSimd, threads)), expected) << threads;
      }
      Int8Options avx2_only = with(Int8Kernel::kSimd);
      avx2_only.cpu.avx512f = avx2_only.cpu.avx512vnni = false;
      EXPECT_EQ(first_layer(avx2_only), expected);
    }
  }
}

class Int8Parity : public ::testing::TestWithParam<Int8Options> {};

TEST_P(Int8Parity, LogitsEqualOnnxRuntimeExactly) {
  SKIP_WITHOUT(golden("int8_minmax_logits.npy"));
  const Int8Model model(load_wlint8(int8_path()), GetParam());
  const auto expected = load_npy<float>(golden("int8_minmax_logits.npy"));
  const auto actual = model.run(load_npy<float>(golden("inputs.npy")));
  ASSERT_EQ(actual.shape(), expected.shape());
  EXPECT_EQ(max_abs_diff(actual.data(), expected.data(), actual.size()), 0.0f)
      << model.instruction_set();
}

INSTANTIATE_TEST_SUITE_P(Kernels, Int8Parity,
                         ::testing::Values(with(Int8Kernel::kReference), with(Int8Kernel::kPacked),
                                           with(Int8Kernel::kSimd), with(Int8Kernel::kSimd, 4)),
                         [](const auto& param) {
                           return to_string(param.param.kernel) + "_" +
                                  std::to_string(param.param.threads);
                         });

TEST(Int8Model, CarriesItsOwnOperatingPoint) {
  const Int8Model model(load_wlint8(int8_path()));
  EXPECT_NEAR(model.operating_point().temperature, 0.4727, 1e-3);
  ASSERT_TRUE(model.operating_point().msp_threshold.has_value());
  EXPECT_NEAR(*model.operating_point().msp_threshold, 0.3160, 1e-3);
}

TEST(Int8Model, RefusesSumsThatCouldOverflow) {
  auto file = one_convolution({1, 2, 4, 4, 3, 1, 1}, 0, 0, 1);
  file.layers[0].bias[1] = 2'147'000'000;
  EXPECT_THROW(Int8Model(std::move(file)), std::invalid_argument);
}

TEST(Int8Model, RejectsBadOptionsAndInput) {
  EXPECT_THROW(Int8Model(load_wlint8(int8_path()), with(Int8Kernel::kSimd, 0)),
               std::invalid_argument);
  EXPECT_THROW(Int8Model(load_wlint8(int8_path()), with(Int8Kernel::kReference, 2)),
               std::invalid_argument);
  EXPECT_THROW(Int8Model(load_wlint8(int8_path())).run(Tensor<float>({1, 3, 8, 8})),
               std::invalid_argument);
  EXPECT_EQ(int8_kernel_from_string("int8_packed"), Int8Kernel::kPacked);
  EXPECT_THROW(int8_kernel_from_string("simd"), std::invalid_argument);
}

TEST(LoadWlint8, RejectsDamagedFiles) {
  std::ifstream in(int8_path(), std::ios::binary);
  const std::string good((std::istreambuf_iterator<char>(in)), {});
  ASSERT_GT(good.size(), 64u * 9u);
  const auto refuses = [](std::string bytes) {
    const TempFile file(bytes);
    EXPECT_THROW(load_wlint8(file.path()), std::runtime_error);
  };
  const auto with_value = [&](std::size_t offset, auto value) {
    std::string bytes = good;
    std::memcpy(bytes.data() + offset, &value, sizeof(value));
    return bytes;
  };
  const TempFile intact(good);
  EXPECT_NO_THROW(load_wlint8(intact.path()));
  refuses("");
  refuses(good.substr(0, 40));
  refuses(good.substr(0, good.size() - 1));
  refuses(with_value(good.size() - 1, char(good.back() ^ 1)));   // payload byte: CRC
  refuses(with_value(8, std::uint32_t{2}));                      // version
  refuses(with_value(12, std::uint32_t{1000}));                  // layer count
  refuses(with_value(64 + 0, std::uint32_t{9}));                 // op
  refuses(with_value(64 + 8, std::uint32_t{0xFFFFFFFF}));        // output channels
  refuses(with_value(64 + 12, std::uint32_t{0x7FFFFFFF}));       // kernel: huge size
  refuses(with_value(64 + 24, std::int32_t{256}));               // zero point
  refuses(with_value(64 + 32, 0.0f));                            // scale
  refuses(with_value(64 + 36, 0.5f));                            // scale chain
  refuses(with_value(64 + 40, std::uint64_t{0xFFFFFFFFFFFFFFC0}));  // weight offset
}

}  // namespace
