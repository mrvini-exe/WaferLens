#include "waferlens/cpu_model.hpp"

#include <cmath>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <gtest/gtest.h>

#include "artifacts.hpp"
#include "compare.hpp"
#include "waferlens/npy.hpp"

namespace {

using namespace waferlens;

constexpr float kGate = 1e-5f;  // CLAUDE.md: hard parity gate against PyTorch
const char* const kLayerFiles[] = {"layer_0_conv2d", "layer_1_conv2d", "layer_2_conv2d",
                                   "layer_3_conv2d", "layer_4_conv2d", "layer_5_conv2d",
                                   "layer_6_global_avg_pool", "layer_7_linear"};

std::filesystem::path golden(const std::string& name) { return artifacts_dir() / "golden" / name; }
WlbinModel wafernet() { return load_wlbin(artifacts_dir() / "models" / "wafernet.wlbin"); }

struct Config {
  RuntimeOptions options;
  std::string name;
};

class Parity : public ::testing::TestWithParam<Config> {};

TEST_P(Parity, EveryLayerMatchesPyTorch) {
  SKIP_WITHOUT(golden("layer_0_conv2d.npy"));
  const CpuModel model(wafernet(), GetParam().options);
  const auto inputs = load_npy<float>(golden("inputs.npy"));
  std::vector<Tensor<float>> expected;
  for (const char* file : kLayerFiles) {
    expected.push_back(load_npy<float>(golden(std::string(file) + ".npy")));
  }
  ASSERT_EQ(model.layers().size(), expected.size());
  std::vector<float> worst(expected.size());
  const std::size_t samples = expected[0].shape()[0];
  std::vector<float> logits(model.num_classes());
  for (std::size_t n = 0; n < samples; ++n) {
    std::size_t seen = 0;
    model.run(inputs.data() + n * model.input_size(), logits.data(),
              [&](std::size_t layer, const float* y, std::size_t size) {
                ASSERT_EQ(size * samples, expected[layer].size());
                const float diff = max_abs_diff(y, expected[layer].data() + n * size, size);
                if (!(diff <= worst[layer])) worst[layer] = diff;
                ++seen;
              });
    ASSERT_EQ(seen, expected.size());
  }
  for (std::size_t i = 0; i < worst.size(); ++i) {
    std::cout << kLayerFiles[i] << " max_abs_diff = " << worst[i] << "\n";
    EXPECT_LT(worst[i], kGate) << kLayerFiles[i];
  }
}

TEST_P(Parity, LogitsMatchPyTorch) {
  SKIP_WITHOUT(golden("logits.npy"));
  const CpuModel model(wafernet(), GetParam().options);
  const auto expected = load_npy<float>(golden("logits.npy"));
  const auto actual = model.run(load_npy<float>(golden("inputs.npy")));
  ASSERT_EQ(actual.shape(), expected.shape());
  const float diff = max_abs_diff(actual.data(), expected.data(), actual.size());
  std::cout << "logits max_abs_diff = " << diff << "\n";
  EXPECT_LT(diff, kGate);
}

RuntimeOptions with(Kernel kernel, int threads = 1) {
  RuntimeOptions options;
  options.threads = threads;
  options.kernel = kernel;
  return options;
}
RuntimeOptions without_simd(Kernel kernel) {
  RuntimeOptions options = with(kernel);
  options.cpu = {};
  return options;
}

INSTANTIATE_TEST_SUITE_P(
    Kernels, Parity,
    ::testing::Values(Config{with(Kernel::kNaive), "naive"}, Config{with(Kernel::kIjk), "ijk"},
                      Config{with(Kernel::kIkjScalar), "ikj_scalar"},
                      Config{with(Kernel::kIkj), "ikj"}, Config{with(Kernel::kBlocked), "blocked"},
                      Config{with(Kernel::kSimd), "simd"},
                      Config{without_simd(Kernel::kSimd), "simd_fallback"},
                      Config{with(Kernel::kFused), "fused"},
                      Config{without_simd(Kernel::kFused), "fused_fallback"},
                      Config{with(Kernel::kFused, 2), "fused_2_threads"},
                      Config{with(Kernel::kFused, 4), "fused_4_threads"},
                      Config{with(Kernel::kFused, 8), "fused_8_threads"}),
    [](const auto& param) { return param.param.name; });

TEST(CpuModel, ScoresAWaferLikeTheServingCode) {
  SKIP_WITHOUT(golden("logits.npy"));
  const CpuModel model(wafernet());
  const auto x = load_npy<float>(golden("inputs.npy"));
  const auto z = load_npy<float>(golden("logits.npy"));
  const auto point = model.operating_point();
  std::vector<float> logits(model.num_classes()), p(model.num_classes());
  model.run(x.data(), logits.data());
  const Decision ours = decide(logits.data(), logits.size(), point);
  const Decision reference = decide(z.data(), logits.size(), point);
  EXPECT_EQ(ours.predicted, reference.predicted);
  EXPECT_NEAR(ours.energy, reference.energy, 1e-5);
  EXPECT_NEAR(ours.msp, reference.msp, 1e-5);
  softmax(logits.data(), logits.size(), static_cast<float>(point.temperature), p.data());
  EXPECT_NEAR(p[ours.predicted], ours.confidence, 1e-5);
}

TEST(CpuModel, ThreadCountDoesNotChangeASingleBit) {
  SKIP_WITHOUT(golden("inputs.npy"));
  const auto x = load_npy<float>(golden("inputs.npy"));
  const auto one = CpuModel(wafernet(), with(Kernel::kFused)).run(x);
  for (int threads : {2, 3, 4, 8}) {
    const auto many = CpuModel(wafernet(), with(Kernel::kFused, threads)).run(x);
    EXPECT_EQ(max_abs_diff(many.data(), one.data(), one.size()), 0.0f) << threads;
  }
}

TEST(CpuModel, OneModelServesSeveralCallersAtOnce) {
  SKIP_WITHOUT(golden("inputs.npy"));
  const auto x = load_npy<float>(golden("inputs.npy"));
  const CpuModel model(wafernet(), with(Kernel::kFused, 2));
  const auto expected = model.run(x);
  std::vector<float> worst(3, NAN);
  std::vector<std::thread> callers;
  for (float& w : worst) {
    callers.emplace_back([&] {
      const auto y = model.run(x);
      w = max_abs_diff(y.data(), expected.data(), y.size());
    });
  }
  for (auto& caller : callers) caller.join();
  EXPECT_EQ(worst, std::vector<float>(3, 0.0f));
}

TEST(CpuModel, RejectsBadInput) {
  EXPECT_THROW(CpuModel(wafernet(), with(Kernel::kFused, 0)), std::invalid_argument);
  EXPECT_THROW(CpuModel(wafernet(), with(Kernel::kSimd, 2)), std::invalid_argument);
  const CpuModel model(wafernet());
  EXPECT_THROW(model.run(Tensor<float>({1, 3, 32, 32})), std::invalid_argument);
  EXPECT_THROW(CpuModel(WlbinModel{}), std::invalid_argument);
  auto no_pooling = wafernet();
  no_pooling.layers.erase(no_pooling.layers.begin() + 6);
  EXPECT_THROW(CpuModel(std::move(no_pooling)), std::invalid_argument);
}

TEST(KernelNames, RoundTrip) {
  for (const char* name : {"naive", "ijk", "ikj_scalar", "ikj", "blocked", "simd", "fused"}) {
    EXPECT_EQ(to_string(kernel_from_string(name)), name);
  }
  EXPECT_THROW(kernel_from_string("magic"), std::invalid_argument);
}

}  // namespace
