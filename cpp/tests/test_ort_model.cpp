#include "waferlens/ort_model.hpp"

#include <algorithm>
#include <cmath>
#include <string>
#include <thread>
#include <vector>

#include <gtest/gtest.h>

#include "artifacts.hpp"
#include "waferlens/npy.hpp"

namespace {

using waferlens::load_npy;
using waferlens::OrtModel;
using waferlens::Tensor;

std::filesystem::path model_path(const std::string& name) {
  return artifacts_dir() / "models" / name;
}
std::filesystem::path golden(const std::string& name) { return artifacts_dir() / "golden" / name; }

float max_abs_diff(const Tensor<float>& a, const Tensor<float>& b) {
  float worst = 0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    const float diff = std::fabs(a[i] - b[i]);
    if (!(diff <= worst)) worst = diff;  // written this way so that NaN is kept
  }
  return worst;
}

std::vector<std::ptrdiff_t> argmax(const Tensor<float>& logits) {
  const std::size_t classes = logits.shape()[1];
  std::vector<std::ptrdiff_t> out;
  for (const float* row = logits.begin(); row != logits.end(); row += classes) {
    out.push_back(std::max_element(row, row + classes) - row);
  }
  return out;
}

TEST(OrtModel, Fp32MatchesTheGoldenLogits) {
  SKIP_WITHOUT(golden("logits.npy"));
  const OrtModel model(model_path("wafernet.onnx"));
  const auto expected = load_npy<float>(golden("logits.npy"));
  const auto actual = model.run(load_npy<float>(golden("inputs.npy")));
  ASSERT_EQ(actual.shape(), expected.shape());
  const float diff = max_abs_diff(actual, expected);
  RecordProperty("max_abs_diff", std::to_string(diff));
  std::cout << "max_abs_diff = " << diff << "\n";
  EXPECT_LT(diff, 1e-5f);
}

TEST(OrtModel, ReadsShapesAndMetadata) {
  const OrtModel model(model_path("wafernet.onnx"));
  EXPECT_EQ(model.input_size(), 3u * 64u * 64u);
  EXPECT_EQ(model.num_classes(), 8u);
  EXPECT_EQ(model.metadata("open_set_class"), "\"Donut\"");
  EXPECT_EQ(model.metadata("no such key"), std::nullopt);
  ASSERT_TRUE(model.metadata_number("temperature").has_value());
  EXPECT_GT(*model.metadata_number("temperature"), 0.0);
  EXPECT_THROW(model.metadata_number("open_set_class"), std::exception);
}

TEST(OrtModel, OneSessionGivesTheSameAnswerFromManyThreads) {
  SKIP_WITHOUT(golden("inputs.npy"));
  const OrtModel model(model_path("wafernet.onnx"));
  const auto x = load_npy<float>(golden("inputs.npy"));
  const auto reference = model.run(x);
  std::vector<float> worst(4);
  std::vector<std::thread> threads;
  for (std::size_t t = 0; t < worst.size(); ++t) {
    threads.emplace_back([&, t] {
      for (int i = 0; i < 5; ++i) worst[t] = std::max(worst[t], max_abs_diff(model.run(x), reference));
    });
  }
  for (auto& thread : threads) thread.join();
  for (float w : worst) EXPECT_EQ(w, 0.0f);
}

TEST(OrtModel, RejectsBadArguments) {
  EXPECT_THROW(OrtModel(model_path("no_such_model.onnx")), std::exception);
  EXPECT_THROW(OrtModel(model_path("wafernet.onnx"), 0), std::invalid_argument);
  const OrtModel model(model_path("wafernet.onnx"));
  EXPECT_THROW(model.run(Tensor<float>({1, 3, 32, 32})), std::invalid_argument);
  EXPECT_THROW(model.run(Tensor<float>({3, 64, 64})), std::invalid_argument);
}

class Int8Model : public ::testing::TestWithParam<const char*> {};

TEST_P(Int8Model, LoadsAndAgreesWithTheGoldenPredictions) {
  SKIP_WITHOUT(golden("logits.npy"));
  const OrtModel model(model_path(std::string("wafernet_int8_") + GetParam() + ".onnx"));
  const auto expected = load_npy<float>(golden("logits.npy"));
  const auto actual = model.run(load_npy<float>(golden("inputs.npy")));
  const float diff = max_abs_diff(actual, expected);
  std::cout << "max_abs_diff = " << diff << "\n";
  EXPECT_GT(diff, 1e-3f) << "this looks like the FP32 model";
  const auto a = argmax(actual), b = argmax(expected);
  int same = 0;
  for (std::size_t i = 0; i < a.size(); ++i) same += a[i] == b[i];
  EXPECT_GE(same, 30) << "of " << a.size();
}

// The thresholds were fitted on logits from Python's ONNX Runtime, which can be
// another version. A different integer kernel would make them wrong here.
TEST_P(Int8Model, MatchesTheLogitsPythonComputed) {
  const auto path = golden(std::string("int8_") + GetParam() + "_logits.npy");
  SKIP_WITHOUT(path);
  const OrtModel model(model_path(std::string("wafernet_int8_") + GetParam() + ".onnx"));
  const float diff =
      max_abs_diff(model.run(load_npy<float>(golden("inputs.npy"))), load_npy<float>(path));
  std::cout << "max_abs_diff = " << diff << "\n";
  EXPECT_LT(diff, 1e-5f);
}

INSTANTIATE_TEST_SUITE_P(Quark, Int8Model, ::testing::Values("minmax", "percentile", "entropy"),
                         [](const auto& param) { return std::string(param.param); });

}  // namespace
