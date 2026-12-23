#include "waferlens/pipeline.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <fstream>
#include <future>
#include <iterator>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <gtest/gtest.h>

#include "artifacts.hpp"
#include "temp_file.hpp"

namespace {

using waferlens::OrtModel;
using waferlens::PipelineOptions;
using waferlens::run_pipeline;
using waferlens::Tensor;
using waferlens::WaferMap;
using waferlens::WaferResult;

const OrtModel& model() {
  static const OrtModel instance(artifacts_dir() / "models" / "wafernet.onnx");
  return instance;
}

// Different for each index, and quick to rebuild when checking the results.
WaferMap make_wafer(std::uint64_t index) {
  WaferMap wafer{30, 40, std::vector<std::uint8_t>(30 * 40, 1)};
  for (std::size_t i = 0; i < wafer.dies.size(); ++i) {
    if ((i * 7 + index * 13) % (5 + index % 11) == 0) wafer.dies[i] = 2;
  }
  return wafer;
}

auto source_of(std::uint64_t count) {
  return [next = std::uint64_t{0}, count]() mutable -> std::optional<WaferMap> {
    if (next == count) return std::nullopt;
    return make_wafer(next++);
  };
}

PipelineOptions with(int workers, std::size_t capacity = 4) {
  PipelineOptions options;
  options.workers = workers;
  options.queue_capacity = capacity;
  return options;
}

// Fail instead of hanging forever if the pipeline deadlocks.
template <typename F>
void within_deadline(F body) {
  auto done = std::async(std::launch::async, body);
  if (done.wait_for(std::chrono::seconds(30)) != std::future_status::ready) {
    std::cerr << "pipeline deadlocked\n";
    std::abort();
  }
  done.get();
}

class PipelineWorkers : public ::testing::TestWithParam<int> {};

TEST_P(PipelineWorkers, EveryWaferGetsItsOwnResultOnce) {
  constexpr std::uint64_t kWafers = 60;
  std::vector<WaferResult> results;
  std::uint64_t count = 0;
  within_deadline([&] {
    count = run_pipeline(model(), with(GetParam()), source_of(kWafers),
                         [&](const WaferResult& r) { results.push_back(r); });
  });
  EXPECT_EQ(count, kWafers);
  ASSERT_EQ(results.size(), kWafers);
  std::sort(results.begin(), results.end(), [](auto& a, auto& b) { return a.id < b.id; });

  Tensor<float> x({1, 3, 64, 64});
  for (std::uint64_t i = 0; i < kWafers; ++i) {
    ASSERT_EQ(results[i].id, i);
    // Energy depends on all logits, so equality means the right wafer was used.
    waferlens::encode_wafer(make_wafer(i), x.data());
    const auto logits = model().run(x);
    const auto expected = waferlens::decide(logits.data(), 8, {});
    ASSERT_EQ(results[i].decision.energy, expected.energy) << "wafer " << i;
    EXPECT_GT(results[i].service_time.count(), 0);
    EXPECT_GE(results[i].queue_wait.count(), 0);
  }
}

INSTANTIATE_TEST_SUITE_P(Counts, PipelineWorkers, ::testing::Values(1, 2, 4));

TEST(Pipeline, AnEmptyStreamFinishes) {
  within_deadline([] {
    EXPECT_EQ(run_pipeline(model(), with(2), source_of(0), [](const WaferResult&) { FAIL(); }), 0u);
  });
}

TEST(Pipeline, ASlowSinkHoldsBackTheSource) {
  // At most: queue (2) + one in each worker (1) + one waiting in push (1).
  std::atomic<int> produced{0}, finished{0};
  int worst = 0;
  auto next = source_of(20);
  within_deadline([&] {
    run_pipeline(
        model(), with(1, 2),
        [&]() {
          ++produced;
          return next();
        },
        [&](const WaferResult&) {
          std::this_thread::sleep_for(std::chrono::milliseconds(5));
          worst = std::max(worst, produced - finished);
          ++finished;
        });
  });
  EXPECT_LE(worst, 4);
}

TEST(Pipeline, ABadWaferStopsThePipelineWithItsError) {
  within_deadline([] {
    int produced = 0;
    const auto source = [&]() -> std::optional<WaferMap> {  // endless without the error
      return ++produced == 5 ? WaferMap{1, 1, {9}} : make_wafer(1);
    };
    EXPECT_THROW(run_pipeline(model(), with(2, 1), source, [](const WaferResult&) {}),
                 std::invalid_argument);
  });
}

TEST(Pipeline, AFailingSourceOrSinkIsReported) {
  within_deadline([] {
    const auto bad_source = []() -> std::optional<WaferMap> { throw std::domain_error("source"); };
    EXPECT_THROW(run_pipeline(model(), with(2), bad_source, [](const WaferResult&) {}),
                 std::domain_error);
    const auto endless = [] { return std::optional<WaferMap>(make_wafer(1)); };
    EXPECT_THROW(run_pipeline(model(), with(2), endless,
                              [](const WaferResult&) { throw std::domain_error("sink"); }),
                 std::domain_error);
  });
}

TEST(Pipeline, RejectsZeroWorkers) {
  EXPECT_THROW(run_pipeline(model(), with(0), source_of(1), [](const WaferResult&) {}),
               std::invalid_argument);
}

TEST(Pipeline, ReadsTheOperatingPointFromTheModel) {
  const auto point = waferlens::operating_point_from(model());
  EXPECT_EQ(point.temperature, *model().metadata_number("temperature"));
  ASSERT_TRUE(point.energy_threshold.has_value());
  EXPECT_EQ(point.energy_threshold, model().metadata_number("energy_threshold"));
  ASSERT_TRUE(point.msp_threshold.has_value());
  EXPECT_EQ(point.msp_threshold, model().metadata_number("msp_threshold"));
}

TEST(Pipeline, RefusesAModelWithoutItsOwnOperatingPoint) {
  // This is what quant.quantize writes before quant.infer has run. Serving it
  // would silently switch off both unknown flags.
  std::ifstream in(artifacts_dir() / "models" / "wafernet.onnx", std::ios::binary);
  std::string bytes((std::istreambuf_iterator<char>(in)), {});
  for (std::size_t at = 0; (at = bytes.find("msp_threshold", at)) != std::string::npos;) {
    bytes.replace(at, 13, "xxx_threshold");
  }
  const TempFile file(bytes);
  const OrtModel unfinished(file.path());
  EXPECT_THROW(waferlens::operating_point_from(unfinished), std::runtime_error);
}

TEST(Pipeline, AFailedSinkIsNeverCalledAgain) {
  for (int round = 0; round < 20; ++round) {
    int calls = 0;
    within_deadline([&] {
      const auto endless = [] { return std::optional<WaferMap>(make_wafer(1)); };
      EXPECT_THROW(run_pipeline(model(), with(4), endless,
                                [&](const WaferResult&) {
                                  ++calls;
                                  // Give the other workers time to queue up behind this call.
                                  std::this_thread::sleep_for(std::chrono::milliseconds(5));
                                  throw std::domain_error("sink");
                                }),
                   std::domain_error);
    });
    ASSERT_EQ(calls, 1);
  }
}

}  // namespace
