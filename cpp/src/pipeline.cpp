#include "waferlens/pipeline.hpp"

#include <atomic>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "waferlens/ring_buffer.hpp"

namespace waferlens {
namespace {

struct Job {
  std::uint64_t id = 0;
  WaferMap wafer;
  Clock::time_point arrived;
};

}  // namespace

OperatingPoint operating_point_from(const OrtModel& model) {
  const auto required = [&](const char* key) {
    const auto value = model.metadata_number(key);
    if (!value) {
      throw std::runtime_error(std::string("model has no ") + key +
                               "; run `python -m waferlens.quant.infer`");
    }
    return *value;
  };
  OperatingPoint point;
  point.temperature = required("temperature");
  point.energy_threshold = required("energy_threshold");
  point.msp_threshold = required("msp_threshold");
  if (!(point.temperature > 0)) throw std::runtime_error("model temperature must be positive");
  return point;
}

std::uint64_t run_pipeline(const OrtModel& model, const PipelineOptions& options,
                           const std::function<std::optional<WaferMap>()>& source,
                           const std::function<void(const WaferResult&)>& sink) {
  if (options.workers < 1) throw std::invalid_argument("workers must be positive");
  if (model.input_size() != kInputFloats) {
    throw std::invalid_argument("model does not take 3x64x64 wafers");
  }
  RingBuffer<Job> queue(options.queue_capacity);
  std::mutex sink_mutex;
  std::mutex error_mutex;
  std::exception_ptr first_error;
  std::atomic<bool> failed{false};
  std::uint64_t classified = 0;  // guarded by sink_mutex

  // Closing the queue is what frees a producer blocked on a full queue.
  const auto fail = [&] {
    {
      std::lock_guard lock(error_mutex);
      if (!first_error) first_error = std::current_exception();
    }
    failed = true;
    queue.close();
  };

  const auto work = [&] {
    try {
      Tensor<float> input({1, 3, kImageSize, kImageSize});  // reused for every wafer
      Tensor<float> logits({1, model.num_classes()});
      while (auto job = queue.pop()) {
        if (failed) return;
        const auto started = Clock::now();
        encode_wafer(job->wafer, input.data());
        model.run(input.data(), 1, logits.data());
        WaferResult result;
        result.id = job->id;
        result.decision = decide(logits.data(), model.num_classes(), options.operating_point);
        result.queue_wait = started - job->arrived;
        result.service_time = Clock::now() - started;
        std::lock_guard lock(sink_mutex);
        if (failed) return;  // another worker may have failed while this one waited
        try {
          sink(result);
        } catch (...) {  // record it before the lock lets the next worker in
          fail();
          return;
        }
        ++classified;
      }
    } catch (...) {
      fail();
    }
  };

  std::vector<std::thread> workers;
  try {
    for (int i = 0; i < options.workers; ++i) workers.emplace_back(work);
    std::uint64_t id = 0;
    while (auto wafer = source()) {
      if (!queue.push(Job{id++, std::move(*wafer), Clock::now()})) break;
    }
    queue.close();
  } catch (...) {  // from the source, or from starting a thread
    fail();
  }
  for (auto& worker : workers) worker.join();
  if (first_error) std::rethrow_exception(first_error);
  return classified;
}

}  // namespace waferlens
