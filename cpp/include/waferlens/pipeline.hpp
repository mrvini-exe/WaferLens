#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>

#include "waferlens/ort_model.hpp"
#include "waferlens/wafer.hpp"

namespace waferlens {

using Clock = std::chrono::steady_clock;

struct PipelineOptions {
  int workers = 1;
  std::size_t queue_capacity = 32;
  OperatingPoint operating_point;
};

struct WaferResult {
  std::uint64_t id = 0;  // position in the stream, starting at 0
  Decision decision;
  Clock::duration queue_wait{};    // from arrival until a worker picked it up
  Clock::duration service_time{};  // encode + inference + decision
};

// Temperature and thresholds stored in the ONNX file by waferlens.quant.infer.
// Throws if one is missing, since wafers would then never be flagged as unknown.
OperatingPoint operating_point_from(const OrtModel& model);

// Classify a stream of wafers:
//
//   source (calling thread) -> RingBuffer -> workers -> sink
//
// `source` returns the next wafer, or nullopt at the end of the stream. `sink`
// is called once per wafer from the worker threads, one call at a time, in
// completion order; use WaferResult::id to restore the original order.
//
// If the source, a worker or the sink throws, the pipeline stops, joins its
// threads and rethrows the first error. A `source` that is blocked waiting for a
// wafer delays this until it returns. Returns the number of wafers classified.
std::uint64_t run_pipeline(const OrtModel& model, const PipelineOptions& options,
                           const std::function<std::optional<WaferMap>()>& source,
                           const std::function<void(const WaferResult&)>& sink);

}  // namespace waferlens
