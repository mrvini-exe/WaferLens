// Measure one serving configuration and print one line of JSON.
//
//   ort_bench --model M.onnx --maps maps.npy --workers 2 --intra 1 --wafers 2000
//
// One configuration per process, because peak RSS never goes down again.
// python/src/waferlens/ort_bench.py runs the whole grid and writes the report.
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "waferlens/npy.hpp"
#include "waferlens/pipeline.hpp"
#include "waferlens/stats.hpp"

namespace {

using waferlens::Clock;
using waferlens::percentile;

double milliseconds(Clock::duration d) {
  return std::chrono::duration<double, std::milli>(d).count();
}

// VmHWM belongs to this program image. getrusage's ru_maxrss would also count
// the parent process from before exec().
long peak_rss_kib() {
  std::ifstream status("/proc/self/status");
  for (std::string key; status >> key;) {
    long value = 0;
    if (key == "VmHWM:" && status >> value) return value;
  }
  throw std::runtime_error("no VmHWM in /proc/self/status");
}

void print_latency(const char* name, const std::vector<double>& ms) {
  double sum = 0;
  for (double v : ms) sum += v;
  std::cout << ", \"" << name << "\": {\"mean\": " << sum / static_cast<double>(ms.size());
  for (int p : {50, 95, 99}) std::cout << ", \"p" << p << "\": " << percentile(ms, p);
  std::cout << ", \"max\": " << percentile(ms, 100) << "}";
}

int run(const std::map<std::string, std::string>& args) {
  const auto number = [&](const char* key) { return std::stoi(args.at(key)); };
  const auto maps = waferlens::load_npy<std::uint8_t>(args.at("--maps"));
  if (maps.shape().size() != 3) throw std::runtime_error("--maps must have shape (N, H, W)");
  const std::size_t count = maps.shape()[0], height = maps.shape()[1], width = maps.shape()[2];

  const waferlens::OrtModel model(args.at("--model"), number("--intra"));
  waferlens::PipelineOptions options;
  options.workers = number("--workers");
  options.operating_point = waferlens::operating_point_from(model);

  std::vector<double> service, queue_wait;
  const auto stream = [&](std::size_t wafers) {
    service.clear();
    queue_wait.clear();
    service.reserve(wafers);
    queue_wait.reserve(wafers);
    std::size_t next = 0;
    const auto started = Clock::now();
    waferlens::run_pipeline(
        model, options,
        [&]() -> std::optional<waferlens::WaferMap> {
          if (next == wafers) return std::nullopt;
          const std::uint8_t* map = maps.data() + (next++ % count) * height * width;
          return waferlens::WaferMap{height, width, {map, map + height * width}};
        },
        [&](const waferlens::WaferResult& r) {
          service.push_back(milliseconds(r.service_time));
          queue_wait.push_back(milliseconds(r.queue_wait));
        });
    return milliseconds(Clock::now() - started) / 1000.0;
  };

  stream(200);  // warm-up: caches, arena allocations, CPU frequency
  const auto wafers = static_cast<std::size_t>(number("--wafers"));
  const double seconds = stream(wafers);
  std::cout << "{\"wafers\": " << wafers << ", \"seconds\": " << seconds
            << ", \"wafers_per_second\": " << static_cast<double>(wafers) / seconds;
  print_latency("service_ms", service);
  print_latency("queue_wait_ms", queue_wait);
  std::cout << ", \"peak_rss_mib\": " << static_cast<double>(peak_rss_kib()) / 1024.0 << "}\n";
  return EXIT_SUCCESS;
}

}  // namespace

int main(int argc, char** argv) {
  try {
#if defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_THREAD__) || !defined(NDEBUG)
    std::cerr << "warning: not a Release build, timings are meaningless\n";
#endif
    std::map<std::string, std::string> args{{"--workers", "1"}, {"--intra", "1"}, {"--wafers", "2000"}};
    for (int i = 1; i + 1 < argc; i += 2) args[argv[i]] = argv[i + 1];
    if (argc % 2 == 0 || !args.count("--model") || !args.count("--maps")) {
      std::cerr << "usage: ort_bench --model M.onnx --maps maps.npy"
                   " [--workers N] [--intra N] [--wafers N]\n";
      return EXIT_FAILURE;
    }
    return run(args);
  } catch (const std::exception& e) {
    std::cerr << "ort_bench: " << e.what() << "\n";
    return EXIT_FAILURE;
  }
}
