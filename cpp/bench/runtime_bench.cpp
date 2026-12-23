// Time one kernel configuration and print one line of JSON.
//
//   runtime_bench --kernel ikj --threads 1 --seconds 1 --models artifacts/models --inputs inputs.npy
//
// Only inference is timed: the inputs are already encoded. One configuration
// per process; python/src/waferlens/runtime_bench.py runs the whole ladder.
#include <chrono>
#include <cstdlib>
#include <iostream>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "waferlens/cpu_model.hpp"
#include "waferlens/int8_model.hpp"
#include "waferlens/npy.hpp"
#include "waferlens/stats.hpp"

namespace {

using Clock = std::chrono::steady_clock;

double microseconds(Clock::duration d) {
  return std::chrono::duration<double, std::micro>(d).count();
}

template <typename Model>
int measure(const Model& model, const waferlens::Tensor<float>& inputs,
            const std::map<std::string, std::string>& args) {
  const std::size_t count = inputs.shape().at(0);
  if (inputs.size() != count * model.input_size()) throw std::runtime_error("bad input shape");
  std::vector<float> logits(model.num_classes());
  const auto infer = [&](std::size_t i) {
    model.run(inputs.data() + i % count * model.input_size(), logits.data());
  };

  const auto budget = std::chrono::duration<double>(std::stod(args.at("--seconds")));
  const auto run_for = [&](std::chrono::duration<double> time, std::vector<double>* out) {
    const auto start = Clock::now();
    std::size_t i = 0;
    for (auto now = start; now - start < time || i < 3; ++i) {
      infer(i);
      const auto end = Clock::now();
      if (out) out->push_back(microseconds(end - now));
      now = end;
    }
  };
  std::vector<double> latency;
  latency.reserve(1 << 20);
  run_for(budget / 5, nullptr);  // warm-up
  run_for(budget, &latency);

  // Time per layer, in a separate pass because the clock calls cost something.
  std::vector<std::vector<double>> layers(model.layers().size());
  for (std::size_t i = 0; i < std::max<std::size_t>(3, latency.size() / 10); ++i) {
    auto last = Clock::now();
    model.run(inputs.data() + i % count * model.input_size(), logits.data(),
              [&](std::size_t layer, const auto*, std::size_t) {
                const auto now = Clock::now();
                layers[layer].push_back(microseconds(now - last));
                last = now;
              });
  }

  std::cout << "{\"inferences\": " << latency.size() << ", \"latency_us\": {";
  for (int p : {50, 95, 99}) {
    std::cout << (p == 50 ? "" : ", ") << "\"p" << p << "\": " << waferlens::percentile(latency, p);
  }
  std::cout << "}, \"layer_us_p50\": [";
  for (std::size_t i = 0; i < layers.size(); ++i) {
    std::cout << (i ? ", " : "") << waferlens::percentile(layers[i], 50);
  }
  std::cout << "]}\n";
  return EXIT_SUCCESS;
}

int run(const std::map<std::string, std::string>& args) {
  const auto inputs = waferlens::load_npy<float>(args.at("--inputs"));
  const std::string& kernel = args.at("--kernel");
  const std::string models = args.at("--models") + "/";
  const int threads = std::stoi(args.at("--threads"));
  if (kernel.rfind("int8_", 0) == 0) {
    waferlens::Int8Options options;
    options.kernel = waferlens::int8_kernel_from_string(kernel);
    options.threads = threads;
    return measure(waferlens::Int8Model(
                       waferlens::load_wlint8(models + "wafernet_int8_minmax.wlint8"), options),
                   inputs, args);
  }
  waferlens::RuntimeOptions options;
  options.kernel = waferlens::kernel_from_string(kernel);
  options.threads = threads;
  return measure(waferlens::CpuModel(waferlens::load_wlbin(models + "wafernet.wlbin"), options),
                 inputs, args);
}

}  // namespace

int main(int argc, char** argv) {
  try {
#if defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_THREAD__) || !defined(NDEBUG)
    std::cerr << "warning: not a Release build, timings are meaningless\n";
#endif
    std::map<std::string, std::string> args{{"--kernel", "naive"},
                                            {"--threads", "1"},
                                            {"--seconds", "1"},
                                            {"--models", "artifacts/models"},
                                            {"--inputs", "artifacts/golden/inputs.npy"}};
    for (int i = 1; i + 1 < argc; i += 2) args[argv[i]] = argv[i + 1];
    if (argc % 2 == 0) throw std::invalid_argument("every option needs a value");
    return run(args);
  } catch (const std::exception& e) {
    std::cerr << "runtime_bench: " << e.what() << "\n";
    return EXIT_FAILURE;
  }
}
