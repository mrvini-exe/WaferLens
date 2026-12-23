// Measure what the hardware can do: peak arithmetic rate and memory bandwidth.
//
//   roofline_probe --threads 1
//
// Prints one line of JSON. Peak rates keep all data in registers, so they are
// limited by the execution units and the clock alone. Bandwidth is measured for
// data that fits L1, L2, L3 or only DRAM.
#include <immintrin.h>
#include <omp.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <string>
#include <vector>

#include "waferlens/cpu_features.hpp"
#include "waferlens/tensor.hpp"

namespace {

using Clock = std::chrono::steady_clock;
using waferlens::Tensor;

// Keeps the compiler from removing a computation whose result is unused.
template <typename T>
inline void keep(const T& value) {
  asm volatile("" : : "m"(value) : "memory");
}

// Best of several runs: noise only ever makes a run slower.
double best_rate(double work, const std::function<void()>& run) {
  double best = 0;
  for (int i = 0; i < 25; ++i) {
    const auto start = Clock::now();
    run();
    const std::chrono::duration<double> seconds = Clock::now() - start;
    best = std::max(best, work / seconds.count());
  }
  return best;
}

constexpr std::size_t kSteps = 2'000'000;

// 12 independent chains, more than the 8 that two units with 4 cycles of latency need.
__attribute__((target("avx2,fma"))) void fma_avx2() {
  const __m256 a = _mm256_set1_ps(0.999f), b = _mm256_set1_ps(0.001f);
  __m256 x[12];
  for (auto& v : x) v = _mm256_set1_ps(1.0f);
  for (std::size_t i = 0; i < kSteps; ++i) {
#pragma GCC unroll 12
    for (auto& v : x) v = _mm256_fmadd_ps(v, a, b);
  }
  keep(x);
}
__attribute__((target("avx512f"))) void fma_avx512() {
  const __m512 a = _mm512_set1_ps(0.999f), b = _mm512_set1_ps(0.001f);
  __m512 x[12];
  for (auto& v : x) v = _mm512_set1_ps(1.0f);
  for (std::size_t i = 0; i < kSteps; ++i) {
#pragma GCC unroll 12
    for (auto& v : x) v = _mm512_fmadd_ps(v, a, b);
  }
  keep(x);
}
__attribute__((target("avx512f,avx512vnni"))) void dot_vnni() {
  __m512i a = _mm512_set1_epi8(3), b = _mm512_set1_epi8(-5);
  keep(a);
  keep(b);
  __m512i x[12];
  for (auto& v : x) v = _mm512_setzero_si512();
  for (std::size_t i = 0; i < kSteps; ++i) {
#pragma GCC unroll 12
    for (auto& v : x) v = _mm512_dpbusd_epi32(v, a, b);
  }
  keep(x);
}
// The exact AVX2 sequence of our INT8 kernel: two vpmaddwd and two additions
// for 32 products.
__attribute__((target("avx2"))) void dot_avx2() {
  __m256i a = _mm256_set1_epi16(3), b = _mm256_set1_epi16(-5);
  keep(a);
  keep(b);
  __m256i x[8];
  for (auto& v : x) v = _mm256_setzero_si256();
  for (std::size_t i = 0; i < kSteps; ++i) {
#pragma GCC unroll 8
    for (auto& v : x) {
      __m256i even = _mm256_madd_epi16(a, b);
      __m256i odd = _mm256_madd_epi16(b, a);
      asm volatile("" : "+x"(even), "+x"(odd));  // do not compute it once and reuse it
      v = _mm256_add_epi32(v, _mm256_add_epi32(even, odd));
    }
  }
  keep(x);
}

__attribute__((target("avx2"))) void read_all(const float* p, std::size_t n) {
  __m256 sum[8];
  for (auto& v : sum) v = _mm256_setzero_ps();
  for (std::size_t i = 0; i + 64 <= n; i += 64) {
#pragma GCC unroll 8
    for (std::size_t j = 0; j < 8; ++j) sum[j] = _mm256_or_ps(sum[j], _mm256_load_ps(p + i + 8 * j));
  }
  keep(sum);
}

double gigabytes_per_second(int threads, std::size_t bytes_per_thread) {
  const std::size_t n = bytes_per_thread / sizeof(float) / 64 * 64;
  std::vector<Tensor<float>> data(static_cast<std::size_t>(threads));
#pragma omp parallel num_threads(threads)
  data[static_cast<std::size_t>(omp_get_thread_num())] = Tensor<float>({n});
  const std::size_t passes = std::max<std::size_t>(1, (std::size_t{64} << 20) / (n * sizeof(float)));
  const double bytes = static_cast<double>(n * sizeof(float) * passes) * threads;
  return best_rate(bytes, [&] {
#pragma omp parallel num_threads(threads)
    {
      const float* p = data[static_cast<std::size_t>(omp_get_thread_num())].data();
      for (std::size_t i = 0; i < passes; ++i) {
        read_all(p, n);
        asm volatile("" : : : "memory");
      }
    }
  }) / 1e9;
}

// STREAM's triad, a = b + s c, on arrays far larger than the L3 cache. Counts 3
// transfers per element, as STREAM does; the hidden read of `a` before it is
// written makes the true traffic a third higher.
double stream_triad(int threads) {
  const std::size_t n = std::size_t{12} << 20;
  Tensor<float> a({n}), b({n}), c({n});
  float *pa = a.data(), *pb = b.data(), *pc = c.data();
  return best_rate(3.0 * static_cast<double>(n) * sizeof(float), [&] {
#pragma omp parallel for simd num_threads(threads) schedule(static)
    for (std::size_t i = 0; i < n; ++i) pa[i] = pb[i] + 3.0f * pc[i];
    keep(*pa);
  }) / 1e9;
}

double giga_ops(int threads, double per_step, void (*run)()) {
  return best_rate(per_step * static_cast<double>(kSteps) * threads, [&] {
#pragma omp parallel num_threads(threads)
    run();
  }) / 1e9;
}

}  // namespace

int main(int argc, char** argv) {
#if defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_THREAD__) || !defined(NDEBUG)
  std::cerr << "warning: not a Release build, timings are meaningless\n";
#endif
  const int threads = argc == 3 && std::string(argv[1]) == "--threads" ? std::atoi(argv[2]) : 0;
  if (threads < 1 || threads > 64) {
    std::cerr << "usage: roofline_probe --threads N\n";
    return EXIT_FAILURE;
  }
  const auto cpu = waferlens::detect_cpu_features();
  if (!cpu.avx2 || !cpu.fma) {
    std::cerr << "roofline_probe needs AVX2 and FMA\n";
    return EXIT_FAILURE;
  }
  // 6 of the 8 MiB of L3, shared by all threads. With 4 threads each part (1.5 MiB)
  // is still larger than a core's L2.
  const std::size_t l3 = (std::size_t{6} << 20) / static_cast<std::size_t>(threads);
  std::cout << "{\"threads\": " << threads
            << ", \"fp32_avx2_gflops\": " << giga_ops(threads, 12 * 8 * 2, fma_avx2);
  if (cpu.avx512f) {
    std::cout << ", \"fp32_avx512_gflops\": " << giga_ops(threads, 12 * 16 * 2, fma_avx512);
  }
  std::cout << ", \"int8_avx2_gmacs\": " << giga_ops(threads, 8 * 32, dot_avx2);
  if (cpu.avx512vnni) {
    std::cout << ", \"int8_vnni_gmacs\": " << giga_ops(threads, 12 * 64, dot_vnni);
  }
  std::cout << ", \"l1_gbs\": " << gigabytes_per_second(threads, 24 << 10)
            << ", \"l2_gbs\": " << gigabytes_per_second(threads, 512 << 10)
            << ", \"l3_gbs\": " << gigabytes_per_second(threads, l3)
            << ", \"dram_read_gbs\": "
            << gigabytes_per_second(threads, (std::size_t{128} << 20) / static_cast<std::size_t>(threads))
            << ", \"dram_triad_gbs\": " << stream_triad(threads) << "}\n";
  return EXIT_SUCCESS;
}
