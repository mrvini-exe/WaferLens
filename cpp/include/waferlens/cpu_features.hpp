#pragma once

#include <string>

namespace waferlens {

// Instruction sets the runtime may dispatch on. A flag is true only if both
// the CPU and the operating system support it.
struct CpuFeatures {
  bool avx2 = false;
  bool fma = false;
  bool avx512f = false;
  bool avx512vnni = false;
};

CpuFeatures detect_cpu_features();

std::string to_string(const CpuFeatures& features);

}  // namespace waferlens
