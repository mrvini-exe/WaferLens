#include "kernels.hpp"

namespace waferlens {

FloatMicroKernel select_float_kernel(const CpuFeatures& cpu) {
#if defined(__x86_64__)
  if (cpu.avx2 && cpu.fma) return float_kernel_avx2;
#else
  (void)cpu;
#endif
  return float_kernel_generic;
}

}  // namespace waferlens
