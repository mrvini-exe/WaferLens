#include "waferlens/cpu_features.hpp"

#include <sstream>

namespace waferlens {

CpuFeatures detect_cpu_features() {
  CpuFeatures f;
#if defined(__x86_64__) || defined(__i386__)
  // The builtin checks XGETBV as well as CPUID, so it stays correct when the
  // OS does not save the wide registers across context switches.
  __builtin_cpu_init();
  f.avx2 = __builtin_cpu_supports("avx2") != 0;
  f.fma = __builtin_cpu_supports("fma") != 0;
  f.avx512f = __builtin_cpu_supports("avx512f") != 0;
  f.avx512vnni = __builtin_cpu_supports("avx512vnni") != 0;
#endif
  return f;
}

std::string to_string(const CpuFeatures& f) {
  std::ostringstream out;
  out << "avx2=" << f.avx2 << " fma=" << f.fma << " avx512f=" << f.avx512f
      << " avx512vnni=" << f.avx512vnni;
  return out.str();
}

}  // namespace waferlens
