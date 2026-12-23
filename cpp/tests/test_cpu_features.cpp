#include "waferlens/cpu_features.hpp"

#include <fstream>
#include <sstream>
#include <string>
#include <unordered_set>

#include <gtest/gtest.h>

namespace {

// The kernel's own view, used as an independent oracle for our CPUID code.
std::unordered_set<std::string> kernel_flags() {
  std::ifstream in("/proc/cpuinfo");
  std::string line;
  while (std::getline(in, line)) {
    if (line.rfind("flags", 0) == 0) {
      std::istringstream words(line.substr(line.find(':') + 1));
      std::unordered_set<std::string> flags;
      for (std::string word; words >> word;) flags.insert(word);
      return flags;
    }
  }
  return {};
}

TEST(CpuFeatures, AgreesWithKernel) {
  const auto flags = kernel_flags();
  if (flags.empty()) GTEST_SKIP() << "/proc/cpuinfo has no flags line";
  const auto f = waferlens::detect_cpu_features();
  EXPECT_EQ(f.avx2, flags.count("avx2") == 1);
  EXPECT_EQ(f.fma, flags.count("fma") == 1);
  EXPECT_EQ(f.avx512f, flags.count("avx512f") == 1);
  EXPECT_EQ(f.avx512vnni, flags.count("avx512_vnni") == 1);
}

TEST(CpuFeatures, SummaryNamesEveryFeature) {
  waferlens::CpuFeatures f;
  f.avx2 = true;
  EXPECT_EQ(waferlens::to_string(f), "avx2=1 fma=0 avx512f=0 avx512vnni=0");
}

}  // namespace
