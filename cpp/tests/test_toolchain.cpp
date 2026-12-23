// Checks that the build is configured the way the rest of the project assumes.
#include <cstddef>
#include <vector>

#include <gtest/gtest.h>
#include <omp.h>

namespace {

TEST(Toolchain, LanguageIsCpp17) { EXPECT_EQ(__cplusplus, 201703L); }

TEST(Toolchain, OpenMpRunsMoreThanOneThread) {
  int threads = 0;
#pragma omp parallel num_threads(2) reduction(+ : threads)
  threads += 1;
  EXPECT_EQ(threads, 2);
}

TEST(Toolchain, OpenMpReductionIsCorrect) {
  long sum = 0;
#pragma omp parallel for reduction(+ : sum)
  for (long i = 1; i <= 10000; ++i) sum += i;
  EXPECT_EQ(sum, 50005000L);
}

#if WAFERLENS_EXPECT_ASAN
// A sanitizer build that catches nothing is worse than none, so prove it works.
TEST(ToolchainDeathTest, AsanCatchesHeapOverflow) {
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  EXPECT_DEATH(
      {
        std::vector<int> v(4);
        volatile std::size_t past_end = 4;
        volatile int* data = v.data();
        data[past_end] = 1;
      },
      "heap-buffer-overflow");
}

TEST(ToolchainDeathTest, UbsanCatchesSignedOverflow) {
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  EXPECT_DEATH(
      {
        volatile int big = 2147483647;
        volatile int out = big + 1;
        (void)out;
      },
      "signed integer overflow");
}
#endif

}  // namespace
