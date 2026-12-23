#include "waferlens/stats.hpp"

#include <vector>

#include <gtest/gtest.h>

namespace {

using waferlens::percentile;

TEST(Percentile, UsesTheNearestRank) {
  std::vector<double> v;
  for (int i = 100; i >= 1; --i) v.push_back(i);  // unsorted on purpose
  EXPECT_EQ(percentile(v, 50), 50);
  EXPECT_EQ(percentile(v, 95), 95);
  EXPECT_EQ(percentile(v, 99), 99);
  EXPECT_EQ(percentile(v, 99.5), 100);
  EXPECT_EQ(percentile(v, 100), 100);
}

TEST(Percentile, OneSlowSampleShowsOnlyInTheTail) {
  std::vector<double> v(99, 1.0);
  v.push_back(1000.0);
  EXPECT_EQ(percentile(v, 50), 1.0);
  EXPECT_EQ(percentile(v, 99), 1.0);
  EXPECT_EQ(percentile(v, 100), 1000.0);
}

TEST(Percentile, RejectsBadInput) {
  EXPECT_THROW(percentile({}, 50), std::invalid_argument);
  EXPECT_THROW(percentile({1.0}, 0), std::invalid_argument);
  EXPECT_THROW(percentile({1.0}, 101), std::invalid_argument);
}

}  // namespace
