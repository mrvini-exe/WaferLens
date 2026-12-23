#pragma once

#include <filesystem>
#include <fstream>
#include <string>

#include <gtest/gtest.h>

// A file with the given bytes, deleted at the end of the test.
class TempFile {
 public:
  explicit TempFile(const std::string& bytes) {
    const auto* info = ::testing::UnitTest::GetInstance()->current_test_info();
    path_ = std::filesystem::path(::testing::TempDir()) /
            (std::string("waferlens_") + info->test_suite_name() + "_" + info->name() + "_" +
             std::to_string(counter_++));
    std::ofstream(path_, std::ios::binary) << bytes;
  }
  ~TempFile() {
    std::error_code ignored;
    std::filesystem::remove(path_, ignored);
  }
  TempFile(const TempFile&) = delete;
  TempFile& operator=(const TempFile&) = delete;

  const std::filesystem::path& path() const { return path_; }

 private:
  static inline int counter_ = 0;
  std::filesystem::path path_;
};
