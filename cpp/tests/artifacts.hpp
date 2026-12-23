#pragma once

#include <filesystem>

#include <gtest/gtest.h>

inline std::filesystem::path artifacts_dir() { return WAFERLENS_ARTIFACTS_DIR; }

// Golden .npy files are not in Git, so a fresh clone skips the tests that need
// them. The skip is printed; it never looks like a pass.
#define SKIP_WITHOUT(path) \
  if (!std::filesystem::exists(path)) GTEST_SKIP() << "missing " << (path)
