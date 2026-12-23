#include "waferlens/npy.hpp"

#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "artifacts.hpp"
#include "temp_file.hpp"

namespace {

using waferlens::load_npy;

template <typename T>
std::string npy(const std::string& header, const std::vector<T>& values, char major = 1) {
  std::string text = header + "\n";
  std::string out = "\x93NUMPY";
  out += major;
  out += '\0';
  const auto n = static_cast<std::uint32_t>(text.size());
  for (int i = 0; i < (major == 1 ? 2 : 4); ++i) out += static_cast<char>((n >> (8 * i)) & 0xff);
  out += text;
  out.append(reinterpret_cast<const char*>(values.data()), values.size() * sizeof(T));
  return out;
}

const char* const kFloat2x3 = "{'descr': '<f4', 'fortran_order': False, 'shape': (2, 3), }";
const std::vector<float> kSix{1, 2, 3, 4, 5, 6.5f};

template <typename T = float>
void expect_error(const std::string& bytes, const std::string& message) {
  const TempFile file(bytes);
  try {
    load_npy<T>(file.path());
    FAIL() << "no error, expected: " << message;
  } catch (const std::runtime_error& e) {
    EXPECT_NE(std::string(e.what()).find(message), std::string::npos) << e.what();
  }
}

TEST(Npy, ReadsShapeAndValues) {
  const TempFile file(npy(kFloat2x3, kSix));
  const auto t = load_npy<float>(file.path());
  EXPECT_EQ(t.shape(), (waferlens::Shape{2, 3}));
  EXPECT_EQ(std::vector<float>(t.begin(), t.end()), kSix);
}

TEST(Npy, ReadsVersion2Headers) {
  const TempFile file(npy(kFloat2x3, kSix, 2));
  EXPECT_EQ(load_npy<float>(file.path())[5], 6.5f);
}

TEST(Npy, ReadsOneDimensionalInt32AndUint8) {
  const TempFile ints(
      npy<std::int32_t>("{'descr': '<i4', 'fortran_order': False, 'shape': (2,), }", {-1, 7}));
  EXPECT_EQ(load_npy<std::int32_t>(ints.path())[0], -1);
  const TempFile bytes(
      npy<std::uint8_t>("{'descr': '|u1', 'fortran_order': False, 'shape': (3,), }", {0, 1, 2}));
  EXPECT_EQ(load_npy<std::uint8_t>(bytes.path())[2], 2);
}

TEST(Npy, RejectsAnotherElementType) {
  expect_error<std::int32_t>(npy(kFloat2x3, kSix), "dtype");
}

TEST(Npy, RejectsFortranOrder) {  // reading it as C order would transpose silently
  expect_error(npy("{'descr': '<f4', 'fortran_order': True, 'shape': (2, 3), }", kSix), "Fortran");
}

TEST(Npy, RejectsMissingData) {
  std::string bytes = npy(kFloat2x3, kSix);
  bytes.pop_back();
  expect_error(bytes, "size");
}

TEST(Npy, RejectsExtraData) { expect_error(npy(kFloat2x3, kSix) + "x", "size"); }

TEST(Npy, RejectsAHugeShapeWithoutAllocatingIt) {
  expect_error(npy("{'descr': '<f4', 'fortran_order': False, 'shape': (99999999999, 9), }", kSix),
               "size");
}

TEST(Npy, RejectsMalformedHeaders) {
  expect_error("not numpy at all", "magic");
  expect_error("\x93NUMPY", "truncated");
  expect_error(npy("{'descr': '<f4', 'fortran_order': False, }", kSix), "shape");
  expect_error(npy("{'descr': '<f4', 'fortran_order': False, 'shape': (2, x), }", kSix), "shape");
  expect_error(npy<float>("{'descr': '<f4', 'fortran_order': False, 'shape': (), }", {1}), "shape");
  std::string cut = npy(kFloat2x3, kSix);
  cut.resize(20);
  expect_error(cut, "truncated");
}

TEST(Npy, NamesAMissingFile) {
  try {
    load_npy<float>("/no/such/file.npy");
    FAIL();
  } catch (const std::runtime_error& e) {
    EXPECT_NE(std::string(e.what()).find("/no/such/file.npy"), std::string::npos);
  }
}

TEST(Npy, ReadsTheGoldenInputs) {
  const auto path = artifacts_dir() / "golden" / "inputs.npy";
  SKIP_WITHOUT(path);
  const auto x = load_npy<float>(path);
  ASSERT_EQ(x.shape(), (waferlens::Shape{32, 3, 64, 64}));
  // One-hot: exactly one channel is 1 for each die, so everything sums to N*H*W.
  double sum = 0;
  for (float v : x) {
    ASSERT_TRUE(v == 0.0f || v == 1.0f);
    sum += v;
  }
  EXPECT_EQ(sum, 32.0 * 64 * 64);
}

}  // namespace
