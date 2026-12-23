#include "waferlens/tensor.hpp"

#include <cstdint>
#include <limits>
#include <type_traits>
#include <utility>

#include <gtest/gtest.h>

namespace {

using waferlens::kTensorAlignment;
using waferlens::Tensor;

template <typename T>
bool aligned(const Tensor<T>& t) {
  return reinterpret_cast<std::uintptr_t>(t.data()) % kTensorAlignment == 0;
}

TEST(Tensor, DataStartsOnACacheLineForEverySize) {
  for (std::size_t n = 1; n < 200; ++n) {
    EXPECT_TRUE(aligned(Tensor<float>({n}))) << n;
    EXPECT_TRUE(aligned(Tensor<std::uint8_t>({n}))) << n;
  }
}

TEST(Tensor, StartsZeroed) {
  const Tensor<float> t({3, 5});
  ASSERT_EQ(t.size(), 15u);
  for (float v : t) EXPECT_EQ(v, 0.0f);
}

TEST(Tensor, KnowsItsShape) {
  const Tensor<float> t({2, 3, 4});
  EXPECT_EQ(t.shape(), (waferlens::Shape{2, 3, 4}));
  EXPECT_EQ(t.bytes(), 2u * 3u * 4u * sizeof(float));
}

TEST(Tensor, MoveTransfersOwnershipAndEmptiesTheSource) {
  Tensor<float> a({4});
  a[2] = 7.0f;
  const float* address = a.data();
  Tensor<float> b = std::move(a);
  EXPECT_EQ(b.data(), address);
  EXPECT_EQ(b[2], 7.0f);
  EXPECT_EQ(a.data(), nullptr);  // NOLINT: the moved-from state is the point
  EXPECT_EQ(a.size(), 0u);
  EXPECT_TRUE(a.shape().empty());
}

TEST(Tensor, MoveAssignmentFreesTheOldBuffer) {  // ASan reports a leak otherwise
  Tensor<float> a({4}), b({8});
  b = std::move(a);
  EXPECT_EQ(b.size(), 4u);
}

TEST(Tensor, CannotBeCopiedByAccident) {
  static_assert(!std::is_copy_constructible_v<Tensor<float>>);
  static_assert(!std::is_copy_assignable_v<Tensor<float>>);
  static_assert(std::is_nothrow_move_constructible_v<Tensor<float>>);
}

TEST(Tensor, CloneIsIndependent) {
  Tensor<float> a({2});
  a[0] = 1.0f;
  Tensor<float> b = a.clone();
  b[0] = 2.0f;
  EXPECT_EQ(a[0], 1.0f);
  EXPECT_NE(a.data(), b.data());
}

TEST(Tensor, AZeroDimensionGivesAnEmptyTensor) {
  const Tensor<float> t({0, 3});
  EXPECT_EQ(t.size(), 0u);
  EXPECT_EQ(t.begin(), t.end());
}

TEST(Tensor, RejectsAShapeWhoseSizeOverflows) {
  const std::size_t huge = std::numeric_limits<std::size_t>::max() / 2;
  EXPECT_THROW(Tensor<float>({huge, 4}), std::length_error);
  EXPECT_THROW(Tensor<float>({huge}), std::length_error);  // fits as a count, not in bytes
}

}  // namespace
