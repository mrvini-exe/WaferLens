#pragma once

#include <algorithm>
#include <cstddef>
#include <limits>
#include <memory>
#include <new>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace waferlens {

// One cache line, and the width of an AVX-512 register. Aligned data never
// splits a vector load across two lines.
inline constexpr std::size_t kTensorAlignment = 64;

using Shape = std::vector<std::size_t>;

// Owning, dense, row-major array. Move-only, because an accidental copy of an
// activation map would be a hidden cost; use clone() to copy on purpose.
template <typename T>
class Tensor {
  static_assert(std::is_arithmetic_v<T>, "Tensor holds plain numbers");

 public:
  Tensor() = default;

  explicit Tensor(Shape shape) : shape_(std::move(shape)), size_(checked_size(shape_)) {
    if (size_ == 0) return;
    void* raw = ::operator new(bytes(), std::align_val_t{kTensorAlignment});
    data_.reset(static_cast<T*>(raw));
    std::uninitialized_fill_n(data_.get(), size_, T{});
  }

  // Written out so that a moved-from tensor is empty, not a size without data.
  Tensor(Tensor&& other) noexcept
      : shape_(std::exchange(other.shape_, {})),
        size_(std::exchange(other.size_, 0)),
        data_(std::move(other.data_)) {}

  Tensor& operator=(Tensor&& other) noexcept {
    shape_ = std::exchange(other.shape_, {});
    size_ = std::exchange(other.size_, 0);
    data_ = std::move(other.data_);
    return *this;
  }

  Tensor clone() const {
    Tensor copy(shape_);
    std::copy(begin(), end(), copy.begin());
    return copy;
  }

  const Shape& shape() const noexcept { return shape_; }
  std::size_t size() const noexcept { return size_; }
  std::size_t bytes() const noexcept { return size_ * sizeof(T); }
  bool empty() const noexcept { return size_ == 0; }

  T* data() noexcept { return data_.get(); }
  const T* data() const noexcept { return data_.get(); }
  T* begin() noexcept { return data(); }
  T* end() noexcept { return data() + size_; }
  const T* begin() const noexcept { return data(); }
  const T* end() const noexcept { return data() + size_; }
  T& operator[](std::size_t i) noexcept { return data_.get()[i]; }
  const T& operator[](std::size_t i) const noexcept { return data_.get()[i]; }

 private:
  struct AlignedDelete {
    void operator()(T* p) const noexcept {
      ::operator delete(p, std::align_val_t{kTensorAlignment});
    }
  };

  // Shapes come from files, so a corrupt one must not wrap around to a small size.
  static std::size_t checked_size(const Shape& shape) {
    if (shape.empty() || std::find(shape.begin(), shape.end(), 0u) != shape.end()) return 0;
    std::size_t count = 1;
    for (std::size_t extent : shape) {
      if (extent > std::numeric_limits<std::size_t>::max() / sizeof(T) / count) {
        throw std::length_error("tensor shape is too large");
      }
      count *= extent;
    }
    return count;
  }

  Shape shape_;
  std::size_t size_ = 0;
  std::unique_ptr<T[], AlignedDelete> data_;
};

}  // namespace waferlens
