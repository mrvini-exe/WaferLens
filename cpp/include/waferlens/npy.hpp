#pragma once

#include <cstdint>
#include <filesystem>

#include "waferlens/tensor.hpp"

namespace waferlens {

// Read a C-ordered, little-endian NumPy .npy file. T must match the dtype in
// the file exactly; nothing is converted. Throws std::runtime_error.
template <typename T>
Tensor<T> load_npy(const std::filesystem::path& path);

extern template Tensor<float> load_npy<float>(const std::filesystem::path&);
extern template Tensor<std::int32_t> load_npy<std::int32_t>(const std::filesystem::path&);
extern template Tensor<std::uint8_t> load_npy<std::uint8_t>(const std::filesystem::path&);

}  // namespace waferlens
