#include "waferlens/npy.hpp"

#include <cstring>
#include <limits>
#include <string>

#include "file_io.hpp"

namespace waferlens {
namespace {

using detail::fail;

template <typename T>
constexpr const char* kDescr = nullptr;
template <>
constexpr const char* kDescr<float> = "<f4";
template <>
constexpr const char* kDescr<std::int32_t> = "<i4";
template <>
constexpr const char* kDescr<std::uint8_t> = "|u1";

// Text after `'key':` in the header, which is a Python dict literal.
std::string field(const std::filesystem::path& path, const std::string& header,
                  const std::string& key) {
  const std::string quoted = "'" + key + "':";
  const std::size_t at = header.find(quoted);
  if (at == std::string::npos) fail(path, "npy header has no " + key);
  const std::size_t start = header.find_first_not_of(' ', at + quoted.size());
  if (start == std::string::npos) fail(path, "npy header has no value for " + key);
  return header.substr(start);
}

Shape parse_shape(const std::filesystem::path& path, const std::string& text) {
  Shape shape;
  if (text.front() != '(') fail(path, "bad npy shape");
  std::size_t i = 1;
  while (i < text.size() && text[i] != ')') {
    if (text[i] == ' ' || text[i] == ',') {
      ++i;
      continue;
    }
    std::size_t value = 0;
    const std::size_t first = i;
    for (; i < text.size() && text[i] >= '0' && text[i] <= '9'; ++i) {
      if (value > std::numeric_limits<std::size_t>::max() / 10 - 1) fail(path, "bad npy shape");
      value = value * 10 + static_cast<std::size_t>(text[i] - '0');
    }
    if (i == first) fail(path, "bad npy shape");
    shape.push_back(value);
  }
  // A 0-d array would hold one value that an empty shape cannot describe.
  if (i == text.size() || shape.empty()) fail(path, "bad npy shape");
  return shape;
}

// True if `shape` holds exactly `bytes` bytes. Checked before allocating.
bool matches(const Shape& shape, std::size_t element, std::size_t bytes) {
  std::size_t count = 1;
  for (std::size_t extent : shape) {
    if (extent != 0 && count > bytes / extent) return false;
    count *= extent;
  }
  return count * element == bytes;
}

}  // namespace

template <typename T>
Tensor<T> load_npy(const std::filesystem::path& path) {
  const std::string bytes = detail::read_file(path);
  if (bytes.compare(0, 6, "\x93NUMPY") != 0) fail(path, "wrong magic, not a .npy file");
  if (bytes.size() < 12) fail(path, "truncated npy header");
  const auto major = static_cast<unsigned char>(bytes[6]);
  if (major != 1 && major != 2) fail(path, "unsupported npy version");
  const std::size_t length_bytes = major == 1 ? 2 : 4;
  std::size_t header_size = 0;
  for (std::size_t i = 0; i < length_bytes; ++i) {
    header_size |= static_cast<std::size_t>(static_cast<unsigned char>(bytes[8 + i])) << (8 * i);
  }
  const std::size_t start = 8 + length_bytes;
  if (header_size > bytes.size() - start) fail(path, "truncated npy header");
  const std::string header = bytes.substr(start, header_size);

  const std::string expected = std::string("'") + kDescr<T> + "'";
  if (field(path, header, "descr").compare(0, expected.size(), expected) != 0) {
    fail(path, "dtype in the file is not " + expected);
  }
  if (field(path, header, "fortran_order").compare(0, 5, "False") != 0) {
    fail(path, "Fortran order is not supported");
  }
  const Shape shape = parse_shape(path, field(path, header, "shape"));
  const std::size_t payload = start + header_size;
  if (!matches(shape, sizeof(T), bytes.size() - payload)) {
    fail(path, "data size does not match the shape");
  }
  Tensor<T> tensor(shape);
  if (!tensor.empty()) std::memcpy(tensor.data(), bytes.data() + payload, tensor.bytes());
  return tensor;
}

template Tensor<float> load_npy<float>(const std::filesystem::path&);
template Tensor<std::int32_t> load_npy<std::int32_t>(const std::filesystem::path&);
template Tensor<std::uint8_t> load_npy<std::uint8_t>(const std::filesystem::path&);

}  // namespace waferlens
