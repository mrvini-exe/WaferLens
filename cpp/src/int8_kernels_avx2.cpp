// Compiled with -mavx2; see kernels_avx2.cpp for the rules of such files.
#include <immintrin.h>

#include "int8_kernels.hpp"

namespace waferlens {
namespace {

// vpmaddubsw would multiply unsigned by signed bytes directly, but it adds two
// products in int16, and 2 x 255 x 127 = 64,770 does not fit. Instead, the even
// and the odd bytes are widened to int16 and vpmaddwd adds their products in
// int32, which is exact.
template <int Rows>
inline void four_rows(std::size_t groups, const std::int8_t* a, const std::uint8_t* b,
                      std::int32_t* acc) {
  __m256i left[Rows], right[Rows];
#pragma GCC unroll 4
  for (int r = 0; r < Rows; ++r) left[r] = right[r] = _mm256_setzero_si256();
  const __m256i low_byte = _mm256_set1_epi16(0x00FF);
  for (std::size_t g = 0; g < groups; ++g, a += 4 * kMr8, b += 4 * kNr8) {
    const __m256i b0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(b));
    const __m256i b1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(b + 32));
    const __m256i even0 = _mm256_and_si256(b0, low_byte), odd0 = _mm256_srli_epi16(b0, 8);
    const __m256i even1 = _mm256_and_si256(b1, low_byte), odd1 = _mm256_srli_epi16(b1, 8);
#pragma GCC unroll 4
    for (int r = 0; r < Rows; ++r) {
      std::int32_t four;
      __builtin_memcpy(&four, a + 4 * r, sizeof(four));
      const __m256i w = _mm256_set1_epi32(four);
      const __m256i even = _mm256_srai_epi16(_mm256_slli_epi16(w, 8), 8);
      const __m256i odd = _mm256_srai_epi16(w, 8);
      left[r] = _mm256_add_epi32(left[r], _mm256_add_epi32(_mm256_madd_epi16(even0, even),
                                                           _mm256_madd_epi16(odd0, odd)));
      right[r] = _mm256_add_epi32(right[r], _mm256_add_epi32(_mm256_madd_epi16(even1, even),
                                                             _mm256_madd_epi16(odd1, odd)));
    }
  }
#pragma GCC unroll 4
  for (int r = 0; r < Rows; ++r) {
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(acc + r * kNr8), left[r]);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(acc + r * kNr8 + 8), right[r]);
  }
}

void multiply(std::size_t groups, const std::int8_t* a, const std::uint8_t* b, std::int32_t* acc,
              std::size_t rows) {
  // Rows beyond `rows` hold zero weights, so computing them is harmless.
  four_rows<4>(groups, a, b, acc);
  if (rows > 4) four_rows<4>(groups, a + 16, b, acc + 4 * kNr8);
}

void requantize(const std::int32_t* acc, std::int32_t bias, float multiplier, std::int32_t zero,
                std::uint8_t* out) {
  const __m256i offset = _mm256_set1_epi32(bias), zeros = _mm256_set1_epi32(zero);
  const __m256 scale = _mm256_set1_ps(multiplier);
  const __m256 low = _mm256_set1_ps(static_cast<float>(-zero));
  const __m256 high = _mm256_set1_ps(static_cast<float>(255 - zero));
  __m256i half[2];
  for (int i = 0; i < 2; ++i) {
    const __m256i sum = _mm256_add_epi32(
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(acc + 8 * i)), offset);
    const __m256 scaled = _mm256_mul_ps(_mm256_cvtepi32_ps(sum), scale);
    const __m256 clamped = _mm256_min_ps(_mm256_max_ps(scaled, low), high);
    half[i] = _mm256_add_epi32(_mm256_cvtps_epi32(clamped), zeros);  // rounds halves to even
  }
  // The pack instructions work inside each 128-bit lane, so the order is fixed up at the end.
  const __m256i words = _mm256_permute4x64_epi64(_mm256_packus_epi32(half[0], half[1]), 0xD8);
  const __m128i bytes =
      _mm_packus_epi16(_mm256_castsi256_si128(words), _mm256_extracti128_si256(words, 1));
  _mm_storeu_si128(reinterpret_cast<__m128i*>(out), bytes);
}

}  // namespace

const Int8Kernels kInt8Avx2{"avx2", multiply, requantize};

}  // namespace waferlens
