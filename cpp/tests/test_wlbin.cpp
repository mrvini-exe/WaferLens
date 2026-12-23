#include "waferlens/wlbin.hpp"

#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "artifacts.hpp"
#include "temp_file.hpp"

namespace {

using waferlens::LayerOp;
using waferlens::load_wlbin;

template <typename T>
void put(std::string& out, T value) {
  out.append(reinterpret_cast<const char*>(&value), sizeof(value));
}

// A bitwise CRC-32, written differently from the one under test.
std::uint32_t slow_crc32(const std::string& data) {
  std::uint32_t crc = ~0u;
  for (unsigned char byte : data) {
    for (int bit = 0; bit < 8; ++bit) {
      const std::uint32_t mix = (crc ^ (byte >> bit)) & 1u;
      crc = (crc >> 1) ^ (mix ? 0xEDB88320u : 0u);
    }
  }
  return ~crc;
}

struct Fields {  // every value a test may want to corrupt
  std::uint32_t version = 1, layers = 2, classes = 2, op = 3, in = 3, out = 2, stride = 0;
  std::uint64_t weight_offset = 0, weight_count = 6, bias_offset = 64;
};

// Global average pool over 3 channels, then Linear 3 -> 2.
std::string tiny_model(const Fields& f = {}) {
  std::string payload;
  for (float v : {1.f, 2.f, 3.f, 4.f, 5.f, 6.f}) put(payload, v);
  payload.resize(64, '\0');
  for (float v : {-1.f, 0.5f}) put(payload, v);

  std::string out("WLBIN\0\0\0", 8);
  for (std::uint32_t v : {f.version, f.layers, 3u, 64u, 64u, f.classes}) put(out, v);
  put(out, 0.5f);
  put(out, -2.25f);
  put(out, std::uint64_t{64 + 2 * 64});
  put(out, std::uint64_t{payload.size()});
  put(out, slow_crc32(payload));
  put(out, 0u);
  for (std::uint32_t v : {2u, 3u, 3u, 0u, 0u, 0u, 0u, 0u}) put(out, v);
  for (std::uint64_t v : {0u, 0u, 0u, 0u}) put(out, v);
  for (std::uint32_t v : {f.op, f.in, f.out, 0u, f.stride, 0u, 0u, 0u}) put(out, v);
  for (std::uint64_t v : {f.weight_offset, f.weight_count, f.bias_offset, std::uint64_t{2}}) {
    put(out, v);
  }
  return out + payload;
}

void expect_error(const std::string& bytes, const std::string& message) {
  const TempFile file(bytes);
  try {
    load_wlbin(file.path());
    FAIL() << "no error, expected: " << message;
  } catch (const std::runtime_error& e) {
    EXPECT_NE(std::string(e.what()).find(message), std::string::npos) << e.what();
  }
}

TEST(Wlbin, ReadsEveryField) {
  const TempFile file(tiny_model());
  const auto model = load_wlbin(file.path());
  EXPECT_EQ(model.in_channels, 3u);
  EXPECT_EQ(model.in_height, 64u);
  EXPECT_EQ(model.num_classes, 2u);
  EXPECT_EQ(model.temperature, 0.5f);
  EXPECT_EQ(model.energy_threshold, -2.25f);
  ASSERT_EQ(model.layers.size(), 2u);
  EXPECT_EQ(model.layers[0].op, LayerOp::kGlobalAvgPool);
  EXPECT_TRUE(model.layers[0].weight.empty());
  const auto& linear = model.layers[1];
  EXPECT_EQ(linear.weight.shape(), (waferlens::Shape{2, 3}));
  EXPECT_EQ(linear.weight[5], 6.0f);
  EXPECT_EQ(linear.bias[0], -1.0f);
  EXPECT_EQ(linear.bias[1], 0.5f);
}

TEST(Wlbin, RejectsDamagedFiles) {
  const std::string good = tiny_model();
  expect_error("WLBIX" + good.substr(5), "magic");
  expect_error(good.substr(0, 4), "magic");
  expect_error(good.substr(0, 40), "truncated header");
  expect_error(good.substr(0, good.size() - 4), "truncated or oversized");
  expect_error(good + "x", "truncated or oversized");
  std::string flipped = good;
  flipped[64 + 128 + 3] ^= 1;  // one bit of one weight
  expect_error(flipped, "CRC");
}

TEST(Wlbin, RejectsInconsistentRecords) {
  const auto with = [](auto change) {
    Fields f;
    change(f);
    return tiny_model(f);
  };
  expect_error(with([](Fields& f) { f.version = 2; }), "version");
  expect_error(with([](Fields& f) { f.layers = 0xFFFFFFFFu; }), "layer count");
  expect_error(with([](Fields& f) { f.op = 9; }), "unknown layer op");
  expect_error(with([](Fields& f) { f.op = 1; }), "without kernel");
  expect_error(with([](Fields& f) { f.in = 4; }), "chain");
  expect_error(with([](Fields& f) { f.classes = 8; }), "num_classes");
  expect_error(with([](Fields& f) { f.weight_offset = 4; }), "misaligned");
  expect_error(with([](Fields& f) { f.weight_offset = 1u << 20; }), "outside");
  expect_error(with([](Fields& f) { f.weight_count = 5; }), "does not match");
  // Would need 48 GB if it were allocated before being checked.
  expect_error(with([](Fields& f) { f.out = f.classes = 0xFFFFFFFFu; }), "does not match");
  expect_error(with([](Fields& f) { f.bias_offset = ~std::uint64_t{63}; }), "outside");
}

TEST(Wlbin, ReadsTheTrainedModel) {
  const auto path = artifacts_dir() / "models" / "wafernet.wlbin";
  SKIP_WITHOUT(path);
  const auto model = load_wlbin(path);
  ASSERT_EQ(model.layers.size(), 8u);
  EXPECT_EQ(model.num_classes, 8u);
  std::size_t parameters = 0;
  for (const auto& layer : model.layers) parameters += layer.weight.size() + layer.bias.size();
  EXPECT_EQ(parameters, 144648u);  // same count as artifacts/reports/export_report.json
  EXPECT_EQ(model.layers[1].weight.shape(), (waferlens::Shape{32, 16, 3, 3}));
  EXPECT_EQ(model.layers[1].stride, 2u);
  EXPECT_TRUE(model.layers[5].relu);
  EXPECT_FALSE(model.layers[7].relu);
}

}  // namespace
