#include "waferlens/ring_buffer.hpp"

#include <atomic>
#include <chrono>
#include <future>
#include <memory>
#include <numeric>
#include <thread>
#include <vector>

#include <gtest/gtest.h>

namespace {

using namespace std::chrono_literals;
using waferlens::RingBuffer;

// Long enough that a blocked thread is really blocked, not just slow to start.
constexpr auto kStillBlocked = 50ms;
constexpr auto kDeadline = 10s;

TEST(RingBuffer, KeepsOrderAcrossManyWraparounds) {
  RingBuffer<int> queue(3);
  int next_in = 0, next_out = 0;
  for (int round = 0; round < 50; ++round) {
    // Two in, two out: the start position visits every slot of the three.
    ASSERT_TRUE(queue.push(next_in++));
    ASSERT_TRUE(queue.push(next_in++));
    EXPECT_EQ(queue.pop(), next_out++);
    EXPECT_EQ(queue.pop(), next_out++);
  }
}

TEST(RingBuffer, HoldsMoveOnlyValuesAndReleasesThem) {
  auto token = std::make_shared<int>(1);
  RingBuffer<std::unique_ptr<std::shared_ptr<int>>> queue(2);
  ASSERT_TRUE(queue.push(std::make_unique<std::shared_ptr<int>>(token)));
  EXPECT_EQ(token.use_count(), 2);
  queue.pop();
  EXPECT_EQ(token.use_count(), 1);  // the slot does not keep the value alive
}

TEST(RingBuffer, RejectsZeroCapacity) { EXPECT_THROW(RingBuffer<int>(0), std::invalid_argument); }

TEST(RingBuffer, TryPushFailsOnlyWhenFull) {
  RingBuffer<int> queue(2);
  EXPECT_TRUE(queue.try_push(1));
  EXPECT_TRUE(queue.try_push(2));
  EXPECT_FALSE(queue.try_push(3));
  queue.pop();
  EXPECT_TRUE(queue.try_push(3));
}

TEST(RingBuffer, PushBlocksWhileFull) {
  RingBuffer<int> queue(2);
  queue.push(1);
  queue.push(2);
  auto third = std::async(std::launch::async, [&] { return queue.push(3); });
  EXPECT_EQ(third.wait_for(kStillBlocked), std::future_status::timeout);
  EXPECT_EQ(queue.size(), 2u);
  EXPECT_EQ(queue.pop(), 1);
  ASSERT_EQ(third.wait_for(kDeadline), std::future_status::ready);
  EXPECT_TRUE(third.get());
  EXPECT_EQ(queue.pop(), 2);
  EXPECT_EQ(queue.pop(), 3);
}

TEST(RingBuffer, PopBlocksWhileEmpty) {
  RingBuffer<int> queue(2);
  auto first = std::async(std::launch::async, [&] { return queue.pop(); });
  EXPECT_EQ(first.wait_for(kStillBlocked), std::future_status::timeout);
  queue.push(7);
  ASSERT_EQ(first.wait_for(kDeadline), std::future_status::ready);
  EXPECT_EQ(first.get(), 7);
}

TEST(RingBuffer, CloseLetsConsumersDrainThenStops) {
  RingBuffer<int> queue(4);
  queue.push(1);
  queue.push(2);
  queue.close();
  EXPECT_FALSE(queue.push(3));
  EXPECT_FALSE(queue.try_push(3));
  EXPECT_EQ(queue.pop(), 1);
  EXPECT_EQ(queue.pop(), 2);
  EXPECT_EQ(queue.pop(), std::nullopt);
  EXPECT_EQ(queue.pop(), std::nullopt);
}

TEST(RingBuffer, CloseWakesEveryBlockedConsumer) {
  RingBuffer<int> queue(1);
  std::vector<std::future<std::optional<int>>> waiting;
  for (int i = 0; i < 4; ++i) {
    waiting.push_back(std::async(std::launch::async, [&] { return queue.pop(); }));
  }
  EXPECT_EQ(waiting[0].wait_for(kStillBlocked), std::future_status::timeout);
  queue.close();
  for (auto& w : waiting) {
    ASSERT_EQ(w.wait_for(kDeadline), std::future_status::ready);
    EXPECT_EQ(w.get(), std::nullopt);
  }
}

TEST(RingBuffer, CloseWakesEveryBlockedProducer) {
  RingBuffer<int> queue(1);
  queue.push(0);
  std::vector<std::future<bool>> waiting;
  for (int i = 0; i < 4; ++i) {
    waiting.push_back(std::async(std::launch::async, [&] { return queue.push(1); }));
  }
  EXPECT_EQ(waiting[0].wait_for(kStillBlocked), std::future_status::timeout);
  queue.close();
  for (auto& w : waiting) {
    ASSERT_EQ(w.wait_for(kDeadline), std::future_status::ready);
    EXPECT_FALSE(w.get());
  }
}

TEST(RingBuffer, ManyProducersAndConsumersLoseAndRepeatNothing) {
  constexpr int kThreads = 4, kPerThread = 5000;
  RingBuffer<int> queue(8);
  std::vector<std::atomic<int>> seen(kThreads * kPerThread);
  std::vector<std::thread> producers, consumers;
  for (int t = 0; t < kThreads; ++t) {
    producers.emplace_back([&, t] {
      for (int i = 0; i < kPerThread; ++i) queue.push(t * kPerThread + i);
    });
    consumers.emplace_back([&] {
      while (auto value = queue.pop()) seen[static_cast<std::size_t>(*value)]++;
    });
  }
  for (auto& p : producers) p.join();
  queue.close();
  for (auto& c : consumers) c.join();
  for (const auto& count : seen) ASSERT_EQ(count.load(), 1);
}

}  // namespace
