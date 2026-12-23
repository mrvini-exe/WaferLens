#pragma once

#include <condition_variable>
#include <cstddef>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace waferlens {

// Bounded first-in, first-out queue for any number of producers and consumers.
//
// A full queue blocks producers. That backpressure keeps memory use constant
// when wafers arrive faster than they can be classified.
//
// Shutdown: close() refuses new items, lets consumers drain what is left, and
// wakes every waiting thread.
template <typename T>
class RingBuffer {
 public:
  explicit RingBuffer(std::size_t capacity) : slots_(capacity) {
    if (capacity == 0) throw std::invalid_argument("RingBuffer capacity must be positive");
  }
  RingBuffer(const RingBuffer&) = delete;
  RingBuffer& operator=(const RingBuffer&) = delete;

  // Wait for space, then add `value`. Returns false if the queue was closed.
  bool push(T value) {
    {
      std::unique_lock lock(mutex_);
      // The predicate handles spurious wake-ups and a close() before the wait.
      not_full_.wait(lock, [this] { return count_ < slots_.size() || closed_; });
      if (closed_) return false;
      store(std::move(value));
    }
    not_empty_.notify_one();  // after unlocking, so the woken thread can run at once
    return true;
  }

  // Add `value` only if there is space right now.
  bool try_push(T value) {
    {
      std::lock_guard lock(mutex_);
      if (closed_ || count_ == slots_.size()) return false;
      store(std::move(value));
    }
    not_empty_.notify_one();
    return true;
  }

  // Wait for an item. Returns nullopt once the queue is closed and empty.
  std::optional<T> pop() {
    std::optional<T> value;
    {
      std::unique_lock lock(mutex_);
      not_empty_.wait(lock, [this] { return count_ > 0 || closed_; });
      if (count_ == 0) return std::nullopt;
      value = std::exchange(slots_[head_], std::nullopt);
      head_ = next(head_);
      --count_;
    }
    not_full_.notify_one();
    return value;
  }

  void close() {
    {
      std::lock_guard lock(mutex_);
      closed_ = true;
    }
    not_full_.notify_all();
    not_empty_.notify_all();
  }

  std::size_t size() const {
    std::lock_guard lock(mutex_);
    return count_;
  }
  std::size_t capacity() const noexcept { return slots_.size(); }

 private:
  std::size_t next(std::size_t i) const noexcept { return i + 1 == slots_.size() ? 0 : i + 1; }

  void store(T&& value) {  // the caller holds the lock and has checked for space
    std::size_t tail = head_ + count_;
    if (tail >= slots_.size()) tail -= slots_.size();
    slots_[tail] = std::move(value);
    ++count_;
  }

  mutable std::mutex mutex_;
  std::condition_variable not_full_;
  std::condition_variable not_empty_;
  std::vector<std::optional<T>> slots_;
  std::size_t head_ = 0;  // index of the oldest item
  std::size_t count_ = 0;
  bool closed_ = false;
};

}  // namespace waferlens
