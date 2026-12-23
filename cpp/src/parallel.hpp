#pragma once

#include <omp.h>

#include <algorithm>
#include <cstddef>

#if defined(__SANITIZE_THREAD__)
#include <sanitizer/tsan_interface.h>
#endif

// Internal: one OpenMP parallel region with a static split.
namespace waferlens {

// Call body(t, begin, end) for `threads` contiguous parts of [0, tasks). The
// parts differ by at most one task. `body` must not throw.
//
// GCC's OpenMP library is not built with ThreadSanitizer, which therefore does
// not see that threads synchronize at the start and end of the region. The
// annotations state exactly these two facts and nothing more, so real races
// between threads inside the region are still reported.
template <typename Body>
#if defined(__SANITIZE_THREAD__)
__attribute__((no_sanitize("thread")))
#endif
void parallel_for(int threads, std::size_t tasks, const Body& body) {
  const std::size_t parts = std::min(static_cast<std::size_t>(std::max(threads, 1)), tasks);
  if (parts == 0) return;
  if (parts == 1) {
    body(std::size_t{0}, std::size_t{0}, tasks);
    return;
  }
#if defined(__SANITIZE_THREAD__)
  static char begin_tag, end_tag;
  __tsan_release(&begin_tag);
#endif
#pragma omp parallel for num_threads(static_cast<int>(parts)) schedule(static, 1)
  for (std::size_t t = 0; t < parts; ++t) {
#if defined(__SANITIZE_THREAD__)
    __tsan_acquire(&begin_tag);
#endif
    body(t, t * tasks / parts, (t + 1) * tasks / parts);
#if defined(__SANITIZE_THREAD__)
    __tsan_release(&end_tag);
#endif
  }
#if defined(__SANITIZE_THREAD__)
  __tsan_acquire(&end_tag);
#endif
}

}  // namespace waferlens
