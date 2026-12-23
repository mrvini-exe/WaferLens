# 04: C++17, ONNX Runtime and Concurrency

Every number here comes from `artifacts/reports/ort_bench.json`, measured on an
i5-1135G7 (4 cores, 8 threads).

---

## 1. First-principles concepts and exact math

### 1.1 RAII

A resource belongs to an object. The constructor acquires it, the destructor
releases it, and stack unwinding calls the destructor even when an exception
passes through.

```
Tensor t({1, 3, 64, 64});      acquire: aligned operator new
model.run(t);                  throws?  -> ~Tensor still runs
}                              release: aligned operator delete
```

**Moving** transfers ownership by swapping a pointer:

```
before   a: { data ──► [buffer], size 4 }      b: (new)
Tensor b = std::move(a);
after    a: { data = null, size 0 }            b: { data ──► [buffer], size 4 }
```

A defaulted move would null the pointer but leave `a.size == 4`, because moving
an integer only copies it. The next loop over `a` would read through null.

### 1.2 Why 64-byte alignment

```
cache line            |<------------- 64 bytes ------------->|
32-byte load, aligned |[ load ]|                               1 line
32-byte load, at +48  |                          [ lo|ad ]     2 lines
```

64 bytes is one cache line and one AVX-512 register. Aligned loads never cross a
line. `aligned_alloc` also requires a size that is a multiple of the alignment,
which is easy to miss; C++17's aligned `operator new` does not.

### 1.3 A bounded ring buffer

```
capacity 4, head = 2, count = 3

index     0     1     2     3
        [ C ] [   ] [ A ] [ B ]        next pop: slot 2 (A)
                ▲     ▲                next push: slot (2 + 3) mod 4 = 1
              tail   head
```

Keeping `head` and `count`, rather than `head` and `tail`, avoids the classic
ambiguity: with two indices, `head == tail` means both empty and full.

**Condition variables** always wait in a loop on a predicate:

```
wait(lock, pred)   is   while (!pred()) wait(lock);
```

The loop is needed for spurious wake-ups, and because another consumer may take
the item between the notification and the moment this thread gets the lock.

### 1.4 Backpressure

If wafers arrive at rate `λ` and are served at rate `μ < λ`, an unbounded queue
grows by `(λ - μ) t` until memory runs out. A bounded queue makes the producer
wait, so memory is constant and the slowness is visible where it can be handled.

### 1.5 Little's law

```
L = λ W        items in the system = arrival rate x time in the system
```

With a full queue of `L = 32` and one worker serving a wafer in about 0.72 ms,
each wafer waits about `32 x 0.72 = 23 ms`, and we measured 23.6 ms. That wait measures the queue length
we chose, not the model. We therefore report `service_ms` and `queue_wait_ms`
separately.

### 1.6 Tail latency

p99 is the value that 99% of requests do not exceed. If one lot needs `n` wafers
and waits for the slowest, the chance of meeting the slowest 1% is
`1 - 0.99^n`: 22% for a 25-wafer lot. The mean hides this completely.

Percentiles cannot be averaged. The p99 of two runs together is not the mean of
their p99 values.

### 1.7 False sharing

Two threads write different variables on the same cache line. Each write
invalidates the other core's copy, so the line bounces between cores although
nothing is logically shared.

```
line   | counter[0] | counter[1] | ...      core 0 writes [0], core 1 writes [1]
```

The fix is one line per thread (`alignas(64)`) or thread-local values merged at
the end. Our workers each own their `input` and `logits` tensors, and every
tensor starts on its own line. The ring buffer's fields do share lines, but they
are only touched while holding the mutex, so padding would gain nothing.

### 1.8 Two ways to spend four threads

```
4 workers x 1 thread        1 worker x 4 threads
 w0 ████ ████ ████           w ▐█▌▐█▌▐█▌▐█▌▐█▌
 w1 ████ ████ ████             each inference is split into 4 parts that
 w2 ████ ████ ████             must meet again after every layer
 w3 ████ ████ ████
 best throughput             best latency for one wafer
```

Amdahl's law limits the second: with parallel fraction `p`, the speedup is
`1 / ((1 - p) + p / n)`.

---

## 2. How we implemented it

| Concern | Where |
|---|---|
| Aligned, move-only tensor | [`tensor.hpp`](../../cpp/include/waferlens/tensor.hpp) |
| `.npy` reader | [`npy.cpp`](../../cpp/src/npy.cpp) |
| `.wlbin` reader with CRC and bounds checks | [`wlbin.cpp`](../../cpp/src/wlbin.cpp) |
| Bounded queue | [`ring_buffer.hpp`](../../cpp/include/waferlens/ring_buffer.hpp) |
| ONNX Runtime wrapper | [`ort_model.cpp`](../../cpp/src/ort_model.cpp) |
| Resize, one-hot, open-set decision | [`wafer.cpp`](../../cpp/src/wafer.cpp) |
| Streaming pipeline | [`pipeline.cpp`](../../cpp/src/pipeline.cpp) |
| One benchmark run | [`ort_bench.cpp`](../../cpp/bench/ort_bench.cpp) |
| Benchmark grid and report | [`ort_bench.py`](../../python/src/waferlens/ort_bench.py) |

```
 calling thread                                  worker threads
 source() ──► Job{id, wafer, time} ──► RingBuffer(32) ──► encode ► ORT ► decide ──► sink()
                 blocks when full ◄── backpressure             one shared session   one at a time
```

- **One session, many workers.** `Ort::Session::Run` is thread-safe, so the weights exist once. Four sessions would hold four copies.
- **No copies around inference.** `Ort::Value` wraps our own buffers for input and output.
- **ONNX Runtime stays out of our headers.** `OrtModel` uses the pimpl idiom, so only one source file sees the ORT API.
- **The model file carries its own temperature and thresholds.** INT8 files have re-fitted values (ADR-019), and C++ reads them from the ONNX metadata. If one is missing, the pipeline refuses the model.
- **C++ and Python agree on INT8.** The Python tools and the C++ library use different ONNX Runtime versions. A test compares their INT8 logits on the 32 golden wafers, and the difference is 0. Golden files are not in Git, so in a fresh clone the golden tests report *skipped*, not passed.
- **Errors do not deadlock.** A worker that throws records the exception and closes the queue. That wakes a producer blocked in `push`. The main thread joins everyone, then rethrows. One limit remains: if `source()` itself is waiting for a wafer, the error surfaces only after it returns.
- **Files are untrusted.** Both readers compare the claimed sizes with the real file size *before* allocating.

**Alternatives we rejected**

| Alternative | Why not |
|---|---|
| Lock-free queue | One operation costs well under a microsecond, one inference hundreds. The lock is not the bottleneck, and lock-free code is far harder to prove correct. |
| One ORT session per worker | More memory, no speedup |
| Batching | Better throughput, but a wafer waits for its batch to fill. A possible extension. |

### Measured results

| Model | Workers x threads | p50 ms | p95 ms | p99 ms | Wafers/s (min to max) | Peak RSS |
|---|---|---|---|---|---|---|
| FP32 | 1 x 1 | 0.722 | 0.873 | 0.927 | 1,335 (1,059 to 1,470) | 33.7 MiB |
| FP32 | 2 x 1 | 0.855 | 1.131 | 1.189 | 2,214 (1,921 to 2,584) | 34.4 MiB |
| FP32 | 4 x 1 | 1.055 | 1.169 | 1.322 | 3,778 (3,254 to 4,147) | 35.4 MiB |
| FP32 | 1 x 2 | 0.446 | 0.562 | 0.628 | 2,146 (962 to 2,357) | 33.9 MiB |
| FP32 | 1 x 4 | 0.348 | 0.474 | 0.576 | 2,670 (1,829 to 3,421) | 33.9 MiB |
| INT8 | 1 x 1 | 0.377 | 0.471 | 0.571 | 2,562 (1,974 to 2,784) | 32.4 MiB |
| INT8 | 2 x 1 | 0.504 | 0.691 | 0.764 | 3,709 (3,222 to 4,338) | 33.5 MiB |
| INT8 | 4 x 1 | 0.685 | 0.945 | 1.005 | 5,600 (4,413 to 7,948) | 35.2 MiB |
| INT8 | 1 x 2 | 0.304 | 0.398 | 0.426 | 3,201 (2,134 to 3,945) | 32.5 MiB |
| INT8 | 1 x 4 | 0.199 | 0.251 | 0.280 | 4,840 (2,431 to 5,956) | 32.6 MiB |

Median of 9 repeats of 2000 wafers, batch size 1, after 2 discarded burn-in
rounds. INT8 is the MinMax model. Service time covers encoding, inference and the
decision.

- **INT8 is 1.9x faster on one thread and 1.5x faster with four workers.** It is not 4x, although the file is 3.6x smaller.
- **Four workers give 2.8x (FP32) and 2.2x (INT8), not 4x.** Service time per wafer rises from 0.72 to 1.06 ms for FP32. Shared L3 cache, memory bandwidth and power budget are the usual causes; we have not separated them yet (Phase 5, `perf`).
- **Workers for throughput, threads for latency.** For INT8, 4 x 1 serves 5,600 wafers/s, against 4,840 for 1 x 4. But 1 x 4 answers in 0.20 ms instead of 0.68 ms.
- **Memory hardly changes.** The FP32 weights are only 0.6 MB of the 32 to 35 MiB, so shrinking them cannot save much. The rest is the program, ONNX Runtime and its buffers.
- **The spread is wide**, because this is a laptop with a browser and an IDE running. With several threads inside one inference, the FP32 and INT8 ranges even overlap. Quote "about 1.5 to 2x", not a second decimal.

### How we measured

- One process per configuration. Peak RSS never goes down, so a shared process would report the largest model for everyone.
- 200 warm-up wafers are discarded.
- Repeats run in rounds with a shuffled order, so a warming CPU affects every configuration equally. We report the median with its minimum and maximum.
- The first two rounds are discarded. Without that, single repeats were up to 1.6x faster than the median, probably because a cool CPU boosts until it reaches its power limit. We did not record the frequency, so that cause is not proven.
- The driver rejects results from a Debug or sanitizer build.
- The report was measured at C20, before the pipeline fixes 3 to 5 in section 3. They add one comparison per die, which is small next to an inference.

---

## 3. Bugs, edge cases and traps

**Things that actually happened here**

1. **A size was checked after allocating.** A damaged `.wlbin` layer record could request 48 GB before the size comparison ran, because the CRC covers only the payload. The comparison now comes first.
2. **`/tmp` was a RAM disk.** Unpacking downloads there filled it and took memory from everything else. The fetch script now unpacks on the real disk.
3. **A failed callback was called again.** When `sink()` threw, another worker could already be waiting for the same mutex and called it once more. The failure is now recorded before the lock is released, and checked after it is taken. The test makes the sink slow, so that the other workers do queue up.
4. **A missing threshold switched detection off.** The code treated an absent `energy_threshold` as "never flag". An INT8 file straight from the exporter would have run without open-set detection and without any message. It is now an error.
5. **Only sampled dies were validated.** When a large map shrinks to 64 x 64, some rows are skipped, so a bad value there went unnoticed. Now every die is checked.
6. **`ru_maxrss` can include the parent.** Linux keeps the peak across `exec()`, so a small program started from Python can appear to use Python's memory. We read `VmHWM` from `/proc/self/status`.

**General traps**

7. **`if` instead of `while` around `wait()`** works in testing and fails under load.
8. **`notify_one()` in `close()`** wakes one of several blocked threads. The rest hang forever, and so does `join()`.
9. **A thread that lets an exception escape** calls `std::terminate`. Catch it, store the `exception_ptr`, rethrow after `join`.
10. **Destroying a joinable `std::thread`** also calls `std::terminate`. That is why starting the workers happens inside the `try` block.
11. **`std::vector<float>` is not 64-byte aligned.** It guarantees 16 bytes on x86-64.
12. **Fortran-ordered `.npy` files** read as C order give a transposed array and no error. Our reader refuses them.
13. **ASan and TSan cannot be combined.** They need separate builds. ASan finds memory errors, TSan finds data races.
14. **Oversubscription.** Four workers with four ORT threads each means 16 threads on 4 cores.
15. **`steady_clock`, not `system_clock`.** The second can jump when the system time is corrected.

---

## 4. Mock AMD interview Q&A

**Q1. Explain RAII, and what your moved-from tensor looks like.**
Ownership tied to object lifetime, so cleanup happens on every exit path. After a move, the source has a null pointer, zero size and an empty shape.
*Follow-up: why not `= default` for the move?* It would copy the size and leave a tensor that claims four elements and has none.

**Q2. Why must `wait()` have a predicate?**
Wake-ups can be spurious, and another thread can take the item first. The predicate also covers a `close()` that happened before the wait began.
*Follow-up: why notify after releasing the lock?* The woken thread would otherwise block at once on the mutex we still hold.

**Q3. How do you shut the pipeline down without losing wafers?**
`close()` rejects new items but lets consumers drain the rest. `pop()` returns `nullopt` only when the queue is both closed and empty.
*Follow-up: and when a worker crashes?* It closes the queue too, but the other workers stop at once, and the first error is rethrown.

**Q4. Why bound the queue?**
Otherwise a producer faster than the workers fills memory. Blocking makes overload visible to whoever can slow down.
*Follow-up: how would you pick the capacity?* From Little's law: latency budget divided by service time per worker.

**Q5. When would you replace the mutex by a lock-free queue?**
When profiling shows time lost on the lock. Here one lock operation is thousands of times cheaper than an inference.
*Follow-up: what is the simplest correct lock-free queue?* Single-producer, single-consumer, with `head` and `tail` on separate cache lines and acquire/release ordering.

**Q6. What is false sharing, and where could it occur here?**
Independent variables on one cache line, written by different cores. Per-worker counters in one array would do it. Our workers own 64-byte aligned buffers instead.
*Follow-up: how do you detect it?* `perf c2c`, or a scaling curve that gets worse as threads are added.

**Q7. Four workers do not give four times the throughput. Why?**
Service time per wafer rises as workers are added. The usual causes are shared L3 and memory bandwidth, and a lower turbo frequency when all cores are busy.
*Follow-up: how would you separate those causes?* Record the frequency and LLC misses with `perf stat`, and compare with the frequency fixed.

**Q8. Why p99 and not the mean?**
Users of a batch wait for its slowest element. The mean can stay flat while the tail doubles.
*Follow-up: how many samples does p99 need?* With 2000 there are only 20 beyond it, so we repeat the run and show the spread.

**Q9. How do you know there are no data races?**
We run the queue and pipeline tests under ThreadSanitizer. It reports races on executed paths only, so the tests also include four producers and four consumers.
*Follow-up: is that a proof?* No. It is strong evidence for the interleavings that were observed.

**Q10. Is your C++ result identical to PyTorch's?**
Not bit for bit. The largest difference over the 32 golden wafers is 3.8e-6, and the gate is 1e-5.
*Follow-up: why the difference?* Different operation order and FMA use. Float addition is not associative.
