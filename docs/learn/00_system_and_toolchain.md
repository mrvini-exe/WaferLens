# 00: System and Toolchain

Everything here was measured on the development laptop on 2026-12-23, unless it
is marked *theoretical*.

## 0. System audit

| Item | Value | Command |
|---|---|---|
| CPU | Intel Core i5-1135G7 (Tiger Lake), 4 cores / 8 threads | `lscpu` |
| Frequency | 2.4 GHz base, 4.2 GHz max | `lscpu` |
| SIMD | AVX2, FMA, F16C, AVX-512 (F, DQ, CD, BW, VL, VBMI, VBMI2, IFMA, BITALG, VPOPCNTDQ, VP2INTERSECT), **AVX512_VNNI** | `lscpu` flags |
| L1 data | **48 KiB per core**, 12-way, 64 sets, 64 B lines | `lscpu -C` |
| L1 instruction | 32 KiB per core, 8-way | `lscpu -C` |
| L2 | **1.25 MiB per core**, 20-way, 1024 sets | `lscpu -C`, `getconf -a` |
| L3 | **8 MiB shared**, 8-way, 16384 sets | `lscpu -C` |
| NUMA | 1 node | `lscpu` |
| RAM | 6.9 GiB | `free -h` |
| Compiler | g++ 15.2.0 | `g++ --version` |
| CMake | 4.2.3 (Ninja also installed) | `cmake --version` |
| Python | 3.14.4, without `ensurepip` | `python3 --version` |
| `perf` | 7.0.14 installed, **blocked** by `perf_event_paranoid=4` | `perf stat true` |
| `onnxruntime` | Not installed at audit time; 1.32.0 available on PyPI | `pip index versions` |
| `amd-quark` | Not installed at audit time; 0.14 listed on PyPI for this Python | `pip index versions` |
| GPU | None usable for this project | |

`lscpu` without `-C` prints the *sum* over cores: "L1d 192 KiB (4 instances)" is
48 KiB per core. Sizing a cache block from the summed figure is a classic mistake.

**Before Phase 5 you have to unlock `perf`** (it lasts until reboot):

```bash
sudo sysctl kernel.perf_event_paranoid=1
```

---

## 1. First-principles concepts and exact math

### 1.1 Why memory, not arithmetic, is the usual limit

```
            per core                        shared
 ┌──────┐  ┌─────────┐  ┌───────────┐  ┌──────────┐  ┌────────┐
 │ regs │◄─│ L1d 48K │◄─│ L2 1.25M  │◄─│  L3 8M   │◄─│  DRAM  │
 │ 16   │  │ 12-way  │  │ 20-way    │  │  8-way   │  │ 6.9 GB │
 │ ymm  │  └─────────┘  └───────────┘  └──────────┘  └────────┘
 └──────┘   ~5 cycles     ~14 cycles    tens of      hundreds of
                                        cycles       cycles
```

The latencies are typical published orders of magnitude, not measurements from
this machine. Phase 5 measures them.

Memory moves in **64-byte lines**, which hold 16 `float`s. Reading one float
costs the same as reading its 15 neighbours:

```
sequential:  miss hit hit hit hit hit hit hit ... (1 miss per 16 floats)
stride 16+:  miss miss miss miss ...              (1 miss per float)
```

That 16x gap in misses is the entire reason `i-k-j` matrix multiply beats
`i-j-k` for row-major data.

### 1.2 Set-associativity and why L1 is 48 KiB, 12-way

```
sets = size / (ways * line) = 49152 / (12 * 64) = 64
set index = address bits [6..11],  line offset = bits [0..5]
```

The index and offset use exactly the low 12 bits, which is the 4 KiB page
offset. Those bits are the same in virtual and physical addresses, so the cache
can look up the set *while* the TLB translates (virtually indexed, physically
tagged). To grow L1 without breaking this, a designer adds ways rather than
sets. That is why the capacity went from 32 KiB at 8 ways to 48 KiB at 12 ways.

**Conflict misses.** Addresses 4096 bytes apart share an L1 set. Walking down a
column of a matrix whose rows are 4096 bytes long uses a single set, so only 12
rows fit no matter how empty the rest of the cache is. Packing fixes this.

### 1.3 SIMD and FMA

An AVX2 `ymm` register is 256 bits, or 8 floats. FMA computes `a*b + c` with one
rounding. *Theoretical* single-core peak:

```
2 FMA ports x 8 floats x 2 FLOP = 32 FLOP/cycle
32 x 4.2 GHz = 134.4 GFLOP/s    (upper bound; not a benchmark)
```

An FMA has a latency of 4 cycles and there are 2 ports, so a loop needs
`4 x 2 = 8` independent accumulators in flight to keep both ports busy. A naive
dot product with a single accumulator waits on its own previous result and
reaches 1/8 of peak. This fact drives the shape of the Phase 5 micro-kernel.

**AVX-512 does not double the FP32 peak here.** Client Tiger Lake fuses its two
256-bit FMA units into one 512-bit unit: `1 x 16 x 2 = 32 FLOP/cycle`, the same
as AVX2. The gains come from 32 registers, masking, and VNNI.

**VNNI** (`vpdpbusd`) does, per 32-bit lane, `acc += sum of 4 (u8 * s8)` in one
instruction. AVX2 needs three (`vpmaddubsw`, `vpmaddwd`, `vpaddd`), and
`vpmaddubsw` can saturate at int16.

### 1.4 AddressSanitizer

ASan maps every 8 bytes of memory to 1 *shadow* byte:

```
shadow(addr) = (addr >> 3) + offset
0      all 8 bytes addressable
1..7   only the first k bytes addressable
< 0    poisoned (redzone, freed memory, ...)
```

The compiler inserts a shadow check before every load and store, and the
allocator puts poisoned *redzones* around each block. Freed blocks go into
quarantine so use-after-free hits poison instead of recycled memory. The typical
cost is about 2x runtime.

---

## 2. How we implemented it

| File | What it does |
|---|---|
| [`CMakeLists.txt`](../../CMakeLists.txt) | Root wrapper: `enable_testing()` and `add_subdirectory(cpp)` (ADR-002) |
| [`cpp/CMakeLists.txt`](../../cpp/CMakeLists.txt) | C++17, OpenMP, `ENABLE_ASAN`, warning flags, default Release build |
| [`cpp/src/cpu_features.cpp`](../../cpp/src/cpu_features.cpp) | `detect_cpu_features()` for later kernel dispatch |
| [`cpp/tests/test_cpu_features.cpp`](../../cpp/tests/test_cpu_features.cpp) | Compares our detection with `/proc/cpuinfo` |
| [`cpp/tests/test_toolchain.cpp`](../../cpp/tests/test_toolchain.cpp) | C++ standard, OpenMP threads, and proof that the sanitizers fire |

**Choices and rejected alternatives**

- **No global `-march=native`.** It lets the compiler use AVX-512 anywhere, so the
  binary crashes with `SIGILL` on an older CPU, and it makes "scalar baseline"
  benchmarks dishonest because the baseline gets auto-vectorised with AVX-512.
  AVX2 code will sit in its own files with its own flags behind a runtime check.
- **ASan flags are global; warning flags are per target.** GoogleTest must be
  instrumented too, but its warnings are not ours to fix.
- **UBSan alongside ASan.** They are compatible and catch different bugs. ASan and
  TSan are *not* compatible, so Phase 4 needs a separate TSan build.
- **GoogleTest pinned by SHA-256.** A tag can be moved; a hash cannot.
- **Default build type is Release.** CMake's default is empty, meaning no `-O` flag.

---

## 3. Bugs, edge cases and traps

1. **`enable_testing()` only in the subdirectory.** `ctest --test-dir build-debug`
   then prints "No tests were found" and can still exit 0. CI goes green having run nothing.
2. **Checking CPUID but not the OS.** CPUID says the CPU *has* AVX. The OS must also
   save `ymm` state on context switches, reported by `XGETBV`. `__builtin_cpu_supports` checks both.
3. **A sanitizer that is not on.** If the flag never reaches the link step or a typo
   disables it, all tests pass and you learn nothing. Our death tests fail in that case.
4. **The compiler deletes your bug.** An out-of-bounds write to an unused vector can be
   optimised away, so the death test uses `volatile`.
5. **8 OpenMP threads on 4 cores.** Hyper-threads share the FMA ports and L1. For dense
   GEMM, 4 threads often match or beat 8. We will measure this in C25.
6. **Reading `lscpu` totals as per-core sizes.** See section 0.
7. **Benchmarking a Debug or empty build type.**
8. **Laptop thermals.** The clock ranges from 2.4 to 4.2 GHz, so report cycles as well as time.

---

## 4. Mock AMD interview Q&A

**Q1. Your L1d is 48 KiB, 12-way, with 64-byte lines. How many sets, and why does that number matter?**
64 sets. Index plus offset is 12 bits, exactly the 4 KiB page offset, so the lookup runs in parallel with address translation without aliasing.
*Follow-up: how would you build a 64 KiB L1 with 4 KiB pages?* Use 16 ways, or accept aliasing and handle it in hardware or with page colouring.

**Q2. Why can one accumulator in an FMA loop reach only 1/8 of peak?**
Each FMA depends on the last, so one completes every 4 cycles. The hardware could start 2 per cycle, which is 8 in 4 cycles. Unroll to at least 8 independent accumulators.
*Follow-up: does unrolling change the result?* Yes. Floating-point addition is not associative, so the compiler will not do it without `-ffast-math`.

**Q3. Does AVX-512 double throughput over AVX2?**
Not always. This CPU has one 512-bit FMA unit against two 256-bit ones, so the FP32 peak is equal. Zen 4 executes 512-bit operations over 256-bit datapaths. You still gain registers, masks and VNNI.
*Follow-up: when might AVX-512 be slower?* When heavy use lowers the clock and only a small part of the program is vectorised.

**Q4. How does ASan detect a heap overflow, and what does it miss?**
Shadow memory plus poisoned redzones, checked on each access. It misses uninitialised reads (MSan), data races (TSan), and an overflow that jumps right past the redzone into another valid object.
*Follow-up: why must every library be instrumented?* Uninstrumented code does no checks and, with annotated containers such as `std::vector`, can cause false positives.

**Q5. How do you ship one binary that uses AVX2 only when it is available?**
Compile kernels in separate translation units with `-mavx2 -mfma`, detect features once at startup, and call through a function pointer.
*Follow-up: what goes wrong if an inline function from a shared header is compiled in the AVX2 file?* The linker may keep the AVX2 copy for everyone (an ODR trap), giving `SIGILL` on old CPUs.

**Q6. What is the difference between a capacity miss and a conflict miss?**
Capacity: the working set is larger than the cache. Conflict: it would fit, but too many lines map to one set. Blocking fixes the first and packing into contiguous memory fixes the second.
*Follow-up: how would you tell them apart?* Change the leading dimension by a few cache lines. If misses drop sharply, they were conflicts.

**Q7. What is false sharing?**
Two threads write different variables on the same 64-byte line. Coherence bounces the line between cores although no data is shared. Align per-thread data to 64 bytes.
*Follow-up: does it cause wrong results?* No, only slowness, which makes it hard to notice.

**Q8. Why does `perf` fail for a normal user here, and why would an administrator want that?**
`perf_event_paranoid=4` blocks unprivileged access. Performance counters can leak information about other processes and the kernel through side channels.
