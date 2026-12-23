# AMD Interview Q&A Bank

Rapid-fire answers: aim for under 30 seconds each. The numbered guides hold the
derivations. Figures about the model come from the architecture itself; accuracy
figures stay out until `artifacts/reports/` holds results from real data.

## Phase 0: System and toolchain ([guide](00_system_and_toolchain.md))

| Question | Answer |
|---|---|
| What are your machine's cache sizes? | 48 KiB L1d (12-way) and 1.25 MiB L2 per core, 8 MiB shared L3, 64-byte lines. |
| How many floats fit in a cache line? In a `ymm` register? | 16 and 8. |
| What is the theoretical AVX2 FP32 peak per core? | 2 ports x 8 lanes x 2 FLOP = 32 FLOP/cycle, 134.4 GFLOP/s at 4.2 GHz. |
| Why unroll an FMA loop 8 times? | Latency 4 x 2 ports = 8 operations in flight to saturate the units. |
| What does VNNI add? | `vpdpbusd`: four u8*s8 products summed into an int32 lane in one instruction, with no int16 saturation. |
| Why not `-march=native`? | `SIGILL` on older CPUs, and it makes scalar baselines dishonest. |
| Why is a CPUID check alone not enough for AVX? | The OS must save the wide registers too; check `XGETBV`. |
| What does ASan cost, and what does it miss? | About 2x time. It misses races, uninitialised reads, and overflows that skip the redzone. |
| Can you combine ASan and TSan? | No. Use separate builds. ASan and UBSan do combine. |
| How do you know your sanitizer build works? | Death tests that overflow on purpose and expect the report. |
| Capacity miss or conflict miss? | Too much data, or too many lines in one set. Blocking fixes the first, packing the second. |

## Phase 1: Data and leakage ([guide](01_wm811k_data_and_leakage.md))

| Question | Answer |
|---|---|
| What is WM-811K? | 811,457 wafer maps, 172,950 labelled, 9 classes. Each die is 0 (absent), 1 (pass) or 2 (fail). |
| Why split by lot? | Wafers in a lot share tools and history. A random split leaks near-copies into test. |
| Why deduplicate before splitting? | Afterwards, copies may already sit on both sides. |
| Why hash the shape as well as the bytes? | Different shapes can hold the same bytes. |
| Duplicates with conflicting labels? | Drop the whole group. |
| Why do Donut lots go to test as a whole? | Lot-mates in training would make the unknown class partly known. |
| Why nearest neighbour? | Values are categories. Averaging 0 and 2 invents a "pass" die. |
| What is the cost of nearest? | Thin defects can vanish when downsampling: 64 of 200 rows survive. |
| Why three channels? | A single 0/1/2 channel implies an order and distances that do not exist. |
| What is the majority-class baseline? | 85.5% accuracy, about 0.12 macro-F1. |
| Why both `val` and `calib`? | Fitting thresholds on the data that picked the model makes them optimistic. |
| What is the effective sample size with correlated lots? | `n / (1 + (m - 1) rho)`. |
| Which augmentation is invalid? | Cropping: it can remove the edge that defines the class. |
