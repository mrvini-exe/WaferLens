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
