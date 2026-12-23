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
| What exactly do you hash? | The 64x64 map, because that is what the model sees. Different native maps can become the same input. |
| Name a leak you found in your own pipeline. | Donut lots were identified after dedup, so a lot whose only Donut was a duplicate could return to training. |
| How do you stop an old model being tested on a new split? | The checkpoint stores a hash of its split, and later stages refuse a mismatch. |
| Duplicates with conflicting labels? | Drop the whole group. |
| Why do Donut lots go to test as a whole? | Lot-mates in training would make the unknown class partly known. |
| Why nearest neighbour? | Values are categories. Averaging 0 and 2 invents a "pass" die. |
| What is the cost of nearest? | Thin defects can vanish when downsampling: 64 of 200 rows survive. |
| Why three channels? | A single 0/1/2 channel implies an order and distances that do not exist. |
| What is the majority-class baseline? | 85.5% accuracy, about 0.12 macro-F1. |
| Why both `val` and `calib`? | Fitting thresholds on the data that picked the model makes them optimistic. |
| What is the effective sample size with correlated lots? | `n / (1 + (m - 1) rho)`. |
| Which augmentation is invalid? | Cropping: it can remove the edge that defines the class. |

## Phase 2: Model, trust and export ([guide](02_cnn_ood_xai_bn_folding.md))

| Question | Answer |
|---|---|
| Describe your network. | Six 3x3 convolutions, three with stride 2, then global average pooling and a linear layer. 34.8 M MACs, 144,648 parameters after folding. |
| Why strided convolutions, not max pooling? | Fewer op types to write in C++, and the downsampling is learned. |
| MACs of a convolution? | `C_out x H_out x W_out x C_in x K^2`. |
| What does batch norm do at inference? | A constant scale and shift per channel. |
| BN folding formula? | `s = gamma / sqrt(var + eps)`, `W' = sW`, `b' = s(b - mean) + beta`. |
| Why verify folding in float64? | To separate wrong algebra from float32 rounding. |
| Focal loss in one line? | Cross-entropy times `(1 - p)^gamma`, so easy samples count less. |
| How would you test a focal loss? | At `gamma = 0` it must equal weighted cross-entropy. |
| Effective-number weights? | `(1 - b) / (1 - b^n)`. They level off, unlike `1/n`. |
| Energy score? | `-T log sum exp(z/T)`. Higher means more likely unknown. |
| Why can softmax be confident on an unknown? | It sees only differences between logits, not their size. |
| What is AUROC? | The probability that a random unknown scores above a random known. |
| What is FPR@95TPR? | The share of unknowns accepted when 95% of knowns are. |
| Why does temperature scaling keep accuracy? | Dividing all logits by one positive number keeps their order. |
| What is Grad-CAM for a GAP + Linear head? | Exactly classic CAM: `ReLU(sum_k W_ck A_k)`. |
| What is your shortcut audit? | Shuffle the dies: same count, no pattern. Spatial classes must collapse, density classes must survive. |
| How do you stop NaN from passing a test? | Write `if not diff < bound`, not `if diff >= bound`. |
| Why your own weight format? | No protobuf, 64-byte aligned tensors, usable straight from a mapped file, CRC for damage. |
| Why not require bit-exact float parity? | Order of operations, FMA and thread count change rounding. We use `max_abs_diff < 1e-5`. |
| How do you know your tests are good? | We broke the code on purpose in over 20 places. Two breakages went unnoticed, and an independent review found more gaps. All now have tests. |
