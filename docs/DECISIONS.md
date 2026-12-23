# Architecture Decision Records

> **Provenance.** Started on 2026-12-23. No earlier ADR file existed in the
> repository, so numbering begins at 001.

Format: context, decision, consequence. Newest last.

## ADR-001: Reconstruct the missing design docs instead of blocking
**Context.** `CLAUDE.md` refers to `ARCHITECTURE.md`, `ROADMAP.md` and `DECISIONS.md`; none existed locally or on the remote.
**Decision.** Write them from `CLAUDE.md` and the Phase 0-2 brief, each with a provenance note.
**Consequence.** If original documents turn up they win, and any conflict should be recorded here.

## ADR-002: Thin root `CMakeLists.txt` that delegates to `cpp/`
**Context.** The build commands in `CLAUDE.md` run `cmake -B build-debug` from the repo root, while the C++ project lives in `cpp/`.
**Decision.** The root file only enables testing and calls `add_subdirectory(cpp)`. `cpp/` also configures standalone.
**Consequence.** Documented commands work verbatim. `enable_testing()` must stay in the root file or `ctest --test-dir build-debug` finds no tests.

## ADR-003: Dependency ranges, with Quark kept separate
**Context.** Local Python is 3.14 on CPU; Colab ships its own CUDA torch.
**Decision.** `requirements.txt` uses lower bounds. The notebook installs only what Colab lacks. AMD Quark arrives in Phase 3, in its own virtual environment: version 0.14 requires `onnx` 1.21 to 1.22, while the main environment has 1.24.
**Consequence.** Colab never swaps its CUDA torch for another build. Exact versions used for a run are recorded in that run's report.

## ADR-004: Drop every copy of a map whose duplicates disagree on the label
**Context.** Identical maps with different labels mean at least one label is wrong.
**Decision.** Remove the whole group. Duplicates that agree keep their first copy. Maps are compared *after* resizing to 64x64, because large maps that differ only in skipped dies become the same network input.
**Consequence.** A few wafers are lost and no label is picked at random. Both counts go into the data report.

## ADR-005: Send every lot that contains a Donut wafer to the test side
**Context.** Holding out only the Donut wafers leaves their lot-mates in training. Wafers in a lot share tools and process history, so the "unknown" class would not be fully unknown.
**Decision.** Such lots go to `test` as a whole, and their Donut wafers become `ood_test`. `deduplicate` marks these lots before it removes anything, since the removed wafer may be the lot's only Donut. `assert_no_leakage` enforces the rule on every split.
**Consequence.** The test split is no longer a purely random sample of lots, and it can exceed its 15% target. The split report records how many lots were forced.

## ADR-006: A calibration split separate from validation
**Context.** Validation picks the checkpoint. Fitting the temperature and the OOD threshold on the same wafers would make both look better than they are.
**Decision.** Four splits by lot: train 65%, val 10%, calib 10%, test 15%. INT8 calibration in Phase 3 also uses `calib`.
**Consequence.** Rare classes get few calibration wafers.

## ADR-007: Keep wafers as uint8 maps and encode per batch on the device
**Context.** One-hot float32 tensors take 12x the memory of the uint8 map.
**Decision.** Store `(N, 64, 64)` uint8, then slice, augment and one-hot encode each batch on the GPU.
**Consequence.** No DataLoader workers. Augmentation acts on categories, so it cannot blend them.

## ADR-008: Strided convolutions, bias-free convs, GAP head
**Context.** Every op in the network must later be written by hand in C++ and accelerated.
**Decision.** Only Conv 3x3, BatchNorm (folded away), ReLU, global average pool and Linear. No max pooling, no residual additions.
**Consequence.** One optimized kernel, Conv2D, covers almost all of the 35 M MACs. Accuracy may be slightly below a residual network.

## ADR-009: Focal loss with effective-number weights
**Context.** "none" outnumbers Near-full by about 1000 to 1. Plain `1/n` weights would let a few wafers dominate the gradient.
**Decision.** Focal loss with `gamma = 2` and effective-number weights with `beta = 0.999`, normalised by total weight. The best epoch is chosen by validation macro-F1.
**Consequence.** Output probabilities are distorted, so calibration (C08) is required before any confidence is shown.

## ADR-010: Independent pipeline stages that share files
**Context.** Colab sessions disconnect, and training is the expensive step.
**Decision.** `prepare`, `train`, `evaluate` and `export` are separate commands that communicate through the `--out` folder. Each report must state its `data_source`, and synthetic runs must name an output folder.
**Consequence.** Any stage can be rerun alone. Synthetic numbers cannot silently end up in `artifacts/`.

## ADR-011: Energy score at T = 1, threshold from known wafers only
**Context.** Energy keeps the logit magnitude that softmax discards. Donut must not influence any setting, or it stops being unknown.
**Decision.** The score uses `T = 1`. The threshold is the 95th percentile of energy on `calib`. The fitted temperature is used only for confidence. Max-softmax is reported next to it as a baseline.
**Consequence.** 5% of known wafers are flagged by design. AUROC is also reported against defects only, because "none" makes up most of the test set and can hide poor separation.

## ADR-012: The shortcut audit has control classes and edits native maps
**Context.** A model that fails on shuffled wafers may only be confused by strange inputs, which would not prove it reads patterns. Shuffling after resizing would also break up the block texture of upscaled dies.
**Decision.** Shuffle at native resolution, then resize. Random and Near-full act as controls that must survive. A mask-only variant tests for leaks through wafer outline and grid size.
**Consequence.** The audit is valid only if `control_retention` stays high. Read that number before `spatial_retention`.

## ADR-013: Fold batch norm ourselves, offline, in float64
**Context.** The C++ runtime should not implement batch norm. Runtimes such as ONNX Runtime fold it themselves, but then our golden tensors would describe a different graph.
**Decision.** Fold at export time. Compute in float64 and cast once. The `< 1e-6` gate is checked in float64, where it tests the algebra. The float32 difference is reported separately, because at a logit of 10 a single float32 rounding step is already about 1e-6.
**Consequence.** Golden tensors come from the folded network, which is the graph C++ runs.

## ADR-014: Build the ONNX graph by hand from the layer list
**Context.** `torch.onnx.export` output depends on the torch version, and Colab's version is outside our control.
**Decision.** One folded layer list feeds the ONNX builder, the `.wlbin` writer and the golden tensors. Opset 17, IR version 8.
**Consequence.** Stable node names for Quark. A new layer type has to be added to each writer.

## ADR-015: `.wlbin` with 64-byte aligned tensors and a CRC
**Context.** The C++ runtime should load weights without protobuf and use aligned SIMD loads.
**Decision.** Fixed 64-byte header and records, tensors on 64-byte boundaries, CRC-32 over the payload, temperature and threshold in the header.
**Consequence.** The file can be mapped and used in place. The CRC detects damage, not tampering.

## ADR-016: Fingerprints tie the checkpoint to its split and the thresholds to their model
**Context.** Stages run separately (ADR-010). After a new split, an old checkpoint's training wafers can be in the new test set, and nothing would look wrong.
**Decision.** The checkpoint stores a hash of the split. `calibration.json` stores a hash of the weights. Later stages raise `StaleArtifactError` on a mismatch.
**Consequence.** Changing the seed forces retraining, which is correct.

## ADR-017: Rebuild the test split locally and prove that it is the same one
**Context.** The Colab bundle has no test wafers, but INT8 accuracy and OOD drift must be measured on the laptop. Unpickling `LSWMD.pkl` normally needs more memory than the laptop has.
**Decision.** `prepare --low-memory` leaves wafer maps on disk until their label is known. `quant.infer` compares the split's fingerprint with the one in the Colab checkpoint and refuses a mismatch.
**Consequence.** FP32 and INT8 use exactly the wafers from the Colab reports. The dataset (2 GB) must be on the laptop to rerun Phase 3, but not to use its results.

## ADR-018: uint8 activations, per-channel int8 weights, standard operators
**Context.** Quark offers many formats, some of which need AMD's custom operators.
**Decision.** Asymmetric uint8 activations, symmetric per-channel int8 weights, float scales, QDQ format. A test rejects any non-standard operator.
**Consequence.** Any ONNX Runtime can run the files, and the u8 x s8 pairing fits VNNI. Power-of-two scales for AMD NPUs would need another export.

## ADR-019: Each ONNX file carries its own temperature and thresholds
**Context.** INT8 logits differ from FP32 logits, so FP32 calibration values do not belong to them. C++ should not need a JSON parser.
**Decision.** `quant.infer` fits temperature, energy threshold and MSP threshold on `calib` for each model and stores them in the ONNX metadata. Model identity is a hash of the graph without metadata.
**Consequence.** A model file is self-contained. The FP32 file from Colab gained one entry, `msp_threshold`; its graph is unchanged.

## ADR-020: MinMax is the INT8 model we deploy
**Context.** Percentile has the best macro-F1 on test (0.8928), MinMax the best on `calib` (0.8865).
**Decision.** Choose on `calib`. The test set only reports.
**Consequence.** We quote 0.8876 for INT8, not the best number in the table. The order differs between splits, so the gap is within noise.

## ADR-021: Report energy and max-softmax, trust neither yet
**Context.** On real data the energy score is worse than chance for Donut (AUROC 0.218), and max-softmax is weak (0.602). Entropy calibration raises the latter to 0.727. Clipping causes it, but mostly by separating defects from `none`: against known defects only, the score moves from 0.635 to 0.664.
**Decision.** Track both scores everywhere and return both flags from the C++ pipeline. Do not flip the energy sign, and do not adopt Entropy's clipping, because both ideas came from looking at Donut.
**Consequence.** Open-set detection is an honest weak point. Clipping only conv 5, the closest we have to ReAct, reaches 0.614, so it is no obvious cure. Any fix must be chosen and validated on a different held-out class.

## ADR-022: ONNX Runtime is a pinned download, and optional
**Context.** The C++ library is not installed system-wide, and an 11 MB binary does not belong in Git.
**Decision.** `scripts/fetch_onnxruntime.sh` downloads version 1.31.1 into `third_party/` and checks its SHA-256. Without it, CMake prints a warning and builds only the parts that do not need it.
**Consequence.** The custom runtime of Phase 5 stays free of ONNX Runtime. A fresh clone must run the script to get the serving code and its tests.

## ADR-023: One shared session, one ORT thread per worker by default
**Context.** Threads can go to more workers or into each inference.
**Decision.** Workers share one `Ort::Session`, and `intra_op_threads` defaults to 1. The benchmark measures both ways.
**Consequence.** One copy of the weights and no oversubscription. A caller who cares about the latency of a single wafer should use one worker with several threads.

## ADR-024: A mutex-based queue, checked with ThreadSanitizer
**Context.** The queue connects one producer to several workers.
**Decision.** One mutex and two condition variables. A separate `ENABLE_TSAN` build runs the queue and pipeline tests.
**Consequence.** Simple to reason about. If inference ever becomes as cheap as the lock, this must be revisited.

## ADR-025: Benchmark protocol
**Context.** The laptop also runs a browser and an IDE, and its clock speed changes with load.
**Decision.** One process per configuration, 200 warm-up wafers, 2 discarded rounds, 9 measured rounds in shuffled order. Reports hold median, minimum and maximum.
**Consequence.** The absolute numbers belong to this machine and its load. The INT8 speedup is clear with one ORT thread per worker. With 2 or 4 ORT threads the FP32 and INT8 ranges overlap, so those ratios are only indicative. Queue wait is reported apart from service time, because it depends on the queue length we chose.

## ADR-026: The naive operators are the reference for every faster kernel
**Context.** An optimized kernel can only be trusted against something simple enough to check by eye.
**Decision.** `ops.cpp` holds textbook loops tested with hand-computed examples, and it passes the PyTorch gate on every layer. Later kernels are compared both with PyTorch and, on random shapes, with these loops. `MaxPool2D` is included for completeness, although WaferNet-Mini does not use it.
**Consequence.** The gate of 1e-5 leaves little room: conv 5 has values so large that one float step is about 4e-6. A kernel that sums in an unlucky order could fail without being wrong, and would then need a relative bound.

## ADR-027: Blocked GEMM with a 6x16 tile, 288-deep blocks and weights packed once
**Context.** The CPU has 48 KiB L1d and 1.25 MiB L2 per core. Convolution weights never change.
**Decision.** The register tile is 6 rows by 16 columns. C is row-major, so this gives 12 AVX2 accumulators; two FMA units with 4 cycles of latency need at least 8, and an 8-wide by 6 tile would have only 6. The depth block is 288, which puts one sliver of each operand in half of L1 and splits the deepest layer (576) in two equal parts. The packed block of B is limited to 512 KiB so that it stays in L2. Weights are packed when the model is loaded.
**Consequence.** No loop over blocks of A is needed, because the packed weights of a whole layer fit in L2. The baseline kernel (SSE2) works on two rows of the tile at a time, since all six would need more registers than exist: that version was slower than plain i-k-j. The tests use whole numbers, for which float32 is exact, and so demand equality.

## ADR-028: Split work by pixels, one parallel region per step, no barrier inside
**Context.** Threads must not write to the same cache line, and starting a parallel region costs microseconds while a whole layer takes only tens of them.
**Decision.** Each thread takes a contiguous range of pixels in units of 16 floats (one cache line), gathers those `im2col` columns straight into its own packed buffer, multiplies, adds the bias and applies ReLU. If a layer has fewer units than threads, the output channels are split instead. The split is static.
**Consequence.** No line is shared between writers, and the result does not depend on the thread count, bit for bit. The `im2col` matrix (up to 1.1 MiB) is never written to memory. A static split assumes equally fast cores, so another busy process slows the whole layer down.

## ADR-029: Tell ThreadSanitizer about OpenMP's fork and join, do not suppress it
**Context.** GCC's OpenMP library is not instrumented, so ThreadSanitizer reports false races at every parallel region.
**Decision.** `parallel_for` marks the start and the end of a region with `__tsan_release` and `__tsan_acquire`. No suppression file is used.
**Consequence.** Races between threads inside a region are still found. We checked that by making all threads write the same pixels, which ThreadSanitizer reported.

## ADR-030: Copy ONNX Runtime's requantization exactly, in float
**Context.** An int32 sum must become a uint8 code. Fixed-point multiply and shift avoids float, but rounds differently from ONNX Runtime, which computed the logits our thresholds were fitted on.
**Decision.** Convert to float32, multiply once, clamp, round halves to even. A NumPy version of the whole network proves in the Python tests that this arithmetic gives ONNX Runtime's logits.
**Consequence.** The parity gate for INT8 is equality, which finds errors that a tolerance would hide. A target without a float unit would need the fixed-point form.

## ADR-031: Exact INT8 products on AVX2, no `vpmaddubsw`
**Context.** `vpmaddubsw` adds two u8 x s8 products in int16, and 2 x 255 x 127 does not fit.
**Decision.** Widen even and odd bytes to int16 and use `vpmaddwd`, which adds in int32. The packed layout, groups of 4 values, is the one that VNNI needs.
**Consequence.** Two multiplications where the unsafe version needs one, but the weights keep all 8 bits. A test with the most extreme values guards it. INT8 slivers are at most 9 KiB deep, so no cache blocking is needed.

## ADR-032: Wait for a quiet machine, and say so when it was not
**Context.** Other programs run on this laptop. With 8 OpenMP threads and the default settings, the median latency of a run jumped by more than an order of magnitude between rounds, because idle threads spin and keep the working one from its core.
**Decision.** The driver measures how much CPU time other processes use during each run. It repeats a run that was disturbed, and after a time limit keeps the least disturbed one and marks it. The report holds the number of marked runs per row. Our kernels run with `GOMP_SPINCOUNT=1000`; one extra row shows the default. Hardware counters are switched on only around the measured loop.
**Consequence.** Rows with marked runs are upper limits of the latency. A program that uses our runtime with OpenMP should set the spin limit too.
