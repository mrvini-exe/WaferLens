# WaferLens-CPP Roadmap

> **Provenance.** Reconstructed on 2026-12-23 from `CLAUDE.md` and the Phase 0-2
> brief, because this file did not exist in the repository. C01-C10 follow that
> brief directly. C11-C28 are a proposed breakdown of the remaining mission and
> are open to change.

28 atomic commits, 6 phases. A box is checked only once its tests pass.

## Phase 0: Bootstrap and toolchain
- [x] **C01** `chore`: repo skeleton, `.gitignore`, `requirements.txt`, pytest config, design docs
- [x] **C02** `build(cpp)`: CMake C++17 + OpenMP + `ENABLE_ASAN` + GoogleTest/CTest, CPU feature probe

## Phase 1: Data integrity
- [x] **C03** `feat(data)`: LSWMD loader, label normalisation, hash deduplication, synthetic fixtures
- [x] **C04** `feat(data)`: lot-grouped stratified splitter with Donut held out for OOD
- [x] **C05** `feat(data)`: nearest-neighbour `(3, 64, 64)` encoder and rotational augmentation

## Phase 2: Model, trust, export
- [x] **C06** `feat(model)`: WaferNet-Mini and class-weighted focal loss
- [x] **C07** `feat(train)`: modular training loop, metrics, checkpointing
- [x] **C08** `feat(ood)`: energy-based OOD detector, ECE, temperature scaling
- [x] **C09** `feat(xai)`: Grad-CAM and shuffled-die shortcut audit
- [x] **C10** `feat(export)`: Conv+BN folding, ONNX, `.wlbin`, golden tensors, pipeline, Colab notebook

**Handoff:** run `notebooks/train_colab.ipynb` on a T4, copy `artifacts/` back.

## Phase 3: Quantization with AMD Quark
- [x] **C11** `feat(quant)`: separate Quark environment (needs `onnx` 1.21-1.22), calibration reader over the lot-disjoint calibration split
- [x] **C12** `feat(quant)`: Quark INT8 QDQ export with MinMax / Percentile / Entropy
- [x] **C13** `feat(quant)`: FP32 vs INT8 accuracy, ECE and size report
- [x] **C14** `feat(quant)`: OOD energy drift under INT8 and threshold re-fit
- [x] **C15** `feat(quant)`: per-layer sensitivity (SQNR) analysis

## Phase 4: C++ serving with ONNX Runtime
- [x] **C16** `feat(cpp)`: 64-byte aligned RAII tensor, `.npy` and `.wlbin` readers
- [x] **C17** `feat(cpp)`: ONNX Runtime session wrapper and golden parity test
- [x] **C18** `feat(cpp)`: bounded mutex/condition_variable ring buffer
- [x] **C19** `feat(cpp)`: multithreaded inference pipeline
- [x] **C20** `bench(cpp)`: p50/p95/p99 latency and throughput harness

## Phase 5: Custom Conv2D/GEMM runtime
- [x] **C21** `feat(runtime)`: naive FP32 Conv2D/Linear, golden parity gate `< 1e-5`
- [x] **C22** `feat(runtime)`: `im2col` + GEMM, `i-j-k` vs `i-k-j`
- [x] **C23** `perf(runtime)`: cache blocking and packing
- [x] **C24** `perf(runtime)`: AVX2/FMA micro-kernel with runtime dispatch
- [x] **C25** `perf(runtime)`: OpenMP parallelism and scaling study
- [x] **C26** `feat(runtime)`: INT8 kernels with `int32` accumulation
- [ ] **C27** `bench(runtime)`: `perf` counters and Roofline model
- [ ] **C28** `docs`: README with measured results only, final interview bank pass

## Extensions
- [ ] **C29** `perf(runtime)`: AVX-512 VNNI INT8 micro-kernel
- [ ] **C30** `perf(runtime)`: no heap allocation during inference
- [ ] **C31** `feat(cli)`: `waferlens_inspect` command-line tool
- [ ] **C32** `fix(review)`: findings of an independent audit
- [ ] **C33** `docs(learn)`: interview bank, whiteboard derivations, resume and pitch
