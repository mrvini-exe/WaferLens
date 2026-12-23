# CLAUDE.md — WaferLens-CPP

## Project Mission
Build **WaferLens-CPP**: a semiconductor wafer defect diagnosis system (WM-811K) featuring open-set recognition, Grad-CAM explainability, an ONNX Runtime + AMD Quark INT8 pipeline, and a custom cache-aware, multithreaded C++17 Conv2D/GEMM inference runtime.

## Environment & Split Workflow
- **Local Machine:** Ubuntu Linux (x86_64 Intel i5, CPU-only, NO dedicated GPU). Use for repo setup, unit tests, AMD Quark (CPU ONNX backend), ONNX Runtime C++, custom C++17 runtime, `perf`, and Git commits.
- **Training Machine:** Google Colab (T4 GPU). Modularize all training/evaluation/export code in `python/src/`, verify locally with synthetic wafer unit tests, and invoke cleanly from `notebooks/train_colab.ipynb` to export `artifacts/`.
- **Hardware Honesty:** Check `lscpu` before writing AVX2/FMA intrinsics. Never add untested ROCm/HIP code.

## Reference Docs (Read Before Acting)
- `docs/ARCHITECTURE.md` — Technical design, novelty hooks, and exact math contracts.
- `docs/ROADMAP.md` — 28 atomic commits across 6 phases.
- `docs/DECISIONS.md` — Architecture Decision Records (ADRs).
- `docs/learn/` — Structured study guides + AMD interview Q&A bank (mandatory deliverable).

## Autonomous Execution & Multi-Commit Protocol
1. **Lead & Execute End-to-End:** Make strong engineering decisions independently. Do NOT pause after every single commit—execute the full requested phase/batch continuously, creating **multiple clean, atomic Conventional Commits** in one run (`C01`, `C02`, ... per `docs/ROADMAP.md`).
2. **Test Before Every Commit:** Never commit broken code. Run `pytest` or `cmake`/`ctest` (including Debug+ASan for C++) before each atomic commit.
3. **Update Roadmap:** Check off `[x]` completed commits in `docs/ROADMAP.md` as you go.
4. **Pause Only at Real Handoffs:** Stop only when user action is required (e.g., running `notebooks/train_colab.ipynb` on Colab) or at the end of the requested milestone, then summarize what was built and exact next steps.

## Mandatory Learning & Interview Prep Protocol (`docs/learn/`)
As you build each phase, write clear, deep, interview-ready study files in `docs/learn/`:
- `00_system_and_toolchain.md` — CPU ISA (AVX2/FMA), cache hierarchy, CMake, OpenMP, ASan.
- `01_wm811k_data_and_leakage.md` — Lot-grouped splits, deduplication, categorical 3-channel encoding, class imbalance.
- `02_cnn_ood_xai_bn_folding.md` — Conv2D math, Focal loss, Energy-based OOD, ECE, Grad-CAM, shortcut audit, offline BN folding derivation.
- `03_quantization_and_amd_quark.md` — FP32→INT8 affine/symmetric math, MinMax vs Entropy vs Percentile calibration, QDQ graphs, OOD drift under quantization.
- `04_cpp17_ort_and_concurrency.md` — RAII, 64-byte alignment, mutex/condition_variable ring buffers, false sharing, tail latency (p50/p95/p99).
- `05_gemm_cache_simd_roofline.md` — `im2col`, `i-j-k` vs `i-k-j`, cache blocking/tiling, OpenMP, AVX2/FMA, `int32` accumulation, Linux `perf`, Roofline model.
- `INTERVIEW_QNA_BANK.md` — Master rapid-fire AMD interview Q&A bank updated after every phase.

**Required template for every `docs/learn/0X_*.md` file:**
1. **First-Principles Concept & Exact Math** (equations + ASCII memory/dataflow diagrams).
2. **How We Implemented It** (exact file paths, functions, and why we chose this design over alternatives).
3. **Bugs, Edge Cases & Traps** (what breaks in production and what interviewers test).
4. **Mock AMD Interview Q&A** (6–10 realistic questions with crisp answers + likely follow-up probes).

Also log concise architectural choices in `docs/DECISIONS.md`.

## Build & Verification Commands
- **Python Tests:** `pytest python/tests -v`
- **C++ Debug + ASan:** `cmake -B build-debug -DCMAKE_BUILD_TYPE=Debug -DENABLE_ASAN=ON && cmake --build build-debug -j && ctest --test-dir build-debug --output-on-failure`
- **C++ Release:** `cmake -B build-release -DCMAKE_BUILD_TYPE=Release && cmake --build build-release -j`

## Hard Engineering Invariants
1. **No Data Leakage:** Deduplicate WM-811K and split strictly by `lotName` (group split). Hold out `Donut` for open-set testing only.
2. **No Bilinear Wafer Resizing:** Resize categorical wafer maps (`0/1/2`) ONLY with nearest-neighbor and encode as `(3, 64, 64)` binary channels.
3. **Numerical Parity Gate:** Custom C++17 FP32 runtime must match PyTorch `eval()` golden tensors within `max_abs_diff < 1e-5` before any optimization commit.
4. **Measured Benchmarks Only:** Zero fabricated numbers in docs/README. All metrics must come from scripts saved in `artifacts/reports/`.
5. **Clean Git Hygiene:** Never commit `LSWMD.pkl`, datasets, `build-*`, or large `.pth` checkpoints.
