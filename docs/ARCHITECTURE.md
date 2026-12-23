# WaferLens-CPP Architecture

> **Provenance.** Reconstructed on 2026-12-23 from `CLAUDE.md` and the Phase 0-2
> brief, because this file did not exist in the repository. If an original
> version turns up, it takes precedence.

## 1. System overview

```
 LSWMD.pkl ──► load ──► dedup ──► lot-grouped split ──► encode (3,64,64)
 (Colab)                              │
                  ┌───────────┬───────┴────┬───────────────┐
                train        val         calib       test + ood_test (Donut)
                  │           │            │               │
                  ▼           ▼            ▼               ▼
              focal loss   model      temperature,     accuracy, ECE, AUROC,
              training     selection  OOD threshold,   Grad-CAM, shortcut audit
                  │                   INT8 calibration
                  ▼
         WaferNet-Mini ──► Conv+BN fold ──► layer IR ──┬──► wafernet.onnx ──► Quark INT8, ORT C++
                                                       ├──► wafernet.wlbin ─► custom C++17 runtime
                                                       └──► golden tensors ─► parity gate
```

Training runs on Colab (T4). Everything else runs on a CPU-only laptop.

## 2. What makes this project distinctive

1. **Leakage-proof evaluation.** Splits are disjoint by lot and by wafer content.
2. **Open-set recognition.** `Donut` is never trained on, so it is a real unknown.
3. **Shortcut audit.** Dies are shuffled inside the wafer to test whether the model reads spatial patterns or only counts failures.
4. **One layer IR, two exporters.** ONNX and `.wlbin` come from the same folded layer list, so they cannot drift apart.
5. **A hand-written runtime with a numerical gate.** No optimization lands until parity holds.

## 3. Data contract

| Item | Contract |
|---|---|
| Raw die values | `0` = no die, `1` = pass, `2` = fail. Anything else is an error. |
| Known classes (index order) | `none, Center, Edge-Loc, Edge-Ring, Loc, Near-full, Random, Scratch` |
| Open-set class | `Donut`, only ever in `ood_test` |
| Dedup key | BLAKE2b of the map after resizing to 64x64, so no network input repeats |
| Duplicates with conflicting labels | Whole group dropped |
| Split key | `lotName`; each lot lives in one of `train / val / calib / test` |
| Lots with a Donut wafer (counted before dedup) | Forced to the test side as a whole |
| Resize | Nearest neighbour, integer arithmetic (below) |
| Tensor | `float32`, `(3, 64, 64)`, channel `c` is `map == c`, channels sum to 1 |

**Nearest-neighbour index.** For output index `i` in `[0, 64)` and source length `n`:

```
src(i) = floor((2i + 1) * n / 128)
```

This is the half-pixel-centre rule in exact integer arithmetic, so the C++ port
cannot differ through float rounding.

## 4. WaferNet-Mini

| # | Layer | Output | Weights | MACs |
|---|---|---|---|---|
| 1 | Conv 3x3, 3→16, s1 + BN + ReLU | 16x64x64 | 432 | 1.77 M |
| 2 | Conv 3x3, 16→32, s2 + BN + ReLU | 32x32x32 | 4,608 | 4.72 M |
| 3 | Conv 3x3, 32→32, s1 + BN + ReLU | 32x32x32 | 9,216 | 9.44 M |
| 4 | Conv 3x3, 32→64, s2 + BN + ReLU | 64x16x16 | 18,432 | 4.72 M |
| 5 | Conv 3x3, 64→64, s1 + BN + ReLU | 64x16x16 | 36,864 | 9.44 M |
| 6 | Conv 3x3, 64→128, s2 + BN + ReLU | 128x8x8 | 73,728 | 4.72 M |
| 7 | Global average pool | 128 | 0 | 0 |
| 8 | Linear 128→8 | 8 | 1,024 | ~0 |

The op set is only Conv, ReLU, GAP and Linear. That is all the C++ runtime has to implement.

## 5. Math contracts

**Focal loss** with class weights `a_y` and focusing parameter `g`:

```
L = - sum_i a_{y_i} (1 - p_i)^g log p_i / sum_i a_{y_i},   p_i = softmax(z_i)[y_i]
```

At `g = 0` this equals PyTorch's weighted cross-entropy with mean reduction.

**Class weights** use the effective number of samples: `a_c ∝ (1 - b) / (1 - b^{n_c})`, normalised to mean 1.

**Energy score:** `E(x) = -T log sum_k exp(z_k / T)`. Higher means more likely unknown. The OOD score uses `T = 1`. The threshold is the 95th percentile of energy on `calib`.

**Temperature scaling:** `softmax(z / T*)`, with `T*` minimising NLL on `calib`. Used only for confidence, never for the energy score.

**ECE** with 15 equal-width bins: `sum_b (n_b / N) |acc(b) - conf(b)|`.

**Conv+BN folding**, with `s = gamma / sqrt(var + eps)`:

```
W' = W * s        (per output channel)
b' = beta + (b - mu) * s
```

**Parity gates**

| Comparison | Bound |
|---|---|
| Folded vs unfolded (float64, algebra) | `< 1e-6` |
| Folded vs unfolded (float32, rounding only) | `< 1e-4`, measured value reported |
| ONNX Runtime vs PyTorch folded (float32) | `< 1e-5` |
| Custom C++ runtime vs golden (float32) | `< 1e-5` |

## 6. `.wlbin` format, version 1

Little-endian. Payload offsets are multiples of 64 so the file can be mapped and
read directly with aligned SIMD loads.

```
offset 0    header, 64 bytes
            char[8] magic "WLBIN\0\0\0"
            u32 version, u32 layer_count
            u32 in_channels, u32 in_height, u32 in_width, u32 num_classes
            f32 temperature, f32 energy_threshold
            u64 payload_offset, u64 payload_bytes
            u32 payload_crc32, u32 reserved
offset 64   layer_count records, 64 bytes each
            u32 op (1 = Conv2D, 2 = GlobalAvgPool, 3 = Linear)
            u32 in_channels, u32 out_channels, u32 kernel, u32 stride, u32 padding
            u32 relu_after, u32 reserved
            u64 weight_offset, u64 weight_count      (offsets relative to payload)
            u64 bias_offset,   u64 bias_count
payload     float32 tensors, each start padded to 64 bytes
            Conv weights are OIHW, Linear weights are (out, in)
```

## 7. Pipeline stages and artifacts

Each stage is `python -m waferlens.<name> --out artifacts` and reads what the previous ones wrote.

| Stage | Does |
|---|---|
| `prepare` | Load, deduplicate, split, cache |
| `train` | Train and keep the best validation epoch |
| `evaluate` | Test metrics, temperature, OOD threshold and metrics |
| `explain` | Grad-CAM figure, shortcut audit |
| `export` | Fold, check parity, write ONNX, `.wlbin`, golden tensors |

Phase 3 adds stages in `waferlens.quant`. `quantize` runs in `.venv-quark`, the rest in `.venv`.

| Stage | Does |
|---|---|
| `quant.quantize` | Quark INT8 export: MinMax, Percentile, Entropy |
| `quant.infer` | Cache the logits of all four models; fit and store their temperature and thresholds |
| `quant.report` | Accuracy, macro-F1, ECE, size |
| `quant.ood_drift` | Energy and max-softmax AUROC, threshold re-fit, clipping ablation |
| `quant.sqnr` | Per-layer noise against the golden tensors |

Later stages refuse a checkpoint trained on another split, and `export` refuses thresholds fitted for another model (ADR-016).

| Path | Content |
|---|---|
| `artifacts/models/` | `wafernet.onnx`, `wafernet_int8_*.onnx`, `wafernet.wlbin`, `metadata.json`, `calibration.json`, `wafernet.pth` (not committed) |
| `artifacts/golden/` | 32 inputs and logits, layer activations for 4 samples (`.npy`, not committed), `manifest.json` |
| `artifacts/calibration/` | `calib_maps.npz` for INT8 calibration (not committed) |
| `artifacts/reports/` | JSON metrics and figures; every report names its `data_source` |

A report with `data_source: synthetic` is a smoke test and must never be quoted as a result.

## 8. Serving pipeline (C++)

```
 calling thread                                  worker threads
 source() ──► Job{id, wafer, time} ──► RingBuffer(32) ──► encode ► ORT ► decide ──► sink()
                 blocks when full ◄── backpressure             one shared session   one at a time
```

| Contract | Rule |
|---|---|
| Input | Native wafer map, values 0/1/2; resized and encoded in C++ exactly as in Python |
| Order | Results arrive in completion order and carry the stream position as `id` |
| Shutdown | At the end of the stream the queue drains; every wafer gets one result |
| Errors | The first error from source, worker or sink stops the pipeline and is rethrown |
| Decision | Class, temperature-scaled confidence, energy, 1 - max-softmax, one unknown flag for each score |
| Thresholds | Read from the ONNX metadata, so each model uses its own |

`python -m waferlens.ort_bench --int8 minmax` measures it and writes `artifacts/reports/ort_bench.json`.

## 9. Custom C++ runtime and the `.wlint8` format

```
 wafernet.wlbin ──► CpuModel  (FP32)    pad ──► per thread: gather + pack ──► 6x16 tile ──► bias, ReLU
 wafernet_int8_minmax.wlint8 ──► Int8Model    the same with u8 x s8, 8x16 tile ──► requantize
```

| Contract | Rule |
|---|---|
| Reference | Naive loops; every other kernel is compared with them and with PyTorch or ONNX Runtime |
| FP32 parity | Each layer within `1e-5` of PyTorch; the same bits for every thread count |
| INT8 parity | The same integers from every kernel, and logits equal to ONNX Runtime's |
| INT8 rounding | `q = clamp(rint(float(acc) * m), -z, 255 - z) + z`, `m = s_x s_w / s_y` in float32, halves to even |
| Dispatch | Checked at run time; files with AVX code contain only intrinsics |

`python -m waferlens.quant.export_int8` copies the integers of the Quark model into this file.
Little-endian; tensors start at multiples of 64 bytes.

```
offset 0    header, 64 bytes
            char[8] magic "WLINT8\0\0"
            u32 version, u32 layer_count, u32 in_channels, u32 in_height, u32 in_width, u32 num_classes
            f32 temperature, f32 energy_threshold
            u64 payload_offset, u64 payload_bytes, u32 payload_crc32, f32 msp_threshold
offset 64   layer_count records, 64 bytes each
            u32 op, u32 in_channels, u32 out_channels, u32 kernel, u32 stride, u32 padding
            i32 in_zero, i32 out_zero, f32 in_scale, f32 out_scale
            u64 weight_offset, u64 weight_scale_offset, u64 bias_offset
payload     int8 weights, float32 weight scales, int32 biases
```
