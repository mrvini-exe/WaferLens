# 03: Quantization and AMD Quark

Every measured number here comes from `quant_report.json`, `quant_ood_report.json`
or `quant_sqnr_report.json` in `artifacts/reports/`: 25,233 test wafers, 555 Donut
wafers, AMD Quark 0.14.

---

## 1. First-principles concepts and exact math

### 1.1 Affine quantization

```
q  = clip( round(x / s) + z, q_min, q_max )        quantize
x' = s (q - z)                                     dequantize

asymmetric uint8:  s = (max - min) / 255,  z = round(-min / s)
symmetric int8:    s = max|x| / 127,       z = 0
```

Two different errors come out of this:

```
          clipping            rounding, at most s/2           clipping
   ──────────────────┤■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■├──────────────────
                    min                              max
```

**The central trade-off:** a wider range clips less but makes `s` larger, so
everything inside the range is rounded more coarsely. Calibration chooses the
point between the two.

### 1.2 Why activations are uint8 and weights are int8

After a ReLU every value is at least 0. A symmetric int8 range would leave codes
-127 to -1 unused, which wastes one bit. With `z = 0`, clipping at code 0 *is* the
ReLU, so Quark removed all six Relu nodes from our graph.

Weights stay symmetric for a different reason. Expand the integer product:

```
sum (q_x - z_x)(q_w - z_w) = sum q_x q_w - z_x sum q_w - z_w sum q_x + N z_x z_w
                                           └ constant ┘   └ depends on the input ┘
```

`z_w = 0` removes the term that would have to be computed for every input.

### 1.3 Integer convolution

```
uint8 x ─┐
         ├─► q_x * q_w ─► int32 accumulator ─► x (s_x s_w / s_y) ─► + z_y ─► uint8
int8  w ─┘                 + int32 bias          requantize
                           (bias scale = s_x s_w)
```

The largest possible sum for one output of conv 5 is
`64 x 9 x 255 x 127 = 18.7 M`, far below the int32 limit of 2.1 G. An int16
accumulator could overflow after two products.

### 1.4 Per-channel weights

Batch norm folding multiplies each output channel by its own `gamma / sqrt(var)`,
so channels can have very different ranges. One shared scale would round the small
channels to almost nothing. A scale per output channel fixes this at no cost,
because each output channel has its own accumulator. Activations cannot be
per-channel: one sum mixes all input channels, so they must share a scale.

### 1.5 Calibration methods

| Method | Range | Weakness |
|---|---|---|
| MinMax | The largest value seen | One outlier stretches the range |
| Percentile (99.999%) | Drops the rarest values | The percentile is a guess |
| Entropy | Minimises `KL(P ‖ Q)` between the float and quantized histograms | Values common activations over rare, large ones |

```
KL(P || Q) = sum_i P(i) log( P(i) / Q(i) )
```

Entropy tries many thresholds. For each it folds the clipped tail into the last
bin and compares the histograms. The measure counts *how often* values occur, not
how much they matter to the result.

### 1.6 SQNR

```
SQNR = 10 log10( sum x^2 / sum (x - x')^2 )   dB
```

Rounding noise is roughly uniform in `[-s/2, s/2]`, with variance `s^2 / 12`. One
extra bit halves `s`, which divides the noise power by 4: **6.02 dB per bit**. An
8-bit signal that fills its range reaches roughly 48 dB. Values near 40 dB are
normal, because real activations do not fill the range evenly.

### 1.7 QDQ graphs

```
QOperator:  x ─► QLinearConv ─► y              integer operator, fixed at export
QDQ:        x ─► Q ─► DQ ─► Conv ─► Q ─► DQ    float graph with markers
```

A QDQ file is a normal float graph plus a statement of where to round. The runtime
matches `DQ → Conv → Q` and replaces it with its best integer kernel. Hardware
without INT8 support can still run the file.

---

## 2. How we implemented it

| Step | Where |
|---|---|
| Environment | [`setup_quark_env.sh`](../../scripts/setup_quark_env.sh) |
| Calibration data | [`reader.py`](../../python/src/waferlens/quant/reader.py) |
| Quark export | [`quantize.py`](../../python/src/waferlens/quant/quantize.py) |
| Logits cache, temperature, thresholds | [`infer.py`](../../python/src/waferlens/quant/infer.py) |
| Accuracy, ECE, size | [`report.py`](../../python/src/waferlens/quant/report.py) |
| Open-set drift | [`ood_drift.py`](../../python/src/waferlens/quant/ood_drift.py) |
| QDQ parsing and emulation | [`qdq.py`](../../python/src/waferlens/quant/qdq.py) |
| Per-layer SQNR | [`sqnr.py`](../../python/src/waferlens/quant/sqnr.py) |

To reproduce everything (needs `artifacts/cache`, made by `waferlens.prepare`):

```bash
export PYTHONPATH=python/src
.venv-quark/bin/python -m waferlens.quant.quantize
.venv/bin/python -m waferlens.quant.infer
.venv/bin/python -m waferlens.quant.report
.venv/bin/python -m waferlens.quant.ood_drift
.venv/bin/python -m waferlens.quant.sqnr
```

**Same wafers as on Colab.** The checkpoint stores a fingerprint of its split. We
rebuilt the split on the laptop, and `infer` refuses to run unless the fingerprints
match. The FP32 row below reproduces Colab's accuracy exactly.

### 2.1 Accuracy, calibration and size

| Model | Accuracy | Macro-F1 (test) | Macro-F1 (calib) | ECE raw | ECE after own T | Predictions changed | Size |
|---|---|---|---|---|---|---|---|
| FP32 | 97.89% | 0.8896 | 0.8866 | 0.0982 | 0.0038 | 0 | 580,744 B |
| MinMax | 97.91% | 0.8876 | **0.8865** | 0.0962 | 0.0043 | 44 | 163,101 B |
| Percentile | 97.94% | 0.8928 | 0.8819 | 0.0965 | 0.0036 | 46 | 163,104 B |
| Entropy | 97.67% | 0.8738 | 0.8804 | 0.0958 | 0.0039 | 215 | 163,101 B |

- **We use MinMax**, because it has the best macro-F1 on `calib`. Percentile scores higher on test, but choosing it for that reason would be selection on the test set. The two methods swap places between the splits, so the difference is noise.
- **INT8 does not beat FP32.** Percentile corrected 27 wafers and broke 15.
- **Entropy is worse for a reason:** Scratch F1 falls from 0.767 to 0.682, and Edge-Loc from 0.851 to 0.808.
- **Re-fitting the temperature did not lower ECE here.** With the FP32 temperature, MinMax would have 0.0039 instead of 0.0043, and Percentile 0.0035 instead of 0.0036. Only Entropy gains (0.0043 to 0.0039). The differences are tiny. We re-fit anyway, because the right value is not known before measuring on test, and test must not decide it.
- **3.56x smaller, not 4x.** Biases are int32, and the scales, the graph and the metadata do not shrink.

### 2.2 Which layers are sensitive?

SQNR in dB, higher is better. *Cumulative* is measured inside the real INT8 model.
*Alone* is the SQNR of the final logits when only that layer is INT8. The cumulative
values come from 4 golden wafers (none, Center, Edge-Loc, Edge-Ring), because only
those have stored activations. The *alone* values use all 32 golden wafers.

| Layer | MinMax cumulative | MinMax alone | Entropy cumulative | Entropy alone |
|---|---|---|---|---|
| conv 0 | 39.9 | 44.8 | 38.7 | 47.3 |
| conv 1 | 39.2 | 49.4 | 39.5 | 50.8 |
| conv 2 | 38.1 | 56.6 | 35.2 | 43.5 |
| conv 3 | 36.7 | 54.2 | 18.2 | 21.8 |
| conv 4 | 35.9 | 53.0 | 14.4 | 19.3 |
| conv 5 | **31.9** | 54.2 | 10.6 | **13.4** |
| pooling | 37.4 | 48.4 | 14.0 | 29.8 |
| linear | 42.7 | **43.7** | 13.1 | 15.5 |

**The cumulative column is misleading for MinMax.** It makes conv 5 look worst. But
quantizing conv 5 alone leaves the logits at 54 dB, one of the *least* harmful
layers.

The noise is mostly its own. Fed with exact FP32 input, conv 5 still reaches only
32.8 dB, against 31.9 dB inside the full INT8 model:

```
share of its own noise = 10^(-32.8/10) / 10^(-31.9/10) = 0.81
```

So about 80% comes from rounding its own output, whose range is wide (up to 60.7,
one step is 0.24), and about 20% from the layers before it. It is harmless because
the pooling layer then averages 64 positions, which cancels much of a rounding error
that changes sign from position to position. The layers that really matter are the
linear layer and conv 0.

**For Entropy the problem is clipping in convs 3 to 5 and in the linear layer.**
Each of them alone pulls the logits down to 13 to 22 dB. Their weights alone reach
46 dB or more, so the weights are fine. The output of conv 5 is cut at 6.5, although
values up to 60.7 occur. Averaging does not help against clipping, because the error
always has the same sign.

### 2.3 Open-set drift

| Model | Energy AUROC | MSP AUROC | MSP drift, 95% interval | Donut flagged by MSP, re-fitted threshold |
|---|---|---|---|---|
| FP32 | 0.218 | 0.602 | | 27.6% |
| MinMax | 0.220 | 0.614 | +0.010 to +0.015 | 27.9% |
| Percentile | 0.221 | 0.613 | +0.008 to +0.014 | 27.4% |
| Entropy | 0.293 | **0.727** | +0.092 to +0.150 | 37.5% |

The interval is a paired bootstrap that draws whole lots. Wafers of one lot are
alike, so drawing single wafers would count them as independent and give an interval
that is too narrow.

**Why does the least accurate model detect Donut best?** INT8 rounds *and* clips, so
we separated the two by running FP32 with only Entropy's clipping:

```
                               energy AUROC   MSP AUROC   accuracy
FP32                              0.218         0.602      97.89%
FP32 + clipping, conv 5 only      0.233         0.614      97.75%
FP32 + clipping, all layers       0.288         0.719      97.71%
real INT8, Entropy                0.293         0.727      97.67%
```

Clipping explains almost all of it, but only when *all* layers clip.

**It is not the ReAct effect.** ReAct (Sun et al., 2021) clips the features just
before the linear layer. Our closest experiment clips only conv 5, just before the
pooling, and gives 0.614. That is a tenth of the gain.

**Nor does the model learn to recognise Donut.** Compare Donut with each group:

| MSP AUROC, Donut against | FP32 | MinMax | Entropy |
|---|---|---|---|
| all known wafers | 0.602 | 0.614 | 0.727 |
| `none` only | 0.597 | 0.610 | 0.737 |
| known defects only | 0.635 | 0.641 | 0.664 |

Most of the gain is against `none`, which is 86% of the test set. The median top
logit shows the same thing:

| Median top logit | none | Loc | Scratch | Near-full | Donut |
|---|---|---|---|---|---|
| FP32 | 3.3 | 2.4 | 3.3 | 9.6 | 5.3 |
| Entropy | 3.3 | 2.2 | 2.3 | 6.1 | 4.2 |

Clipping lowers the confidence of defects in general, Donut included, and leaves
`none` alone. A detector that finds "some defect" is not a detector of the unknown.

**What we may not conclude:** that Entropy should be deployed for this. We found the
effect by looking at Donut, so Donut cannot also confirm it. Testing it properly
needs another held-out class. Even 0.727 is a weak detector.

**Thresholds.** With MinMax the FP32 thresholds still work: the share of known wafers
kept changes by at most 0.1 points when they are re-fitted. With Entropy the stale energy threshold keeps
94.0% instead of 94.9%, so the re-fit matters more the more a method clips. We
always re-fit, because it is free and needs only `calib`.

---

## 3. Bugs, edge cases and traps

**Things that actually happened here**

1. **A stale temperature.** Our first exporter copied the FP32 metadata, so INT8 files claimed the FP32 temperature and thresholds. Every file now stores its own (ADR-019).
2. **The last calibration batch.** 460 wafers do not divide by 32. ONNX Runtime's histogram calibrators stack all batches and fail on a smaller last one. We use batch size 1.
3. **The right number with the wrong story.** An earlier version of this guide said that conv 5 inherits its noise, and that Entropy's gain is ReAct. An independent review compared both claims with the reports. The isolated SQNR contradicted the first, and a one-layer ablation the second.
4. **A test harness that always said "caught".** Our deliberate-breakage script failed on an import error, which looked like success for every breakage. A control run with nothing broken exposed it. It then found a real gap: no test noticed a threshold that was never re-fitted.
5. **Quark and onnx versions.** Quark 0.14 needs onnx 1.21 or 1.22. It has its own environment.

**General traps**

6. **Calibrating on test data** is leakage, even without labels.
7. **Preprocessing that differs** between calibration and inference gives wrong ranges and no error. We reuse the training encoder.
8. **Rare classes missing from calibration.** Random sampling would give 86% "none". Our set has up to 64 wafers per class.
9. **`vpmaddubsw` saturates.** Without VNNI, u8 x s8 pairs are added in int16, and `2 x 255 x 127 = 64,770` overflows. The usual cure is 7-bit weights (`reduce_range`). Our CPU has VNNI, which adds directly into int32.
10. **Rounding rule.** ONNX rounds halves to even. C's `round()` rounds away from zero, so a hand-written kernel can be off by one.
11. **Quantized logits are coarse.** Our output step is 0.18 with MinMax. That limits how fine any score computed from the logits can be.

---

## 4. Mock AMD interview Q&A

**Q1. Derive the scale and zero point for uint8.**
`s = (max - min) / 255`, `z = round(-min / s)`. The range must include 0, so that zero padding and ReLU zeros are exact.
*Follow-up: why must zero be exact?* An error in zero padding would be added at every border pixel, always with the same sign.

**Q2. Why symmetric weights but asymmetric activations?**
Activations after ReLU are one-sided, so asymmetry gains a bit. For weights, `z_w = 0` removes a correction term that depends on the input.
*Follow-up: what about `z_x`?* Its term uses only the weights, so it is computed once and folded into the bias.

**Q3. Compare MinMax, Percentile and Entropy on your model.**
MinMax and Percentile are within noise of FP32. Entropy clipped conv 5 at 6.5 out of 60.7, dropped the logits to 11 dB and lost 1.6 points of macro-F1.
*Follow-up: isn't Entropy supposed to be better?* It suits layers with rare, unimportant outliers. Here the large activations carried the class evidence.

**Q4. Which layer would you keep in FP32?**
With MinMax, the linear layer: it does the most harm alone, and it has only 1,024 of the 35 M MACs, so keeping it in float costs almost nothing. At 43.7 dB there is no need yet.
*Follow-up: why not conv 5, which has the lowest SQNR?* Its noise is mostly its own output rounding, but the pooling layer averages 64 positions and cancels much of it. Quantizing conv 5 alone leaves the logits at 54 dB.

**Q5. Does quantization break your OOD detector?**
Not with MinMax: MSP AUROC moves from 0.602 to 0.614. With Entropy it *rises* to 0.727. Clipping causes it, by making defects in general less confident. Against known defects only, the gain is small: 0.635 to 0.664.
*Follow-up: so would you ship Entropy?* No. The finding came from the held-out class, so it needs confirmation on another one.

**Q6. How did you choose the INT8 model?**
Best macro-F1 on the calibration split, not on test. Percentile was better on test, but the order flipped between the splits.
*Follow-up: how large is the noise?* 44 to 46 predictions out of 25,233 changed, some for the better and some for the worse.

**Q7. Why QDQ instead of QOperator?**
The file stays a valid float graph, so each backend picks its own integer kernels, and unsupported parts can fall back to float.
*Follow-up: how do you check that INT8 kernels are really used?* Save the optimized graph or a profile, and look for `QLinearConv`.

**Q8. Why accumulate in int32?**
One output of conv 5 sums 576 products of up to 32,385, about 18.7 M. That overflows int16 and fits easily in int32.
*Follow-up: how many products fit in int32?* About 66,000 in the worst case.

**Q9. Where does "6 dB per bit" come from?**
Noise variance is `s^2 / 12`. One more bit halves `s`, so noise power falls by 4, and `10 log10(4) = 6.02`.
*Follow-up: why do you see 40 dB and not 48?* Activations are mostly small, so they do not fill the range.

**Q10. INT8 is 4x smaller. Is it 4x faster?**
Not automatically. The gain depends on the kernels, on VNNI and on how much time goes to memory. We measured it in Phase 4.
*Follow-up: what does VNNI add?* `vpdpbusd` multiplies and accumulates 64 byte pairs into int32 in one instruction, instead of three.
