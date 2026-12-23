# 02: CNN, OOD Detection, Explainability and BN Folding

Section 3 has the real WM-811K results; every number there comes from
`artifacts/reports/`. Numbers marked *smoke* come from synthetic wafers and only
illustrate a mechanism.

## 1. First-principles concepts and exact math

### 1.1 Conv2D

```
y[o, h, w] = b[o] + sum_i sum_k sum_l  W[o, i, k, l] * x[i, h*s + k - p, w*s + l - p]

output size = floor((H + 2p - K) / s) + 1
MACs        = C_out * H_out * W_out * C_in * K * K
parameters  = C_out * C_in * K * K      (+ C_out with a bias)
```

Layer 3 of WaferNet-Mini: `32 * 32 * 32 * 32 * 9 = 9.44 M` MACs with only 9,216 weights.
Each weight is used 1,024 times, once per output position. That reuse is why
convolution is limited by compute if its data stays in cache, and why it is
worth optimising.

```
 3x64x64 ─► 16x64x64 ─► 32x32x32 ─► 32x32x32 ─► 64x16x16 ─► 64x16x16 ─► 128x8x8 ─► GAP ─► 8
            1.77M       4.72M       9.44M       4.72M       9.44M       4.72M     = 34.8 M MACs
```

**Receptive field.** `r_out = r_in + (K - 1) * j`, where `j` is the product of
earlier strides. Through the six layers: 3, 5, 9, 13, 21, 29 pixels. A single
final feature sees 29 of 64 pixels, so a full Edge-Ring is recognised only after
global pooling combines many positions.

### 1.2 Batch norm

```
train:  y = gamma * (x - mean_batch) / sqrt(var_batch + eps) + beta      per channel
eval:   the same with running averages, which are constants
```

In eval mode it is just `y = s * x + t` with constant `s` and `t`. That is what makes folding possible.

### 1.3 Focal loss

```
L = - sum_i a_{y_i} (1 - p_i)^gamma log p_i  /  sum_i a_{y_i}
```

| p of the true class | cross-entropy | focal, gamma = 2 | ratio |
|---|---|---|---|
| 0.9 | 0.105 | 0.00105 | 1/100 |
| 0.5 | 0.693 | 0.173 | 1/4 |
| 0.1 | 2.303 | 1.865 | 1/1.2 |

There are about 147,000 mostly easy "none" wafers. Focal loss stops their many tiny losses from adding up to more than the rare classes.

**Effective number of samples:** `E_n = (1 - b^n) / (1 - b)`, weight `= 1 / E_n`.
With `b = 0.999` it levels off near 1,000, so classes of 6,000 and 95,000 wafers
get almost equal weights. A class with 100 wafers gets about 10x more.

### 1.4 Energy-based OOD detection

```
p(y | x) = e^{z_y} / sum_k e^{z_k}          softmax: unchanged if every z shifts by c
E(x)     = - T log sum_k e^{z_k / T}        energy: shifts by exactly -c
```

Read a classifier as an energy model with `E(x, y) = -z_y`. Summing over `y`
gives `log p(x) = -E(x) + const`. Energy therefore plays the part of an
unnormalised log-density, and softmax divides that information away.

```
z = [ 9, 1, 0 ]   softmax max 0.9995  E = -9.0    strong evidence
z = [ 5, 1, 0 ]   softmax max 0.976   E = -5.0
z = [ 1,-3,-4 ]   softmax max 0.976   E = -1.0    same softmax, far weaker evidence
```

**AUROC** is the chance that a random unknown scores above a random known.
**FPR@95** is the share of unknowns accepted when 95% of knowns are.

### 1.5 Calibration

```
ECE = sum_b (n_b / N) * | accuracy(b) - confidence(b) |
```

Temperature scaling fits one number, `T* = argmin NLL(softmax(z / T))`. It keeps
the ranking of the classes, so accuracy cannot change. Focal loss tends to give
under-confident outputs, so expect `T* < 1` (ours: 0.471).

### 1.6 Grad-CAM

```
w_k = mean over (h, w) of  d z_c / d A_k[h, w]
CAM = ReLU( sum_k w_k A_k )
```

Our head is GAP followed by Linear: `z_c = sum_k W_ck * (1/HW) sum_hw A_k[h,w] + b_c`. Therefore

```
d z_c / d A_k[h, w] = W_ck / (HW)      the same at every position
```

Grad-CAM is then exactly `ReLU(sum_k W_ck A_k)` up to a constant: the classic CAM. The test uses this as ground truth.

### 1.7 Folding batch norm into a convolution

Start from `u = W * x + b` followed by batch norm, with `s = gamma / sqrt(var + eps)`:

```
y  = s (W * x + b - mean) + beta
   = (s W) * x  +  [ s (b - mean) + beta ]
      └ W' ┘        └──────── b' ────────┘
```

It is exact because convolution is linear and `s` is constant per output channel.
It removes six passes over the feature maps at no cost in accuracy.

**Precision.** In float32 one rounding step near 10 is `2^-20`, about 9.5e-7. An
absolute `1e-6` bound in float32 would therefore test luck. We check the algebra
in float64 (*smoke*: 3e-15) and report the float32 difference separately (*smoke*: 1e-6).

---

## 2. How we implemented it

| Topic | Code |
|---|---|
| Network | `WaferNetMini`, `ConvBNReLU` in [`model.py`](../../python/src/waferlens/model.py) |
| Loss | `FocalLoss`, `effective_number_weights` in [`losses.py`](../../python/src/waferlens/losses.py) |
| Training | `fit` in [`train.py`](../../python/src/waferlens/train.py): AdamW, one-cycle, mixed precision |
| Metrics | `classification_report` in [`metrics.py`](../../python/src/waferlens/metrics.py) |
| Calibration | `fit_temperature`, `expected_calibration_error` in [`calibration.py`](../../python/src/waferlens/calibration.py) |
| Open set | `energy_score`, `auroc`, `fpr_at_id_tpr` in [`ood.py`](../../python/src/waferlens/ood.py) |
| Grad-CAM | `grad_cam` in [`gradcam.py`](../../python/src/waferlens/gradcam.py) |
| Audit | `shortcut_audit`, `shuffle_dies` in [`audit.py`](../../python/src/waferlens/audit.py) |
| Folding | `fold_conv_bn`, `fold_model`, `FoldedNet` in [`fold.py`](../../python/src/waferlens/fold.py) |
| Export | [`onnx_export.py`](../../python/src/waferlens/onnx_export.py), [`wlbin.py`](../../python/src/waferlens/wlbin.py), [`export.py`](../../python/src/waferlens/export.py) |

```
checkpoint ─► fold_model ─► [LayerSpec, ...] ─┬─► build_onnx   ─► wafernet.onnx
                                              ├─► write_wlbin  ─► wafernet.wlbin
                                              └─► FoldedNet    ─► golden/*.npy
```

**Choices and rejected alternatives**

- **No pooling, no residuals** (ADR-008): one kernel, Conv2D, is worth almost all the C++ effort.
- **Focal loss rather than oversampling.** Oversampling 97 Near-full training wafers a thousand times invites memorisation.
- **The calibration split sets every threshold** (ADR-006, ADR-011). Donut sets none of them.
- **Hand-built ONNX graph** (ADR-014) rather than `torch.onnx.export`.
- **A pure NumPy interpreter in the tests** runs the `.wlbin` file, which proves the file is complete before any C++ exists.

### The shortcut audit

| Input | What is left | A model that reads patterns | A model that counts failures |
|---|---|---|---|
| Original | everything | correct | correct |
| Shuffled dies | outline, failure count | fails on spatial classes | **still correct** |
| Mask only | outline, grid size | says "none" | says "none" |

Random and Near-full are **controls**. They are defined by density and must survive the shuffle. If they do not, shuffled wafers are simply unfamiliar and the audit proves nothing.

---

## 3. Real results on WM-811K

Trained on Colab (T4, 30 epochs, best epoch 23). Test set: 25,233 wafers from
lots never seen in training, plus 555 Donut wafers.

| Measure | Value | Report |
|---|---|---|
| Accuracy | 97.89% | `eval_report.json` |
| Macro-F1 | 0.8896 | `eval_report.json` |
| Weakest classes (F1) | Loc 0.746, Scratch 0.767 | `eval_report.json` |
| Temperature | 0.471 | `eval_report.json` |
| ECE before, after | 0.0982, 0.0038 | `eval_report.json` |
| Shortcut audit: spatial, control retention | 0.0015, 1.014 | `shortcut_report.json` |

`T* < 1` means the raw model was under-confident, which is the usual effect of
focal loss.

### Open-set detection does not work well here

| Score | AUROC, all known | AUROC, defects only | FPR@95 |
|---|---|---|---|
| Energy | **0.218** | 0.495 | 0.932 |
| Max-softmax | **0.602** | 0.635 | 0.721 |

An AUROC of 0.5 is a coin toss. At 0.218 the energy score is not merely weak, it
is **backwards**: Donut usually looks *more* familiar than a real known wafer.

What we measured (median energy per class, `quant_ood_report.json`):

```
more familiar                                                    less familiar
Edge-Ring  Near-full  DONUT  Center  Random  Scratch  none   Loc    Edge-Loc
 -14.3       -9.6     -5.5    -4.4    -4.1    -3.5   -3.4   -2.7     -2.5
```

- 444 of 555 Donut wafers are called Loc (`ood_report.json`). The median top logit is 5.3 for Donut and only 2.4 for real Loc wafers (`quant_ood_report.json`). A likely reason is that a donut is a large, clean blob of failures and excites the "local cluster" features strongly. We did not test that.
- 86% of the known test wafers are "none", and their logits are small. That pulls the energy AUROC below 0.5.
- Max-softmax compares logits with each other, so it is not affected by the difference in scale between classes. It still separates poorly.

What we suspect but did **not** test: class-weighted focal loss stops pushing a
logit up once a wafer is classified safely, so an easy majority class such as
"none" keeps small logits. Confirming that needs a second training run with plain
cross-entropy.

**Do not flip the sign of the energy score.** It would turn 0.218 into 0.782,
but the choice would come from looking at Donut, and it would be wrong for the
next unknown class.

---

## 4. Bugs, edge cases and traps

**Gaps we found by breaking our own code on purpose**

1. **ECE bins.** Merging the top two bins went unnoticed, because every test case had one-sided errors. A case with opposite errors in neighbouring bins now catches it.
2. **Alignment code that never ran.** Every tensor in this network is already a multiple of 64 bytes, so deleting the padding broke nothing. A test with odd sizes now covers it.

**General traps**

3. **Folding in train mode** uses batch statistics that no longer exist at inference. `fold_model` refuses.
4. **Forgetting `eps`.** A channel with tiny variance then explodes.
5. **NaN passes a careless gate.** `diff >= bound` is false for NaN, so `if diff >= bound: fail` lets it through. We write `if not diff < bound`.
6. **`log(softmax(z))` underflows** to `-inf` for large logits. Use `log_softmax`.
7. **AUROC flattered by "none".** Most of the test set is "none", which is easy to tell from Donut. We also report AUROC against defects only.
8. **Tuning the OOD method on Donut.** Choosing `T` or the score by its Donut result turns the unknown class into a validation class.
9. **Energy detection can simply fail.** It did on the real data (section 3). An unknown that looks like an exaggerated known class gets large logits.
10. **Grad-CAM shows evidence, not cause.** (*Smoke*: for Edge-Loc the heat sat on the clean area beside the defect.) Our last map is only 8x8, so each cell covers 8x8 pixels.
11. **Temperature scaling and energy.** The two temperatures are different settings. Energy uses `T = 1`.

---

## 5. Mock AMD interview Q&A

**Q1. Derive BN folding and say when it is exact.**
`W' = sW`, `b' = s(b - mean) + beta`, with `s = gamma / sqrt(var + eps)`. Exact in real arithmetic in eval mode, when batch norm directly follows the convolution.
*Follow-up: what if there is a ReLU between them?* It cannot be folded, because ReLU is not linear.

**Q2. Your folded network differs by 1e-6 in float32. Is that a bug?**
Check in float64. If the difference falls to about 1e-15, the algebra is right and the rest is rounding. If it stays, it is a bug.
*Follow-up: why does rounding differ at all?* Fewer operations in a different order, and float addition is not associative.

**Q3. Why does folding matter for INT8 quantization?**
It removes a layer that would need its own scale. But folding can spread weight ranges widely between channels, so per-channel weight quantization becomes important.
*Follow-up: why not per-channel for activations?* Every product summed into one output would then have a different scale, so the int32 accumulation breaks.

**Q4. Why energy instead of max-softmax?**
Softmax ignores a shift common to all logits; energy keeps it. Low evidence for every class shows up in energy only.
*Follow-up: did it work for you?* No. AUROC was 0.218, against 0.602 for max-softmax. Donut triggers larger Loc logits than real Loc wafers do.
*Follow-up: then why not flip the sign?* That would be tuning on the unknown class.

**Q5. How did you choose the OOD threshold?**
The 95th percentile of energy on known calibration wafers. No Donut wafer was used, because in production you have no examples of the unknown.
*Follow-up: what happens after INT8 quantization?* Logits shift, so energy shifts, and the threshold must be fitted again on the quantized model.

**Q6. Focal loss or class weights: why both?**
Weights fix imbalance *between classes*. Focusing fixes imbalance between *easy and hard samples*. They solve different problems.
*Follow-up: what is the side effect?* Distorted confidence, which temperature scaling corrects.

**Q7. How do you know the model does not just count failing dies?**
Shuffle the dies, which keeps the count and destroys the pattern. Spatial-class recall must collapse while Random and Near-full survive.
*Follow-up: why do you need the controls?* Without them, a collapse might only mean that shuffled wafers look strange to the model.

**Q8. Count the MACs in your third layer.**
`32 x 32 x 32 x 32 x 9 = 9.44 M`: output channels, height, width, input channels, kernel area. Total for the network: 34.8 M.
*Follow-up: how long is that at the theoretical peak of 134 GFLOP/s?* A MAC is 2 FLOP, so 69.6 MFLOP takes at least about 0.5 ms on one core.

**Q9. Why is the ONNX graph built by hand?**
Five op types and a fixed structure. It gives stable names, does not depend on the torch version, and shares its source with the C++ weights.
*Follow-up: when would you not do this?* For a network with control flow or many op types.

**Q10. What does ECE hide?**
It averages over all wafers, so "none" dominates. A rare class can be badly calibrated with a tiny ECE. It also depends on the number of bins.
*Follow-up: what would you add?* ECE per class, or a proper scoring rule such as NLL or Brier score.
