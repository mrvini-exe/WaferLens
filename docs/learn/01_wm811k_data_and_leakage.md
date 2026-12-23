# 01: WM-811K Data and Leakage

## 1. First-principles concepts and exact math

### 1.1 The dataset

A wafer map is a small 2-D grid with one cell per die: `0` no die, `1` pass,
`2` fail. The class describes the *spatial pattern* of the failures.

Published counts (our own numbers will come from `artifacts/reports/data_report.json`):

| Class | Wafers | | Class | Wafers |
|---|---|---|---|---|
| none | 147,431 | | Loc | 3,593 |
| Edge-Ring | 9,680 | | Scratch | 1,193 |
| Edge-Loc | 5,189 | | Random | 866 |
| Center | 4,294 | | **Donut (held out)** | 555 |
| | | | Near-full | 149 |

That is 172,950 labelled wafers out of 811,457. A model that always answers
"none" is right on 147,431 of the 172,395 known-class wafers, or 85.5%. Plain
accuracy is therefore close to useless here, and we select models on **macro-F1**:

```
F1_c = 2 TP_c / (2 TP_c + FP_c + FN_c)      macro-F1 = mean over classes of F1_c
```

The "none" model scores F1 = 0.92 on one class and 0 on the other seven, so its macro-F1 is about 0.12.

### 1.2 Leakage

Leakage means information from the test set reaches training, so the test score
stops predicting performance on new wafers.

```
 lot 17:  w1 w2 w3 w4 ... w25     one lot = up to 25 wafers through the same tools

 random split:   train ◄── w1 w3 w4      test ◄── w2      w2 looks like w1: leaked
 lot split:      train ◄── all of lot 17, or none of it
```

Wafers in one lot are not independent samples. If the correlation between two
wafers of a lot is `rho` and a lot has `m` wafers, then `n` wafers carry the
information of only

```
n_eff = n / (1 + (m - 1) * rho)
```

For `m = 25` and `rho = 0.5`, that is `n / 13`. A random split hides this and
also makes confidence intervals far too narrow.

We close three separate routes:

| Route | Defence |
|---|---|
| Same process history | Split by `lotName` |
| Identical network inputs in different lots | Hash the 64x64 map and deduplicate *before* splitting |
| Lot-mates of the open-set class | Send every lot with a Donut to the test side |

### 1.3 Nearest-neighbour resizing

For output index `i`, target size `N = 64` and source length `n`, sample at the pixel centre:

```
src(i) = floor((i + 0.5) * n / N) = floor((2i + 1) * n / 2N)     exact in integers

n = 5, N = 8:   i   0 1 2 3 4 5 6 7
                src 0 0 1 2 2 3 4 4
```

**Why bilinear is wrong.** The values are categories, not intensities. Averaging
"no die" (0) with "fail" (2) gives 1, which means "pass". The resize would
invent healthy dies all along the wafer edge, exactly where Edge-Ring lives.

### 1.4 Categorical encoding

```
x[c, i, j] = 1 if map[i, j] == c else 0          shape (3, 64, 64), sums to 1 over c
```

Feeding the raw values 0/1/2 as one channel would tell the network that "fail"
is twice "pass" and that "pass" lies between the other two. Neither is true.

### 1.5 Greedy balanced grouping

Let `s_lc` be lot `l`'s share of class `c`, and `g_kc` the gap between split
`k`'s current share of `c` and its target. Put lot `l` in the split with the smallest

```
cost(k) = sum_c [ (g_kc + s_lc)^2 - g_kc^2 ]
```

Working in *shares* rather than counts makes 10 of 149 Near-full wafers matter
as much as 9,900 of 147,431 "none" wafers.

---

## 2. How we implemented it

| Step | Code |
|---|---|
| Load, unwrap labels, validate | `load_lswmd`, `normalize_frame`, `flatten_label` in [`loader.py`](../../python/src/waferlens/data/loader.py) |
| Deduplicate | `hash_wafer_map`, `deduplicate` in [`dedup.py`](../../python/src/waferlens/data/dedup.py) |
| Split and guard | `split_by_lot`, `assert_no_leakage` in [`splits.py`](../../python/src/waferlens/data/splits.py) |
| Resize and encode | `nearest_indices`, `resize_nearest`, `encode_batch` in [`encode.py`](../../python/src/waferlens/data/encode.py) |
| Augment | `random_dihedral`, `rotate_nearest` in [`augment.py`](../../python/src/waferlens/data/augment.py) |
| Batch | `WaferArrays`, `iterate_batches` in [`dataset.py`](../../python/src/waferlens/data/dataset.py) |
| Synthetic wafers | `make_synthetic_lswmd` in [`synthetic.py`](../../python/src/waferlens/data/synthetic.py) |

**Choices and rejected alternatives**

- **Our own splitter, not scikit-learn's `StratifiedGroupKFold`.** It makes equal
  folds and cannot force the Donut lots to one side or hit a 65/10/10/15 ratio.
- **Four splits** (ADR-006). `val` picks the checkpoint; `calib` sets temperature and thresholds.
- **The guard runs in production code**, not only in tests, because real data can break
  assumptions that synthetic data meets.
- **Rotation is safe here** because pattern classes do not depend on angle. It would be
  wrong for a dataset with a class such as "left edge".
- **uint8 storage** (ADR-007): 4 KiB per wafer rather than 48 KiB one-hot.

---

## 3. Bugs, edge cases and traps

**Bugs we hit while building this**

1. **A seed that did nothing.** The first splitter shuffled lots and then sorted them by
   size. Sizes had no ties, so the sort undid the shuffle and every seed gave the same
   split. `test_seed_changes_the_assignment` caught it. The sort key now has random jitter.
2. **Python 2 pickles.** pandas 3 no longer retries with latin-1, so pickled Python 2
   array bytes above 127 raise `UnicodeDecodeError`. The loader now retries.
3. **Old module paths.** The pickle refers to `pandas.indexes`, which has moved.
4. **A Donut lot that escaped.** We marked Donut lots *after* deduplication. A lot whose only
   Donut wafer was a duplicate lost its mark and could go to training. The guard missed it
   because it read the same reduced table. `deduplicate` now records the mark first.
5. **Different maps, same input.** Two 200x200 maps that differ only in skipped dies are identical
   at 64x64. Hashing the native map let that pair cross splits. We now hash the resized map.
6. **An old checkpoint on a new split.** Rerunning `prepare` with a new seed and skipping training
   would have tested the model on its own training wafers. Fingerprints now block it (ADR-016).

**General traps**

7. **Deduplicating after the split** leaves the same map on both sides.
8. **Hashing bytes without the shape.** A 3x4 and a 4x3 map of ones have equal bytes.
9. **Forgetting the half pixel.** `floor(i * n / N)` shifts the image towards the top left,
   and then flipping and resizing no longer commute.
10. **Thin defects vanish.** At `n = 200`, only 64 of 200 rows are sampled (32%), so a
   one-die-thick horizontal scratch usually disappears. Taking the maximum over each cell
   would keep it but exaggerate the failure density. We keep nearest and watch Scratch recall.
11. **Aspect ratio.** We stretch to a square. Dies are often not square, so the stored grid is
   rectangular while the wafer is round, and stretching mostly restores the circle.
12. **The original map size leaks through resizing.** Upscaled small maps show visible blocks. If
   a class is common for one product, a model can learn the product. The shortcut audit in guide 02 tests this.
13. **`trianTestLabel`** (the typo is in the data) is the publisher's own split. We do not use it.

---

## 4. Mock AMD interview Q&A

**Q1. Why not a random 80/20 split?**
Wafers in a lot share process history, so a random split puts near-copies on both sides. The test score then measures memory. Split by lot.
*Follow-up: how would you show the leak exists?* Train the same model with both splits. The gap in macro-F1 is the optimism.

**Q2. You hold out Donut. Why move whole lots?**
If Donut's lot-mates are in training, the model has seen that lot's process signature. The class is then not fully unknown, and the open-set result is optimistic.
*Follow-up: what does it cost?* The test split is no longer a random sample of lots, so we report how many were forced.

**Q3. Why is bilinear interpolation wrong for wafer maps?**
Categories have no arithmetic. Halfway between "no die" and "fail" is not "pass".
*Follow-up: could you interpolate the one-hot channels instead?* Yes. The values become area fractions, which is meaningful, but inputs are no longer binary.

**Q4. Accuracy is 95%. Is the model good?**
Unknown. Always answering "none" gets 85.5%. Ask for per-class recall and macro-F1.
*Follow-up: when is macro-F1 misleading?* When a class is tiny. With about 22 Near-full test wafers, one mistake moves its recall by over 4 points.

**Q5. Two identical maps have different labels. What do you do?**
Drop both. One is wrong and we cannot tell which. Keeping the first would pick a label at random.
*Follow-up: what if that affects 10% of the data?* Then it is a labelling problem. Relabel, or model the noise.

**Q6. How do you guarantee the C++ preprocessing matches Python?**
Compute the resize index in integers. No float rounding means no disagreement.
*Follow-up: where would the float version break?* When `(i + 0.5) * n / N` is a whole number, a tiny rounding error moves `floor` to the neighbour.

**Q7. How do you know your leakage check works?**
It has tests that feed it deliberately broken splits and expect an error. A guard that has never failed is unproven.
*Follow-up: what does it not catch?* Near-duplicates, such as maps that differ in one die, and correlation between lots made on the same tool.

**Q8. Which augmentations are valid for wafer maps?**
The 8 rotations and flips of a square are lossless. Small nearest-neighbour rotations are close to it. Random crops are not valid: cropping the edge can turn Edge-Ring into "none".
*Follow-up: what about colour jitter or noise?* Colour jitter has no meaning for categories. Randomly flipping a few dies is a valid noise model.
