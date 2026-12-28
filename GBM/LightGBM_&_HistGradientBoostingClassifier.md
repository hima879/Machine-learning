# HistGradientBoostingClassifier and LightGBM

## Contents

1. [What is LightGBM?](#1-what-is-lightgbm)
2. [HistGradientBoostingClassifier](#2-histgradientboostingclassifier-scikit-learn)
3. [HistGB vs LightGBM](#3-histgb-vs-lightgbm)
4. [Histogram Binning](#4-histogram-binning)
5. [Hand-Solved Example](#5-hand-solved-example)
6. [Leaf-Wise Growth](#6-leaf-wise-vs-level-wise-growth)
7. [Missing Values](#7-native-nan-handling)
8. [Key Hyperparameters](#8-key-hyperparameters)
9. [Code](#9-code)
10. [Cheat Sheet](#10-cheat-sheet)

---

## 1. What is LightGBM?

**LightGBM** (Light Gradient Boosting Machine) is a fast Gradient Boosting implementation developed by **Microsoft**. It is designed for speed, low memory use and large datasets.

> **LightGBM** = Gradient Boosting + histogram binning + leaf-wise growth + native NaN and categorical support + GPU and custom loss.

### Why is it fast?

1. **Histogram binning:** groups continuous values into bins (255 by default) instead of scanning every exact value.
2. **Leaf-wise growth:** splits the one leaf that gives the largest loss reduction, rather than every leaf level by level.
3. **Optimized C++:** multi-threaded, memory-efficient and GPU-ready.

---

## 2. HistGradientBoostingClassifier (scikit-learn)

scikit-learn's **histogram-based Gradient Boosting**, inspired by LightGBM. It offers much of LightGBM's speed and convenience inside scikit-learn (`fit`, `predict`, `Pipeline`).

**Core idea**

- Bin continuous features into at most 255 bins (`max_bins`).
- Build a histogram of gradients and hessians for each bin.
- Find splits by scanning **bins** instead of every unique value, often 10–100× faster than standard GB on large data.
- Grow trees **leaf-wise** (best leaf first).
- Handle NaNs and categorical features **natively**.

---

## 3. HistGB vs LightGBM

| Aspect | `HistGradientBoostingClassifier` | LightGBM |
| :--- | :--- | :--- |
| **Origin** | Built into scikit-learn | Standalone library |
| **Core** | Histogram + leaf-wise | Histogram + leaf-wise |
| **Bins** | At most 255 (`max_bins`) | Default 255 (`max_bin`), can be higher |
| **Leaf limit** | `max_leaf_nodes` | `num_leaves` |
| **Native NaN** | ✅ | ✅ |
| **Native categorical** | ✅ `categorical_features` | ✅ `categorical_feature` |
| **Speed** | Fast | Often faster, especially with GPU |
| **Sampling** | Features only (`max_features`) | Rows and features (`bagging_fraction`, `feature_fraction`) |
| **Regularization** | `l2_regularization`, `max_leaf_nodes`, `min_samples_leaf` | `lambda_l1`, `lambda_l2`, `min_gain_to_split` |
| **Custom loss** | ❌ Fixed set | ✅ |
| **GPU** | ❌ | ✅ |
| **Distributed** | ❌ | ✅ (Spark, Dask) |
| **Early stopping** | ✅ | ✅ |
| **Best for** | Drop-in use in scikit-learn pipelines | Large-scale work, Kaggle, custom loss |

> **In one line:** HistGB is a simpler, scikit-learn version of LightGBM. LightGBM adds more tuning options, GPU training and custom objectives.

---

## 4. Histogram Binning

1. Sort the feature values.
2. Group them into at most `max_bins` bins.
3. For each bin, accumulate:
   - $\sum r$: sum of residuals (negative gradients)
   - $\sum h$: sum of hessians, $p(1-p)$
4. Scan only the bin boundaries and score each split (higher is better):

$$\text{Score} = \frac{(\sum r_L)^2}{\sum h_L} + \frac{(\sum r_R)^2}{\sum h_R}$$

With 10,000 unique values, only up to 254 boundaries are checked.

---

## 5. Hand-Solved Example

**Settings:** 4 bins, $\nu = 0.1$, 1 stump, log loss. The bins below are chosen by hand to illustrate the method.

| iq | 90 | 95 | 100 | 105 | 110 |
| :--- | :-: | :-: | :-: | :-: | :-: |
| **pass** | 0 | 0 | 0 | 1 | 1 |

### Step 1: Base values

- $p_0 = \text{mean}(y) = 2/5 = 0.40$
- $F_0 = \ln(0.4/0.6) \approx -0.405$
- Residual $r = y - p_0$: $-0.40$ for $y=0$, $+0.60$ for $y=1$
- Hessian $h = p_0(1-p_0) = 0.24$

### Step 2: Bucket table

| Bucket | iq | Count | $\sum r$ | $\sum h$ |
| :-: | :--- | :-: | :-: | :-: |
| B1 | 90 | 1 | −0.40 | 0.24 |
| B2 | 95 | 1 | −0.40 | 0.24 |
| B3 | 100 | 1 | −0.40 | 0.24 |
| B4 | 105, 110 | 2 | +1.20 | 0.48 |

### Step 3: Pick the best split

| Split | Left ($\sum r$, $\sum h$) | Right ($\sum r$, $\sum h$) | Score |
| :--- | :-: | :-: | :-: |
| B1 \| B2 B3 B4 | −0.40, 0.24 | +0.40, 0.96 | 0.67 + 0.17 = 0.83 |
| B1 B2 \| B3 B4 | −0.80, 0.48 | +0.80, 0.72 | 1.33 + 0.89 = 2.22 |
| **B1 B2 B3 \| B4** (`iq <= 102.5`) | −1.20, 0.72 | +1.20, 0.48 | 2.00 + 3.00 = **5.00** ✅ |

### Step 4: Leaf values

$$\text{Leaf} = \frac{\sum r}{\sum h}$$

- Left: $-1.20 / 0.72 \approx -1.67$
- Right: $+1.20 / 0.48 = +2.50$

### Step 5: Update

$$F_1 = F_0 + \nu \times \text{Leaf}, \qquad p_1 = \sigma(F_1)$$

| iq | y | $F_1$ | $p_1$ | Movement |
| :--- | :-: | :-: | :-: | :--- |
| 90, 95, 100 | 0 | −0.405 − 0.167 = −0.57 | 0.36 | ↓ toward 0 |
| 105, 110 | 1 | −0.405 + 0.250 = −0.16 | 0.46 | ↑ toward 1 |

> **Takeaway:** the boosting math is the same as standard GB. Binning only makes the split search faster.

---

## 6. Leaf-Wise vs Level-Wise Growth

| Level-wise (standard GB) | Leaf-wise (HistGB, LightGBM) |
| :--- | :--- |
| Splits all leaves at one depth before going deeper | Splits only the current leaf with the highest gain |
| Balanced trees | Can reduce loss faster, but overfits if the leaf limit is too high |

---

## 7. Native NaN Handling

Missing values are kept in their **own separate bin**. At each split candidate, the algorithm tries sending them **left** and **right**, and keeps the direction with the higher gain. No `fillna()` or `SimpleImputer` is needed.

---

## 8. Key Hyperparameters

| Role | HistGB | LightGBM |
| :--- | :--- | :--- |
| Boosting rounds | `max_iter` | `n_estimators` |
| Learning rate | `learning_rate` | `learning_rate` |
| Max leaves | `max_leaf_nodes` (31) | `num_leaves` (31) |
| Depth cap | `max_depth` | `max_depth` |
| Min samples per leaf | `min_samples_leaf` (20) | `min_child_samples` (20) |
| L2 regularization | `l2_regularization` | `lambda_l2` |
| Histogram bins | `max_bins` (255) | `max_bin` (255) |
| Early stopping | `early_stopping` (`'auto'`: on above 10,000 samples) | `early_stopping_round` or the `early_stopping()` callback, with a validation set |

Defaults are shown in brackets.

> ⚠️ **Tiny-data pitfall:** the default `min_samples_leaf=20` blocks all splits on a 5-row dataset, so the model stays at the base probability (0.4 here). Set `min_samples_leaf=1` and `early_stopping=False` for toy data.

---

## 9. Code

### Basic fit

```python
from sklearn.ensemble import HistGradientBoostingClassifier

model = HistGradientBoostingClassifier(
    max_iter=100,
    learning_rate=0.1,
    max_leaf_nodes=15,
    min_samples_leaf=20,   # use 1 only for tiny toy data
    early_stopping=True
)
model.fit(X_train, y_train)
probs = model.predict_proba(X_test)[:, 1]
```

### Match the hand-solved example

```python
model = HistGradientBoostingClassifier(
    max_iter=1, learning_rate=0.1,
    max_leaf_nodes=2, min_samples_leaf=1,
    early_stopping=False, random_state=42
)
model.fit(X, y)
print(model.predict_proba(X)[:, 1].round(2))
# Expected: [0.36 0.36 0.36 0.46 0.46]
```

### Inspect learned bins (private attribute)

```python
for i, col in enumerate(feature_names):
    edges = model._bin_mapper.bin_thresholds_[i]
    print(col, len(edges), np.round(edges, 2))
```

### Inspect tree structure (private attribute)

```python
tree0 = model._predictors[0][0]
print("Trees:", len(model._predictors))
print("Nodes in first tree:", len(tree0.nodes))
```

---

## 10. Cheat Sheet

- **LightGBM:** Microsoft's fast GB library, with GPU and custom loss.
- **HistGB:** scikit-learn's LightGBM-inspired GB.
- **Boosting math:** base log-odds → residual $y-p$ → leaf $\frac{\sum r}{\sum h}$ → $F = F + \nu \times \text{Leaf}$ → sigmoid.
- **Histogram binning:** split search scans bins only.
- **Leaf-wise growth:** split the highest-gain leaf next, and watch the leaf limit.
- **Native NaN:** missing-value routing is learned in training.
- **Tiny data:** `min_samples_leaf=1`, `early_stopping=False`.
- **Use HistGB** for a fast baseline inside scikit-learn.
- **Use LightGBM** for large data, sampling controls, custom loss or GPU.
