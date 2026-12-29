# Probability Calibration

> Calibration makes predicted probabilities match real-world frequencies: when the model says 70%, about 70% of those cases should be positive.

## Contents

1. [What is Calibration?](#1-what-is-calibration)
2. [Why Check Boosting Models?](#2-why-check-boosting-models)
3. [Calibration Curve](#3-calibration-curve)
4. [Brier Score](#4-brier-score)
5. [Calibration Methods](#5-calibration-methods)
6. [CalibratedClassifierCV](#6-calibratedclassifiercv)
7. [Workflow](#7-standard-workflow)
8. [Hand-Solved Example](#8-hand-solved-example)
9. [Full Code](#9-full-code)
10. [Key Takeaways](#10-key-takeaways)
11. [Common Pitfalls](#11-common-pitfalls)

---

## 1. What is Calibration?

A classifier is **well-calibrated** if its predicted probabilities match the observed frequencies.

| Model says | Well-calibrated | Overconfident | Underconfident |
| :-: | :-: | :-: | :-: |
| 0.9 | ~90% positive | 65% positive | 99% positive |
| 0.1 | ~10% positive | 30% positive | 1% positive |

- **Overconfident:** probabilities are too close to 0 or 1.
- **Underconfident:** probabilities are too close to 0.5.

---

## 2. Why Check Boosting Models?

- Boosted models (`GradientBoostingClassifier`, `HistGradientBoostingClassifier`, XGBoost, LightGBM) can give **good ranking (AUC)** but **unreliable probabilities**, especially when they overfit.
- Random Forests often show the opposite problem to overconfidence: averaging trees pulls probabilities away from 0 and 1.
- The fix is **post-training calibration** on data the model was not trained on.

> **Rule:** if you only need ranking or AUC, calibration is not required. If you need **trustworthy probabilities** (risk scores, medical, finance, cost-based thresholds), check calibration and correct it if needed.

---

## 3. Calibration Curve

Also called a **reliability diagram**.

1. Bin the predicted probabilities (for example 0–0.1, 0.1–0.2).
2. For each bin, plot the **mean predicted probability** (x) against the **fraction of positives** (y).
3. Compare with the diagonal $y = x$.

| Position of curve | Meaning |
| :--- | :--- |
| On the diagonal | Well-calibrated |
| Above the diagonal | Predictions are too low |
| Below the diagonal | Predictions are too high |

An overconfident model is typically above the diagonal at low probabilities and below it at high ones. An underconfident model does the reverse.

```python
from sklearn.calibration import calibration_curve

prob_true, prob_pred = calibration_curve(
    y_val, probs, n_bins=10, strategy="quantile"
)
```

---

## 4. Brier Score

$$\text{Brier} = \frac{1}{N} \sum_{i=1}^{N} (y_i - p_i)^2$$

- Mean squared error between the label (0/1) and the predicted probability.
- Ranges from 0 (perfect) to 1 (worst). **Lower is better.**
- Reflects both calibration and sharpness.
- Good calibration usually lowers it, while AUC changes little.

```python
from sklearn.metrics import brier_score_loss

brier_score_loss(y_val, probs)
```

---

## 5. Calibration Methods

### Sigmoid (Platt)

Fits a logistic function to the model's scores $s$:

$$p_{\text{cal}} = \frac{1}{1 + e^{-(a s + b)}}$$

### Isotonic

Fits a non-decreasing step function using **PAVA** (Pool Adjacent Violators Algorithm).

### Comparison

| Aspect | Sigmoid (Platt) | Isotonic |
| :--- | :--- | :--- |
| **Type** | Parametric (2 parameters) | Non-parametric |
| **Data needed** | Works on small data | Large (over ~1000) |
| **Shape** | Sigmoid only | Any non-decreasing shape |
| **Overfit risk** | Low | Higher on small data |
| **Ranking** | Preserved (when $a > 0$) | Order kept, but creates ties |

---

## 6. CalibratedClassifierCV

### Option 1: cross-validation on the training data

```python
from sklearn.calibration import CalibratedClassifierCV

cal = CalibratedClassifierCV(estimator=model, method="sigmoid", cv=5)
cal.fit(X_train, y_train)
probs = cal.predict_proba(X_test)[:, 1]
```

### Option 2: calibrate an already trained model

```python
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator

base.fit(X_train, y_train)

cal = CalibratedClassifierCV(FrozenEstimator(base), method="sigmoid")
cal.fit(X_val, y_val)          # held-out data only
probs = cal.predict_proba(X_test)[:, 1]
```

> ⚠️ Older tutorials use `cv="prefit"`. It was deprecated in scikit-learn 1.6 and raises an error in current versions. Use `FrozenEstimator` instead.

---

## 7. Standard Workflow

1. Train the base model on `X_train`.
2. Get its probabilities on `X_val`.
3. Plot the calibration curve and compute the Brier score.
4. Fit a calibrator on `X_val`.
5. Compare before and after on `X_test`.

---

## 8. Hand-Solved Example

| Row | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| **Raw p** | 0.15 | 0.20 | 0.30 | 0.40 | 0.60 | 0.70 | 0.80 | 0.90 |
| **y** | 0 | 0 | 0 | 1 | 0 | 1 | 0 | 1 |

### Raw Brier score

$$\text{Brier} = \frac{1.6125}{8} \approx 0.202$$

### Calibration curve (2 bins)

| Bin | Mean predicted | Actual rate | Verdict |
| :--- | :-: | :-: | :--- |
| Low (0–0.5) | 0.26 | 0.25 | Close |
| High (0.5–1) | 0.75 | 0.50 | Overconfident |

### Sigmoid (Platt)

Fitted with scikit-learn's method: $a \approx 2.49$, $b \approx -1.76$.

| s | 0.15 | 0.20 | 0.30 | 0.40 | 0.60 | 0.70 | 0.80 | 0.90 |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| $p_{\text{cal}}$ | 0.20 | 0.22 | 0.27 | 0.32 | 0.43 | 0.50 | 0.56 | 0.62 |

The high-bin mean falls from 0.75 to about 0.53 (actual 0.50), and Brier improves to **0.191**.

### Isotonic (PAVA)

Start with $y$ sorted by score:

| Step | Values |
| :--- | :--- |
| Start | `0, 0, 0, 1, 0, 1, 0, 1` |
| Pool rows 4–5 | `0, 0, 0, 0.5, 0.5, 1, 0, 1` |
| Pool rows 6–7 | `0, 0, 0, 0.5, 0.5, 0.5, 0.5, 1` |

The sequence is now non-decreasing, so PAVA stops.

| s | $p_{\text{iso}}$ |
| :--- | :-: |
| 0.15–0.30 | 0.0 |
| 0.40–0.80 | 0.5 |
| 0.90 | 1.0 |

Brier = **0.125**.

### Comparison

| Method | Brier | Note |
| :--- | :-: | :--- |
| Raw | 0.202 | Overconfident in the high bin |
| Sigmoid | 0.191 | Smooth, safer on small data |
| Isotonic | 0.125 | Likely overfitted to 8 points |

> Both calibrators are fitted and scored on the same 8 rows, so these scores only illustrate the mechanics. Judge real models on separate test data.

---

## 9. Full Code

Requires scikit-learn 1.6 or later.

```python
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.frozen import FrozenEstimator
from sklearn.metrics import brier_score_loss, roc_auc_score

# 1. Imbalanced dataset
X, y = make_classification(
    n_samples=2000, n_features=10, n_informative=4, n_redundant=2,
    weights=[0.85, 0.15], flip_y=0.05, random_state=42
)
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.4, stratify=y, random_state=42
)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=42
)

# 2. Base model
base = HistGradientBoostingClassifier(
    max_iter=100, learning_rate=0.1, max_leaf_nodes=15,
    min_samples_leaf=20, early_stopping=True, random_state=42
)
base.fit(X_train, y_train)
results = {"Raw": base.predict_proba(X_test)[:, 1]}

# 3. Calibrate on the validation set
for name, method in [("Sigmoid", "sigmoid"), ("Isotonic", "isotonic")]:
    cal = CalibratedClassifierCV(FrozenEstimator(base), method=method)
    cal.fit(X_val, y_val)
    results[name] = cal.predict_proba(X_test)[:, 1]

# 4. Compare on the test set
summary = pd.DataFrame({
    "Method": list(results),
    "Brier": [brier_score_loss(y_test, p) for p in results.values()],
    "AUC": [roc_auc_score(y_test, p) for p in results.values()],
}).round(4)
print(summary)

# 5. Calibration curves
plt.figure(figsize=(7, 6))
for name, probs in results.items():
    prob_true, prob_pred = calibration_curve(
        y_test, probs, n_bins=10, strategy="quantile"
    )
    plt.plot(prob_pred, prob_true, marker="o", label=name)
plt.plot([0, 1], [0, 1], "k--", label="Perfect")
plt.xlabel("Mean predicted probability")
plt.ylabel("Fraction of positives")
plt.title("Calibration Curve: Raw vs Sigmoid vs Isotonic")
plt.legend()
plt.grid(alpha=0.3)
plt.show()
```

---

## 10. Key Takeaways

1. **Calibration:** predicted probabilities match actual frequencies.
2. **Calibration curve:** closer to the diagonal is better.
3. **Brier score:** $\text{mean}((y - p)^2)$, lower is better.
4. **Sigmoid:** smooth, suited to small data.
5. **Isotonic:** flexible, needs more data.
6. **`CalibratedClassifierCV`:** use `cv=5` on training data, or `FrozenEstimator` with held-out data.
7. **AUC** changes little. The main gain is in probability quality.
8. **Calibrate when probabilities matter.**

---

## 11. Common Pitfalls

- ❌ Calibrating on the data the model was trained on (leakage).
- ❌ Using isotonic on small calibration sets (under ~1000).
- ❌ Passing a trained model without `FrozenEstimator`, which makes scikit-learn refit copies of it on the calibration data.
- ❌ Judging calibration by accuracy alone. Use Brier score and the curve.
- ❌ Not stratifying the splits when classes are imbalanced.
