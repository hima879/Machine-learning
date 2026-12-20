# Descriptive Statistics: Shape & Spread
**Date covered:** Sun 20 Dec 2026 (catch-up for Dec 10 block)  
**Code file:** `math/01_descriptive_stats_shape.py`

---

## Learning Outcomes
- Explain skewness (tail direction) and kurtosis (tail weight)
- Compute IQR step-by-step and apply outlier fences
- Compute CV and compare variability across different scales
- Know when to report **median + IQR** vs. **mean + SD**
- Verify hand calculations with NumPy/SciPy

---

## 1. Intro
Mean and SD tell you *center* and *spread*, but hide **shape**. When data is skewed or has outliers, mean + SD mislead. These four metrics fix that:
- **Skewness:** which side has the tail (asymmetry)
- **Kurtosis:** how fat the tails are (outlier risk)
- **IQR:** spread of the middle 50% (outlier-proof)
- **CV:** spread relative to the mean (compare different scales)

---

## 2. Formulas & Short Notes

### Skewness (3rd standardized moment)
- Formula: `Skew = E[(X - μ)³] / σ³`
- `+` = right tail (mean > median), `-` = left tail (mean < median), `0` = symmetric
- `|skew| > 1` = heavily skewed

### Kurtosis (4th standardized moment)
- Formula: `Kurt = E[(X - μ)⁴] / σ⁴`
- **Excess kurtosis** = kurtosis − 3 → Normal has excess = 0
- `> 0` = fat tails (leptokurtic), `< 0` = thin tails (platykurtic)

### IQR (Interquartile Range)
- Formula: `IQR = Q3 − Q1` (middle 50% spread)
- Outlier fences: `[Q1 − 1.5·IQR, Q3 + 1.5·IQR]`
- **Robust to outliers** → pair with median

### CV (Coefficient of Variation)
- Formula: `CV = SD / mean`
- Unitless → compares spread across different scales (cm vs kg, stock A vs B)

**Golden Rule:** Outliers or skew → report **median + IQR**. Symmetric & clean → **mean + SD**.

---

## 3. Shape Diagrams

```text
Symmetric (skew = 0)
        _.-""""-._
      .'          '.
     /              \
----'----------------'----
       Mean = Median

Right-skewed / Positive (skew > 0) — tail points right
  _
 / \___
/      \____
             \______
Mean > Median  (tail pulls mean right)

Left-skewed / Negative (skew < 0) — tail points left
             _
         ___/ \
    ____/      \
______/
Mean < Median  (tail pulls mean left)

Thin tails (excess < 0)       Fat tails (excess > 0)
     /\                              /\
    /  \                        _.-'  '-._
___/    \___                  _/          \___
(outliers rare)               (outliers common)
```

---

## 4. Hands-On Solving (by hand)

**Dataset (n = 8):** `[2, 4, 4, 4, 5, 5, 7, 9]`

### Step 1 — Mean
- `μ = (2 + 4 + 4 + 4 + 5 + 5 + 7 + 9) / 8 = 40 / 8 = 5`

### Step 2 — Deviations, Squares & Cubes

| x | x − μ | (x − μ)² | (x − μ)³ |
| :---: | :---: | :---: | :---: |
| 2 | −3 | 9 | −27 |
| 4 | −1 | 1 | −1 |
| 4 | −1 | 1 | −1 |
| 4 | −1 | 1 | −1 |
| 5 | 0 | 0 | 0 |
| 5 | 0 | 0 | 0 |
| 7 | +2 | 4 | +8 |
| 9 | +4 | 16 | +64 |
| **Σ** | **0** | **32** | **42** |

### Step 3 — Variance & Standard Deviation (SD)
- Population variance: `σ² = 32 / 8 = 4` → `σ = √4 = 2`
- Sample variance: `s² = 32 / (8 − 1) = 32 / 7 ≈ 4.571` → `s = √4.571 ≈ 2.138`

### Step 4 — Skewness
- Sum of cubed deviations: `Σ(x − μ)³ = (−27) + (−1) + (−1) + (−1) + 0 + 0 + 8 + 64 = 42`
- `Skew = (Σ(x − μ)³ / n) / σ³`
- `Skew = (42 / 8) / 2³ = 5.25 / 8 ≈ +0.656 ≈ +0.66`
- **Result:** Positively skewed (right-skewed), confirmed because `mean (5) > median (4.5)` ✅

### Step 5 — IQR & Outlier Fences Step-by-Step
1. Sorted data: `2, 4, 4, 4, 5, 5, 7, 9`
2. Median `Q2` = average of 4th & 5th values = `(4 + 5) / 2 = 4.5`
3. Split into halves:
   - Lower half: `[2, 4, 4, 4]`
   - Upper half: `[5, 5, 7, 9]`
4. `Q1` = median of lower half = `(4 + 4) / 2 = 4`
5. `Q3` = median of upper half = `(5 + 7) / 2 = 6`
6. **`IQR = Q3 − Q1 = 6 − 4 = 2`**
7. Outlier fences:
   - Lower fence = `Q1 − 1.5 × IQR = 4 − 1.5(2) = 4 − 3 = 1`
   - Upper fence = `Q3 + 1.5 × IQR = 6 + 1.5(2) = 6 + 3 = 9`
   - Range: `[1, 9]`
8. Check: `min (2) ≥ 1` and `max (9) ≤ 9` → **No outliers** (9 sits right on the upper fence)

### Step 6 — Coefficient of Variation (CV) Step-by-Step
- Using **population** (`ddof=0`, describing the full 8-item dataset):
  - `μ = 5`, `σ = 2`
  - **`CV = σ / μ = 2 / 5 = 0.40 (40%)`**
- Using **sample** (`ddof=1`, if treated as a sample):
  - `x̄ = 5`, `s ≈ 2.138`
  - `CV = s / x̄ = 2.138 / 5 ≈ 0.428 (42.8%)`

---

## 5. Code Verification (outputs)
- `mean = 5.0`
- `pop sd = 2.0`, `sample sd ≈ 2.14`
- `Q1 = 4.0, Q2 = 4.5, Q3 = 6.0, IQR = 2.0`
- `CV (pop) = 0.40`
- `skew ≈ +0.66`
- Lognormal simulation: `skew ≈ +6`, high excess kurtosis (fat tail), large IQR/CV
- Normal simulation: `skew ≈ 0`, excess kurtosis ≈ 0

---

## 6. Common Bugs
- Forgetting `ddof=1` for sample variance → biased SD
- Mental arithmetic slip on `Σ(x−μ)³` (watch the sum: `−27 − 3 + 8 + 64 = 42`)
- Using mean + SD on skewed data → misleading summary
- Typo in code: `rng.norma1` instead of `rng.normal`

Mental arithmetic slip on Σ(x−μ)³ (watch the sum: −27−3+8+64 = 42)
Using mean + SD on skewed data → misleading summary
Typo in code: rng.norma1 instead of rng.normal
