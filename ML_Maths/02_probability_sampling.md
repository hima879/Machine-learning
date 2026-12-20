
---

### File 2: `math/02_probability_sampling.md`

```markdown
# Probability & Sampling: Conditional, Independence, CLT, CI
**Date covered:** Sun 20 Dec 2026 (catch-up for Dec 15 block)
**Code file:** `math/02_probability_sampling.py`

---

## Learning Outcomes
- Apply conditional probability `P(A|B)` and test independence
- Explain what CLT says and why sample means turn Normal
- Compute standard error and a 95% confidence interval
- Explain what "95%" does and does not mean
- Verify exact probabilities against simulation

---

## 1. Intro
Probability counts how often events happen *given conditions*. Sampling is averaging random data: no matter how weird the population, sample means form a bell curve (**CLT**), and **confidence intervals** express uncertainty around the mean.

---

## 2. Formulas & Short Notes

### Conditional Probability
- **`P(A|B) = P(A and B) / P(B)`**
- Multiplication rule: `P(A and B) = P(A|B) × P(B)`

### Independence
- **`P(A and B) = P(A) × P(B)`**
- Equivalently: `P(A|B) = P(A)` (knowing B tells you nothing about A)

### Central Limit Theorem (CLT)
- Take samples of size `n`, compute their mean `x̄`
- As `n` grows, distribution of `x̄` approaches **Normal(μ, σ²/n)** regardless of original distribution
- Spread shrinks as `1/√n`

### Standard Error & 95% CI
- **`SE = σ / √n`** (use sample `s` in practice)
- **`95% CI = x̄ ± 1.96 × SE`**
- Meaning: if we repeated sampling many times, ~95% of intervals built this way would contain true μ
- Does **NOT** mean "95% probability μ is in this specific interval"

---

## 3. Hands-On Solving (Two Dice)

**Total outcomes:** 6 × 6 = 36

### Q1: `P(sum = 8)`
- Sum = 8 pairs: `(2,6), (3,5), (4,4), (5,3), (6,2)` → 5 pairs
- **`P(sum = 8) = 5/36 ≈ 0.1389`**

### Q2: `P(sum = 8 | first die is even)`
- Condition B: first die even ∈ {2,4,6} → 3 × 6 = 18 outcomes
- Sum 8 AND first even: `(2,6), (4,4), (6,2)` → 3 pairs
- **`P(sum=8 | first even) = 3/18 = 1/6 ≈ 0.1667`**

### Q3: Independence Check
- `P(sum=8) = 5/36 ≈ 0.139`
- `P(sum=8 | first even) = 1/6 = 6/36 ≈ 0.167`
- `5/36 ≠ 6/36` → **NOT independent** (knowing first die is even slightly raises chance of sum=8)

### Q4: CLT + 95% CI (Exponential Population)
- Population: exponential(scale=1), `μ ≈ 1.0`, `σ ≈ 1.0` (very skewed)
- For `n = 5`: `SE = 1/√5 ≈ 0.447` → CI width ≈ ±0.876
- For `n = 50`: `SE = 1/√50 ≈ 0.141` → CI width ≈ ±0.277
- SE shrinks by `√(50/5) = √10 ≈ 3.16` when n goes 5 → 50
- Sample means at n=50 look bell-shaped despite skewed population

---

## 4. Code Verification (outputs)

- `P(sum=8)` sim ≈ **0.1389** (exact 5/36)
- `P(sum=8 | first even)` sim ≈ **0.1667** (exact 3/18)
- Population: exponential, mean ≈ 1.0, sd ≈ 1.0
- Sample means n=5 → lumpy, moderately spread
- Sample means n=50 → clean bell curve, narrower (SE shrinks by √10)

---

## 5. What the CLT Plots Show
- Left: exponential population — smashed left, long right tail (not a bell)
- Middle (n=5): sample means start normalising, still lopsided
- Right (n=50): clean bell curve, narrower spread

**Takeaway:** *No matter how weird the population, the average of a big enough sample turns into a bell curve, and its wobble shrinks as `1/√n`.*

---

## 6. Common Bugs
- Confusing `P(A|B)` with `P(B|A)` — order matters!
- Thinking 95% CI means "95% chance μ is inside" — it's about long-run coverage
- Forgetting to divide by `√n` (using SD instead of SE)
- Using `replace=True` when sampling from a finite population without replacement
- Typo: `rng.norma1` (number 1) instead of `rng.normal` (letter l)
