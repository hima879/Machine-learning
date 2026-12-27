# Gradient Boosting: Regression and Classification

## Contents

1. [Core Intuition](#1-core-intuition)
2. [General Algorithm](#2-general-algorithm-friedman)
3. [Regression](#3-regression)
4. [Classification](#4-classification)
5. [Key Hyperparameters](#5-key-hyperparameters)
6. [Code](#6-code)
7. [One-Line Takeaway](#7-one-line-takeaway)

---

## 1. Core Intuition

**Gradient Boosting** is a sequential ensemble method. It builds weak learners (usually shallow decision trees) one at a time. Each new tree is fitted to the **errors (pseudo-residuals)** of the current ensemble, and is added slowly using a **learning rate** $\nu$.

**Additive model**

$$F_M(x) = f_0(x) + \nu \sum_{m=1}^{M} h_m(x)$$

**Function-space gradient descent:** instead of updating parameters, we update the function $F(x)$ in the direction of the negative gradient of the loss $L(y, F(x))$.

**Why shallow trees?** A single high-complexity model suffers from **Runge's phenomenon** (wild edge oscillations, overfitting). Many shallow trees correct residuals gradually without oscillating.

---

## 2. General Algorithm (Friedman)

**Input:** training set $\{(x_i, y_i)\}_{i=1}^{N}$, differentiable loss $L(y, F(x))$, number of iterations $M$.

### Step 1: Initialize the base model

$$f_0(x) = \arg\min_\gamma \sum_{i=1}^{N} L(y_i, \gamma)$$

### Step 2: For $m = 1, \dots, M$

**(a) Compute pseudo-residuals**

$$r_{im} = -\left[\frac{\partial L(y_i, f(x_i))}{\partial f(x_i)}\right]_{f = f_{m-1}}$$

**(b) Fit a regression tree** to the targets $r_{im}$, giving leaf regions $R_{jm}$, $j = 1, \dots, J_m$.

**(c) Compute the optimal value of each leaf**

$$\gamma_{jm} = \arg\min_\gamma \sum_{x_i \in R_{jm}} L\big(y_i,\; f_{m-1}(x_i) + \gamma\big)$$

**(d) Update the model**

$$f_m(x) = f_{m-1}(x) + \nu \sum_{j=1}^{J_m} \gamma_{jm}\, I(x \in R_{jm})$$

---

## 3. Regression

| Item | Value |
| :--- | :--- |
| **Loss** | Squared error: $L = \frac{1}{2}(y - \hat{y})^2$ |
| **Negative gradient** | $-\frac{\partial L}{\partial f} = y - f$ (the ordinary residual) |
| **Base prediction** | $f_0 = \text{mean}(y)$ |
| **Leaf value** | Mean of the residuals in the leaf |

### Textbook vs Simple Form (squared loss)

| Step | Textbook | Simple |
| :--- | :--- | :--- |
| **Base** | $f_0 = \arg\min_\gamma \sum L(y_i, \gamma)$ | $f_0 = \text{mean}(y)$ |
| **Residual** | $r_{im} = -\frac{\partial L}{\partial f}$ | $r_i = y_i - \hat{y}_i$ |
| **Leaf value** | $\gamma_{jm} = \arg\min_\gamma \sum L$ | $\gamma_{\text{leaf}} = \text{mean}(r_i \text{ in leaf})$ |
| **Update** | $f_m = f_{m-1} + \nu \sum \gamma I$ | $\hat{y}_{\text{new}} = \hat{y}_{\text{old}} + \nu \times \gamma_{\text{leaf}}$ |

### Hand-Solved Example

3 rows, $\nu = 0.1$, 2 stumps. Both stumps split on `iq <= 100`.

| Row | iq | cgpa | salary |
| :-: | :-: | :-: | :-: |
| 1 | 90 | 8 | 3 |
| 2 | 100 | 7 | 4 |
| 3 | 110 | 6 | 8 |

**Base:** $f_0 = \text{mean}(3, 4, 8) = 5.0$

**Tree 1**

- Residuals: $r_1 = y - f_0 = [-2,\; -1,\; +3]$
- Left leaf: $(-2 - 1)/2 = -1.5$
- Right leaf: $+3.0$
- Update: $f_1 = f_0 + 0.1\,\gamma = [4.85,\; 4.85,\; 5.30]$

**Tree 2**

- Residuals: $r_2 = y - f_1 = [-1.85,\; -0.85,\; +2.70]$
- Left leaf: $(-1.85 - 0.85)/2 = -1.35$
- Right leaf: $+2.70$
- Update: $f_2 = f_1 + 0.1\,\gamma = [4.715,\; 4.715,\; 5.57]$

> **Observation:** predictions move gradually toward `[3, 4, 8]`, and the residuals shrink each round.

---

## 4. Classification

| Item | Value |
| :--- | :--- |
| **Loss** | Log loss: $L(y, p) = -[\,y \log p + (1-y) \log(1-p)\,]$ |
| **Working space** | Log-odds: $F(x) = \ln\frac{p}{1-p}$ |
| **Link function** | Sigmoid: $p = \sigma(F) = \frac{1}{1 + e^{-F}}$ |
| **Base prediction** | $p_0 = \text{mean}(y)$, $F_0 = \ln\frac{p_0}{1-p_0}$ |

### Classification vs Regression

| Aspect | Regression | Classification |
| :--- | :--- | :--- |
| **Target** | Continuous | Binary (0/1) |
| **Output** | Real number | Probability $p \in [0, 1]$ |
| **Loss** | Squared error | Log loss |
| **Base $f_0$** | Mean of $y$ | Log-odds of mean of $y$ |
| **Residual** | $y - \hat{y}$ | $y - p$ |
| **Update space** | Direct output | Log-odds $F$ |

### Textbook vs Simple Form

| Textbook | Simple | Meaning |
| :--- | :--- | :--- |
| $f_0 = \arg\min_\gamma \sum L$ | $F_0 = \ln\frac{\bar{y}}{1-\bar{y}}$ | Base log-odds |
| $r_{im} = -\frac{\partial L}{\partial f}$ | $r_i = y_i - p_i$ | Error in probability space |
| $\gamma_{jm} = \arg\min_\gamma \sum L$ | $\gamma_{\text{leaf}} = \frac{\sum r_i}{\sum p_i(1-p_i)}$ | Newton leaf adjustment |
| $f_m = f_{m-1} + \nu \sum \gamma I$ | $F_m = F_{m-1} + \nu \times \gamma_{\text{leaf}}$ | Update log-odds slowly |

### Hand-Solved Example

5 rows, $\nu = 0.1$, 1 stump splitting on `iq <= 102.5`.

| iq | 90 | 95 | 100 | 105 | 110 |
| :--- | :-: | :-: | :-: | :-: | :-: |
| **pass** | 0 | 0 | 0 | 1 | 1 |

**Base**

$$p_0 = \text{mean}(y) = 2/5 = 0.40$$

$$F_0 = \ln\frac{0.4}{0.6} \approx -0.405$$

**Residuals**

- For $y = 0$: $0 - 0.4 = -0.40$
- For $y = 1$: $1 - 0.4 = +0.60$

**Leaf values**

| Quantity | Left leaf (90, 95, 100) | Right leaf (105, 110) |
| :--- | :--- | :--- |
| $\sum r$ | $3 \times (-0.40) = -1.20$ | $2 \times 0.60 = 1.20$ |
| $\sum p(1-p)$ | $3 \times 0.24 = 0.72$ | $2 \times 0.24 = 0.48$ |
| $\gamma$ | $-1.20 / 0.72 \approx -1.67$ | $1.20 / 0.48 = 2.50$ |
| $F_1 = F_0 + 0.1\,\gamma$ | $\approx -0.572$ | $\approx -0.155$ |
| $p_1 = \sigma(F_1)$ | $\approx 0.36$ | $\approx 0.46$ |

> **Result:** left rows are pulled down toward 0 ($0.40 \to 0.36$) and right rows are pushed up toward 1 ($0.40 \to 0.46$).

---

## 5. Key Hyperparameters

| Parameter | Role | Typical |
| :--- | :--- | :--- |
| `n_estimators` | Number of trees | 100–500 |
| `learning_rate` ($\nu$) | Shrinkage per tree | 0.01–0.1 |
| `max_depth` | Depth of each weak learner | 1–5 |
| `subsample` | Row sampling (below 1 = stochastic GB) | 0.5–1.0 |
| `max_features` | Feature sampling | `sqrt` / `log2` |

---

## 6. Code

### Regression: manual vs scikit-learn

```python
f = np.full(len(y), y.mean())              # 1. Base = mean
for m in range(M):
    r = y - f                              # 2. Residual
    stump.fit(X, r)                        # 3. Fit weak learner
    leaf = stump.predict(X)                # 4. Leaf values
    f = f + lr * leaf                      # 5. Update

# scikit-learn equivalent
GradientBoostingRegressor(n_estimators=2, learning_rate=0.1, max_depth=1)
```

### Classification: manual outline

```python
p = y.mean()
F = np.full(len(y), np.log(p / (1 - p)))   # 1. Base log-odds
for m in range(M):
    prob = 1 / (1 + np.exp(-F))            # 2. Sigmoid to probability
    r = y - prob                           # 3. Residual in probability space
    # Fit tree, compute Newton leaf gamma = sum(r) / sum(prob * (1 - prob))
    # F = F + lr * gamma                   # 4. Update log-odds
```

---

## 7. One-Line Takeaway

> **Gradient Boosting = gradient descent in function space.** Regression fits residuals directly from a mean base. Classification fits probability residuals $y - p$ in log-odds space, using a sigmoid link and Newton-weighted leaf values.
