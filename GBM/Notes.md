# Gradient Boosting (Regression & Classification) — Complete Notes

---

## 1. Core Intuition & Additive Modelling

**Gradient Boosting** is a sequential ensemble technique that builds weak learners (usually shallow decision trees) one by one. Each new tree is fitted to the **errors (pseudo-residuals)** of the current ensemble and added slowly using a **learning rate (\(\nu\))**.

- **Additive Model:**
  \[F_M(x) = f_0(x) + \nu \sum_{m=1}^{M} h_m(x)\]
- **Function-Space Gradient Descent:** Instead of updating parameters, we update the function \(F(x)\) in the direction of the negative gradient of the loss \(L(y, F(x))\).
- **Why Weak Learners (Shallow Trees)?** A single high-complexity model suffers from **Runge's Phenomenon** (wild edge oscillations / overfitting). Many shallow trees gradually correct residuals without oscillating.

---

## 2. General Algorithm (Friedman's Formulation)

**Input:** Training set \(\{(x_i, y_i)\}_{i=1}^N\), differentiable loss \(L(y, F(x))\), iterations \(M\).

1. **Initialize base model:**
   \[f_0(x) = \arg\min_\gamma \sum_{i=1}^N L(y_i, \gamma)\]

2. **For \(m = 1 \dots M\):**
   - **(a) Compute pseudo-residuals:**
     \[r_{im} = -\left[\frac{\partial L(y_i, f(x_i))}{\partial f(x_i)}\right]_{f = f_{m-1}}\]
   - **(b) Fit a regression tree** to targets \(r_{im}\) → terminal regions (leaves) \(R_{jm}, j=1\dots J_m\).
   - **(c) Compute optimal leaf value:**
     \[\gamma_{jm} = \arg\min_\gamma \sum_{x_i \in R_{jm}} L\big(y_i, f_{m-1}(x_i) + \gamma\big)\]
   - **(d) Update model:**
     \[f_m(x) = f_{m-1}(x) + \nu \sum_{j=1}^{J_m} \gamma_{jm} I(x \in R_{jm})\]

---

## 3. Gradient Boosting for Regression

- **Loss:** Squared Error \(L = \frac{1}{2}(y - \hat{y})^2\)
- **Negative Gradient:** \(-\frac{\partial L}{\partial f} = y - f \implies\) **Pseudo-residual = ordinary residual** \((y_i - \hat{y}_i)\).
- **Base prediction:** \(f_0 = \text{mean}(y)\)
- **Leaf value:** \(\gamma_{jm} = \text{mean}(\text{residuals in leaf})\)

### Formula Simplification (Textbook → Simple)

| Step | Textbook Formula | Simple Form (Squared Loss) |
| :--- | :--- | :--- |
| **Base** | \(f_0 = \arg\min_\gamma \sum L(y_i, \gamma)\) | \(f_0 = \text{mean}(y)\) |
| **Residual** | \(r_{im} = -\frac{\partial L}{\partial f}\) | \(r_i = y_i - \hat{y}_i\) |
| **Leaf Value** | \(\gamma_{jm} = \arg\min_\gamma \sum L\) | \(\gamma_{\text{leaf}} = \text{mean}(r_i \text{ in leaf})\) |
| **Update** | \(f_m = f_{m-1} + \nu \sum \gamma I\) | \(\hat{y}_{\text{new}} = \hat{y}_{\text{old}} + \nu \times \gamma_{\text{leaf}}\) |

### Hand-Solved Example (3 Rows, \(\nu = 0.1\), 2 Stumps)

**Data:** `iq=[90, 100, 110]`, `cgpa=[8, 7, 6]`, `salary=[3, 4, 8]`

- **Base \(f_0\):** \(\text{mean}(3, 4, 8) = 5.0\)
- **Tree 1:**
  - Residuals \(r_1 = y - f_0 = [-2, -1, +3]\)
  - Split `iq <= 100`:
    - Left leaf mean: \((-2 - 1)/2 = -1.5\)
    - Right leaf mean: \(+3.0\)
  - Update \(f_1 = 5 + 0.1 \times \gamma \implies [4.85, 4.85, 5.30]\)
- **Tree 2:**
  - Residuals \(r_2 = y - f_1 = [-1.85, -0.85, +2.70]\)
  - Split `iq <= 100`:
    - Left leaf mean: \((-1.85 - 0.85)/2 = -1.35\)
    - Right leaf mean: \(+2.70\)
  - Update \(f_2 = f_1 + 0.1 \times \gamma \implies [4.715, 4.715, 5.57]\)
- **Observation:** Predictions move gradually toward `[3, 4, 8]`; residuals shrink each round.

---

## 4. Gradient Boosting for Classification

- **Loss:** Log Loss (Binary Cross-Entropy):
  \[L(y, p) = -[y \log(p) + (1-y)\log(1-p)]\]
- **Working Space:** **Log-odds (logit)** \(F(x) = \ln\left(\frac{p}{1-p}\right)\)
- **Link Function:** **Sigmoid** \(p = \sigma(F) = \frac{1}{1 + e^{-F}}\)
- **Base prediction:** \(p_0 = \text{mean}(y)\), \(F_0 = \ln\left(\frac{p_0}{1-p_0}\right)\)

### Classification vs Regression

| Aspect | Regression | Classification |
| :--- | :--- | :--- |
| **Target** | Continuous | Binary (0/1) |
| **Output** | Real number | Probability \(p \in [0,1]\) |
| **Loss** | Squared Error | Log Loss |
| **Base \(f_0\)** | Mean of \(y\) | Log-odds of mean(\(y\)) |
| **Residual** | \(y - \hat{y}\) | \(y - p\) |
| **Update Space** | Direct output | Log-odds \(F\) |

### Formula Simplification (Classification)

| Original Formula | Simple Form | Meaning |
| :--- | :--- | :--- |
| \(f_0 = \arg\min_\gamma \sum L\) | \(F_0 = \ln\left(\frac{\bar{y}}{1-\bar{y}}\right)\) | Base log-odds |
| \(r_{im} = -\frac{\partial L}{\partial f}\) | \(r_i = y_i - p_i\) | Error in probability space |
| \(\gamma_{jm} = \arg\min_\gamma \sum L\) | \(\gamma_{\text{leaf}} = \frac{\sum r_i}{\sum p_i(1-p_i)}\) | Newton leaf adjustment |
| \(f_m = f_{m-1} + \nu \sum \gamma I\) | \(F_m = F_{m-1} + \nu \times \gamma_{\text{leaf}}\) | Update log-odds slowly |

### Hand-Solved Example (5 Rows, \(\nu = 0.1\), 1 Stump)

**Data:** `iq=[90, 95, 100, 105, 110]`, `pass=[0, 0, 0, 1, 1]`

- **Base:** \(\text{mean}(y) = 2/5 = 0.40\)
  \[F_0 = \ln\left(\frac{0.4}{0.6}\right) = \ln(2/3) \approx -0.405\]
  \[p_0 = \sigma(-0.405) = 0.40\]
- **Tree 1 (Split `iq <= 102.5`):**
  - Residuals: for \(y=0\): \(0 - 0.4 = -0.40\); for \(y=1\): \(1 - 0.4 = +0.60\)
  - **Left leaf (iq 90, 95, 100):**
    - \(\sum r = 3 \times (-0.40) = -1.20\)
    - \(\sum p(1-p) = 3 \times (0.4 \times 0.6) = 0.72\)
    - \(\gamma_L = -1.20 / 0.72 \approx -1.67\)
    - \(F_1 = -0.405 + 0.1(-1.67) = -0.572 \implies p_1 = \sigma(-0.572) \approx 0.36\)
  - **Right leaf (iq 105, 110):**
    - \(\sum r = 2 \times (+0.60) = +1.20\)
    - \(\sum p(1-p) = 2 \times (0.4 \times 0.6) = 0.48\)
    - \(\gamma_R = +1.20 / 0.48 = +2.50\)
    - \(F_1 = -0.405 + 0.1(+2.50) = -0.155 \implies p_1 = \sigma(-0.155) \approx 0.46\)
- **Result:** Left rows pulled down toward 0 (\(0.40 \to 0.36\)); right rows pushed up toward 1 (\(0.40 \to 0.46\)).

---

## 5. Key Hyperparameters

| Param | Role | Typical |
| :--- | :--- | :--- |
| `n_estimators` | Number of trees | 100–500 |
| `learning_rate` (\(\nu\)) | Shrinkage per tree | 0.01–0.1 |
| `max_depth` | Weak learner depth | 1–5 |
| `subsample` | Row sampling (<1 = Stochastic GB) | 0.5–1.0 |
| `max_features` | Feature sampling | `sqrt` / `log2` |

---

## 6. Practical Code Mapping (Colab)

### Regression (Manual vs Sklearn)
```python
f = np.full(len(y), y.mean())              # 1. Base = mean
for m in range(M):
    r = y - f                              # 2. Residual
    stump.fit(X, r)                        # 3. Fit weak learner
    leaf = stump.predict(X)                # 4. Leaf values
    f = f + lr * leaf                      # 5. Update

# Sklearn equivalent
GradientBoostingRegressor(n_estimators=2, learning_rate=0.1, max_depth=1)
```

### Classification (Manual vs Sklearn)
```python
p = y.mean()
F = np.full(len(y), np.log(p / (1 - p)))   # 1. Base log-odds
for m in range(M):
    prob = 1 / (1 + np.exp(-F))            # 2. Sigmoid to prob
    r = y - prob                           # 3. Residual in prob space
    # Fit tree, compute Newton leaf gamma = sum(r)/sum(prob*(1-prob))
    # F = F + lr * gamma                   # 4. Update log-odds
```

---

## 7. One-Liner Takeaway

> **Gradient Boosting = Gradient Descent in Function Space.** Regression fits residuals directly with a mean base; Classification fits probability residuals \(y-p\) in log-odds space with a sigmoid link and Newton-weighted leaf values.
