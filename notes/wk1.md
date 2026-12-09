## ML/Math: Variance, Standard Deviation, and Why n-1 (Bessel's Correction)

### 1. Population vs. Sample
* **Population Variance ($\sigma^2$):** The variance of the entire group. We divide by $N$ (e.g., `ddof=0` in code).
  $$\sigma^2 = \frac{1}{N} \sum_{i=1}^{N} (x_i - \mu)^2$$
* **Sample Variance ($s^2$):** The variance of a subset used to estimate the population. We divide by $n-1$ (e.g., `ddof=1`).
  $$s^2 = \frac{1}{n-1} \sum_{i=1}^{n} (x_i - \bar{x})^2$$
* **Standard Deviation ($\sigma$ or $s$):** Just the square root of the variance. It brings the unit back to the original data scale (e.g., dollars, not dollars-squared).

#### Calculation Example: Population vs. Sample
Suppose the **entire population** of 5 test scores is: $[10, 12, 14, 16, 18]$.
* **Population Mean ($\mu$):** $\frac{10 + 12 + 14 + 16 + 18}{5} = 14$
* **Squared Deviations from $\mu$:**
  * $(10 - 14)^2 = 16$
  * $(12 - 14)^2 = 4$
  * $(14 - 14)^2 = 0$
  * $(16 - 14)^2 = 4$
  * $(18 - 14)^2 = 16$
  * **Sum of Squares:** $16 + 4 + 0 + 4 + 16 = 40$
* **Population Variance ($\sigma^2$):** $\frac{40}{5} = \mathbf{8}$
* **Population SD ($\sigma$):** $\sqrt{8} \approx \mathbf{2.83}$

Now suppose we only observe a **sample** of 3 scores from that population: $[10, 12, 14]$.
* **Sample Mean ($\bar{x}$):** $\frac{10 + 12 + 14}{3} = 12$
* **Squared Deviations from $\bar{x}$:**
  * $(10 - 12)^2 = 4$
  * $(12 - 12)^2 = 0$
  * $(14 - 12)^2 = 4$
  * **Sum of Squares:** $4 + 0 + 4 = 8$
* **Sample Variance ($s^2$, dividing by $n-1 = 2$):** $\frac{8}{3 - 1} = \mathbf{4}$
* **Sample SD ($s$):** $\sqrt{4} = \mathbf{2}$

---

### 2. Why n-1? (Bessel's Correction)
* **The Problem:** The sample mean is always closer to the sample data than the *true* population mean is. If you calculate variance using the sample mean and divide by $n$, you underestimate the true spread. 
* **The Fix:** Dividing by $n-1$ slightly inflates the variance, correcting for the fact that we used the sample mean instead of the true mean. 

#### Calculation Example: Underestimation Proof
Using our sample $[10, 12, 14]$ where the true population mean is $\mu = 14$ and the sample mean is $\bar{x} = 12$:
* **Sum of squares around the true mean ($\mu = 14$):**
  $$(10 - 14)^2 + (12 - 14)^2 + (14 - 14)^2 = 16 + 4 + 0 = \mathbf{20}$$
* **Sum of squares around the sample mean ($\bar{x} = 12$):**
  $$(10 - 12)^2 + (12 - 12)^2 + (14 - 12)^2 = 4 + 0 + 4 = \mathbf{8}$$

Notice that $8 < 20$. Because $\bar{x}$ sits right in the middle of the sample, the distances to $\bar{x}$ are artificially small.
* Dividing by $n$ gives $\frac{8}{3} \approx \mathbf{2.67}$ (severely underestimates the true variance of $8$).
* Dividing by $n-1$ gives $\frac{8}{2} = \mathbf{4.00}$ (pushes the estimate closer to the true variance of $8$).

* **Degrees of Freedom:** If you have $n$ data points and you know the mean, only $n-1$ data points are free to vary (the last one is forced to make the mean work). 
  * *Example:* You have $n = 3$ numbers and know their mean is $10$ (so their sum must be $30$). You can freely pick the first number ($7$) and the second number ($11$), leaving $30 - (7 + 11) = 12$. The 3rd value is locked—only $3 - 1 = \mathbf{2}$ values were free to vary.

* **Goal:** Prove `ddof=1` is unbiased with a simulation.
```python
import numpy as np

# 1. Create a large population with a known true variance
rng = np.random.default_rng(42)
population = rng.normal(loc=50, scale=10, size=100_000)
true_var = np.var(population, ddof=0)

# 2. Draw 10,000 small samples (n=5) and compute both variances
samples = rng.choice(population, size=(10_000, 5), replace=True)
biased_vars = np.var(samples, axis=1, ddof=0)    # divides by n
unbiased_vars = np.var(samples, axis=1, ddof=1)  # divides by n-1

print(f"True Population Variance : {true_var:.2f}")
print(f"Average with ddof=0 (n)  : {np.mean(biased_vars):.2f}")   # ~80.00 (underestimates by 1/5)
print(f"Average with ddof=1 (n-1): {np.mean(unbiased_vars):.2f}") # ~100.00 (matches true variance)
