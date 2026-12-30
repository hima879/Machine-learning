# SHAP (SHapley Additive exPlanations): Theory and Practical Notes

## 1. What is SHAP?
SHAP uses Shapley values from game theory to split **one prediction** into **additive feature contributions**:

$$f(x) = \phi_0 + \sum_{i=1}^{M} \phi_i$$

- $\phi_0$ = baseline (average prediction over background data)
- $\phi_i$ = contribution of feature $i$ for this prediction
- Positive $\phi_i$ pushes the prediction up; negative pushes it down
- Key property: **additivity**, meaning baseline + Σφ equals the model output

## 2. Explainer Selection

| Explainer | Use for | Speed | Note |
|---|---|---|---|
| `shap.TreeExplainer` | XGBoost / LightGBM / CatBoost / sklearn trees | Fast, exact | First choice for tree models |
| `shap.LinearExplainer` | Linear / logistic regression | Very fast | Assumes independent features by default |

Decision rule: **tree model → TreeExplainer; linear model → LinearExplainer; otherwise → generic `shap.Explainer`.**

TreeExplainer perturbation modes:
- `tree_path_dependent`: no background data needed; follows the data distribution learned by the trees
- `interventional`: needs background data; breaks feature dependence, so it shows what the model itself uses

## 3. Global vs. Local Explanations

| | Global | Local |
|---|---|---|
| Question | Which features matter overall? | Why this one prediction? |
| Plots | beeswarm / bar | waterfall / force |
| Metric | mean(\|SHAP\|) | single-sample $\phi_i$ |

**mean(|SHAP|)** is the average absolute SHAP value per feature across all samples, used to rank global importance. Absolute values are needed because positive and negative values would cancel.

## 4. Core Plots
- **Beeswarm:** one row per feature, points positioned by SHAP value and coloured by feature value; shows direction and spread
- **Waterfall:** starts at the baseline and adds or subtracts each feature to reach the final prediction
- **Force:** red pushes up, blue pushes down, from baseline to prediction

## 5. Minimal Code Skeleton

```python
import shap
import numpy as np

explainer = shap.TreeExplainer(model)
shap_values = explainer(X_test)

# Global
shap.plots.beeswarm(shap_values)
global_importance = np.abs(shap_values.values).mean(0)

# Local
shap.plots.waterfall(shap_values[0])
shap.initjs()
shap.plots.force(shap_values[0])
```

## 6. Common Pitfalls
- SHAP values are **additive**: baseline + Σφ = model output (use as a sanity check)
- Global importance uses **mean(|SHAP|)**, not mean(SHAP)
- `interventional` perturbation needs background data
- For some binary classifiers, SHAP returns a 3D array `(n, features, 2)`; use `[..., 1]` for the positive class
- `NameError: name 'shap' is not defined` means the kernel restarted; re-run `import shap`
- `predict_proba` is a model method, not part of `sklearn.metrics`

---

# SHAP Analysis of Abalone Age Prediction (Notebook Summary)

This notebook applied SHAP to gradient boosting models on the Abalone dataset, covering both **regression** (predicting Rings, the age proxy) and **binary classification** (Rings ≥ 10, old vs. young).

## 1. Data Observations

- **4,177 rows, no missing values.** Height has a minimum of 0 and a maximum of 1.13, which look like data errors or outliers.
- Rings rise with whole weight, but the spread widens for heavier abalones.
- Infants (sex = I) have fewer rings; males and females look similar.
- Size and weight features are highly correlated. **Shell_weight has the strongest correlation with Rings (0.63).**

**Conclusion:** The features carry useful but limited information about age.

## 2. Regression

| MAE | RMSE | R² |
|---|---|---|
| 1.51 | 2.15 | 0.52 |

**Observations:** Predictions are off by about **1.5 rings on average**, and the model explains about **52%** of the variation.

**Conclusion:** Performance is moderate. The features contain signal but not enough for precise age prediction.

### SHAP Findings

- **Additivity holds** (largest difference about 3e-14).
- **First test sample:** base value 9.92, prediction 10.10. `Shell_weight` (+0.24) raises the prediction the most; `Diameter` (−0.21) lowers it the most.
- **Top features by mean |SHAP|:** `Shell_weight` (1.57), `Shucked_weight` (0.99), `Whole_weight` (0.50).
- High `Shell_weight` and `Whole_weight` mostly **raise** the prediction; high `Shucked_weight` mostly **lowers** it.
- The `Shell_weight` effect rises steeply at first, then more slowly.

**Conclusion:** `Shell_weight` is the most influential feature. Sex has little effect.

## 3. Classification (Rings ≥ 10)

| Threshold | Precision | Recall | F1 | False positives | False negatives |
|---|---|---|---|---|---|
| 0.50 | 0.774 | 0.788 | 0.781 | 96 | 88 |
| 0.11 | 0.630 | 0.976 | 0.766 | 238 | 10 |

**ROC-AUC = 0.867**, **Brier score = 0.151**.

**Conclusion:** The model separates the two classes well. A threshold of **0.11** misses very few old abalones but raises many more false alarms; **0.5** is more balanced.

### SHAP Findings

- **First test sample:** log-odds 0.886, a probability of about 0.71.
- In probability terms the base value is 0.517; `Shell_weight` adds 0.17, `Shucked_weight` subtracts 0.08 and `Diameter` adds 0.06.
- Top three features again: `Shell_weight`, `Shucked_weight`, `Whole_weight`.

**Conclusion:** Log-odds and probability views tell a similar story, but probability is easier to interpret.

## 4. Final Summary

- **Performance:** regression R² = 0.52 (MAE 1.51); classification ROC-AUC = 0.867.
- **Key features:** `Shell_weight`, `Shucked_weight` and `Whole_weight` drive most predictions in both tasks.
- **Direction:** higher `Shell_weight` points to an older abalone; higher `Shucked_weight` tends to lower the prediction once other features are accounted for.
- **Local vs. global:** waterfall and force plots explain single predictions; bar, beeswarm and scatter plots show overall behaviour.
- **Limitations:** SHAP explains the *model*, not cause and effect. Correlated features can share credit in unintuitive ways.
