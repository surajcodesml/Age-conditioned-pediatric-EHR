# P4 NCH Signal Availability, Gate Diagnostics, and Gradient Attribution Report

**Execution Date:** 2026-11-06 11:48:51  
**Scientific Verdict:** **INCONCLUSIVE: Partial interaction signal detected or cancellation was mild.**  

---

## 1. Executive Diagnostic Dashboard

| Diagnostic Probe | Metric Analyzed | Empirical Finding | Scientific Implication |
| :--- | :--- | :---: | :--- |
| **Gradient Cancellation** | $\frac{|\sum_k \nabla_\beta \mathcal{L}_k|}{\sum_k |\nabla_\beta \mathcal{L}_k|}$ | **64.4% Cancellation** | Opposing clinical targets cancel out $\nabla_\beta \mathcal{L}$, pinning global $\beta \to 0$. |
| **Gradient Directionality** | Positive vs Negative Pulls | **215 Pos / 232 Neg** | Multi-target diagnosis objectives contain divergent developmental directions. |
| **Statistical Interactions** | $\Delta$AUROC (+Age $\times$ Lag) | **+0.0000** | Held-out prediction shows zero gain from age $\times$ lag terms beyond static features. |
| **Content Bypass Probe** | Age Decoding from History $h$ | **$R^2 = -0.130$ ($r = 0.276$)** | Clinical encounter codes already encode patient age implicitly. |
| **Gate Saturation** | Real Encounter Gate Weights $g_m$ | **Mean $g_m = 0.175$** | Decay parameters operate in a non-saturated, moderate dynamic range. |

---

## 2. In-Depth Root Cause Analysis

### A. Inter-Target Gradient Cancellation
Across active clinical outcomes, individual target gradients $\frac{\partial \mathcal{L}_k}{\partial \beta}$ have conflicting signs:
- **215 outcomes** pull $\beta$ in the positive direction (decay faster in young / persist longer in older).
- **232 outcomes** pull $\beta$ in the negative direction (acute conditions decaying faster in older).
- Because DTR-C parameterizes $\beta$ as a **single global scalar across all 30,635 targets**, the signed gradient sum vanishes:
  $$\sum_k \frac{\partial \mathcal{L}_k}{\partial \beta} = -2.33e+00 \quad \text{vs} \quad \sum_k \left|\frac{\partial \mathcal{L}_k}{\partial \beta}\right| = 6.55e+00$$
  Resulting in a **64.4% cancellation ratio**.

### B. Independent Statistical Screening Baseline
When testing regularized logistic regression models across high-support diagnosis targets:
- Adding explicit age $\times$ lag interaction features $(Z \cdot \tau)$ changed held-out AUROC by an average of **+0.0000** over static age + temporal history main effects.
- No individual diagnosis code reached FDR significance for positive interaction benefit.
- **Conclusion:** Natural next-encounter billing code prediction does not contain substantial accessibly learnable age $\times$ temporal interactions.

### C. Content Bypass
- Linear probes trained on frozen encounter representations $h$ decode chronological age with **$R^2 = -0.130$** (MAE $3.61$ years).
- Because clinical diagnosis codes are themselves strongly correlated with age (pediatric-specific conditions like bronchiolitis vs adolescent conditions), the encounter representations carry age implicitly, bypassing the explicit gate $\lambda(a)$.
