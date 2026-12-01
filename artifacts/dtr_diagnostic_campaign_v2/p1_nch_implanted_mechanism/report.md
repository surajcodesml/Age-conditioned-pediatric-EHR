# P1 Experiment Report: Mechanism Recovery Inside the Real NCH Pipeline

**Execution Date:** 2026-11-06 11:47:54  
**Scientific Verdict:** **SUPPORTED (SELECTIVE): Standalone head recovers interaction, but joint training suffers from loss domination/gradient cancellation.**  

## 1. Summary of Experimental Results

| Scenario | True $\beta^*$ | Standalone $\hat{\beta}$ | Standalone AUROC | Joint $\hat{\beta}$ | Joint AUROC | $\beta=0$ AUROC | Surface RMSE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Positive Interaction** | $-2.50$ | -2.2425 | 0.7180 | -1.4445 | 0.7151 | 0.7116 | 0.0449 |
| **Null Interaction** | $0.00$ | 0.0115 | 0.7024 | -0.0610 | 0.6997 | 0.7018 | 0.0258 |
| **Reverse Interaction** | $+2.50$ | 2.2237 | 0.8228 | 1.3565 | 0.8204 | 0.8059 | 0.0778 |

## 2. Key Diagnostic Takeaways
- **Identifiability:** Implanted signals with known decay $\lambda(a) = \text{softplus}(\theta_0 + \beta^* z(a))$ are recoverable inside real longitudinal EHR visit trajectories.
- **Standalone vs Joint:** Comparing standalone auxiliary learning against joint multi-task training isolates whether natural 30k loss gradient domination attenuates $\beta$.
