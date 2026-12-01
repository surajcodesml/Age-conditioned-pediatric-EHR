# Full MIMIC-IV -> NCH Pediatric Training Campaign Report — DTR-C (E01)

**Date:** 2026-11-03 11:54:08
**Architecture Champion:** DTR-C + Learnable Attention Pooling (E01)
**Git Commit:** `46ffa333f79be8a1565e639e16cc3782318fc6b7`
**Dataset Manifest:** NCH SleepBank v2 Tensorized Forecast (3,475 patients, 28,215 test windows)

## 1. Executive Summary Table (3 Matched Seeds, Mean ± SD)

| Arm | Description | Test micro-AUROC | Test macro-AUROC | Test micro-AUPRC | Test macro-AUPRC | Test BCE | Learned $\beta$ | Gate-Shuffle $\Delta$BCE |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **temporal_only** | temporal_only | $0.9881 \pm 0.0006$ | $0.8153 \pm 0.0010$ | $0.1527 \pm 0.0055$ | $0.0379 \pm 0.0007$ | $0.000452 \pm 0.000001$ | $0.0000 \pm 0.0000$ | $+0.000000$ |
| **age_temporal** | age_temporal | $0.9878 \pm 0.0003$ | $0.8149 \pm 0.0006$ | $0.1487 \pm 0.0049$ | $0.0375 \pm 0.0007$ | $0.000452 \pm 0.000001$ | $0.0081 \pm 0.0424$ | $+0.000000$ |
| **age_temporal_calibrated** | age_temporal_calibrated | $0.9881 \pm 0.0005$ | $0.8172 \pm 0.0024$ | $0.1530 \pm 0.0036$ | $0.0380 \pm 0.0006$ | $0.000451 \pm 0.000002$ | $0.0221 \pm 0.0196$ | $+0.000000$ |

## 2. Experimental Protocol
- **Stage 1 (MIMIC-IV Pretraining):** Next-visit multi-label prediction (|V|=30,635) with $\beta=0$ fixed. Shared backbone per seed.
- **Stage 2 (NCH Adaptation):** 3 matched seeds (0, 1, 2) initialized from Stage 1 with $\beta=0$ reset.
  - **Arm A (Temporal-Only):** $\beta=0$ frozen throughout training.
  - **Arm B (Age x Temporal E01):** $\beta$ learned with standard schedule.
  - **Arm C (Age x Temporal Calibrated):** Staged schedule (2-epoch warmup at $\beta=0$, then release with conservative temporal LR $10^{-3}$).

## 3. Artifact Files
- Root: `/home/suraj/Git/Age-conditioned-pediatric-EHR/artifacts/dtr_mimic_nch_full`
- Figures: `/home/suraj/Git/Age-conditioned-pediatric-EHR/artifacts/dtr_mimic_nch_full/figures`
- Evaluation summary: `/home/suraj/Git/Age-conditioned-pediatric-EHR/artifacts/dtr_mimic_nch_full/evaluation/final_evaluation_summary.json`
