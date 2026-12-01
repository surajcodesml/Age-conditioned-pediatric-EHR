# Gen 10 Step 1 Convergence Report (`g10_step1_convergence`)

## 1. Provenance & Integrity Verification

- **Git Commit:** `9c52c11e8444a4a2130dbab0db2e6dcfc13a9391`
- **Arm A Config:** `configs/g10_step1_convergence/arm_a.yaml` (SHA-256: `7eed6beebb4d8a1daa4b63e18d16c6f14755b1fb31ad3d2c81b1413a5dc47067`)
- **Arm A_T Config:** `configs/g10_step1_convergence/arm_a_t.yaml` (SHA-256: `68b972bc43a89205284b47835d07fd9ae0c682a152e535e8a73caa8696b894ec`)
- **Arm B Config:** `configs/g10_step1_convergence/arm_b.yaml` (SHA-256: `e01f5373f24cc89a1b3257f98a20aa96d5e004d3fa9b5b7f64d83f0f9cdcd3cf`)
- **Canonical S0 Data Files:**
  - `synthetic_age_temporal/outputs/data/seed20260922/controlled/S0/examples.parquet`: `c3ad701a31fd38dd4624553c41bd915913338716841b1c233d7f2da61379fab0`
  - `synthetic_age_temporal/outputs/data/seed20260922/controlled/S0/labels.npz`: `446fd2752bb09f26bb9782d5d0e95bb66393e84dbef98b3db98329ce61b71ae4`
  - `synthetic_age_temporal/outputs/data/seed20260922/controlled/S0/meta.json`: `94b187ebc0f5bd3422b23fafb2be90303a9e4c7d3cc63e31995a11fc2393ed83`
  - `synthetic_age_temporal/outputs/data/seed20260922/controlled/S0/target_specs.json`: `a422bcb1910fc2226711f6f6f0f3d7262cfa202bb376de3c61aa2b7278299665`
- **Canonical S1 Data Files:**
  - `synthetic_age_temporal/outputs/data/seed20260922/controlled/S1/examples.parquet`: `32cc36bf347a741f7d9f12fc31353de59bc7d74e27cbe843b2c780b45babebfe`
  - `synthetic_age_temporal/outputs/data/seed20260922/controlled/S1/labels.npz`: `ed86c0bc29a81b598dd3f8b8ebaf453afb10d001fe370c7180458e9fb6140859`
  - `synthetic_age_temporal/outputs/data/seed20260922/controlled/S1/meta.json`: `c189deadfe0a92350a94022e5106d4f440a1b59c199903a34d4ae9dc55e4b1f6`
  - `synthetic_age_temporal/outputs/data/seed20260922/controlled/S1/target_specs.json`: `a6bae412acb32f9d6e77b99dbb6bb68f3f4d8542a0bb8601c51de078f126f551`
- **Canonical S2 Data Files:**
  - `synthetic_age_temporal/outputs/data/seed20260922/controlled/S2/examples.parquet`: `9388d9df18b3b668392e96730c6fb63b3985da9436df605934b05107c3f04d00`
  - `synthetic_age_temporal/outputs/data/seed20260922/controlled/S2/labels.npz`: `cb7b171a834a96c3247cfc1bfdf204951caa54966f8750df4ba363faa855794e`
  - `synthetic_age_temporal/outputs/data/seed20260922/controlled/S2/meta.json`: `6c7c7f286a4d928222813763a0d802dbb57eff72dd9b5e9bb261e43f4cc15044`
  - `synthetic_age_temporal/outputs/data/seed20260922/controlled/S2/target_specs.json`: `8129c08dcb2127ad3f6321e19ac2343c2bad6f2d17e781c9c37e908938477f91`
- **Canonical S3 Data Files:**
  - `synthetic_age_temporal/outputs/data/seed20260922/controlled/S3/examples.parquet`: `27c059ff0451bde7d378ce4d2790ec38ece5e98635d7bc201517d404d43990b6`
  - `synthetic_age_temporal/outputs/data/seed20260922/controlled/S3/labels.npz`: `aa7374091319d7d014e16f862bd4a0118306bf0fc3e2a86db8dd6df339b1bcc3`
  - `synthetic_age_temporal/outputs/data/seed20260922/controlled/S3/meta.json`: `bed8251976c7c7d84fe6454986341759342621bd41f44d25866b2116fdf3f0ad`
  - `synthetic_age_temporal/outputs/data/seed20260922/controlled/S3/target_specs.json`: `30ba8b1b98d7b93b8bc37fa97289f9656651e58daead8bad166d13d9ecfc46bf`
- **Rule 4 Check (`β = 0.0` at step 0 across all 50 runs):** `True`

## 2. Preflight Summary

- Full preflight details: [preflight.md](file:///home/suraj/Git/Age-conditioned-pediatric-EHR/artifacts/g10_step1_convergence/preflight.md)
- **Training Budget:** `max_epochs=100`, `min_epochs=10`, `patience=10`, `warmup_epochs=2`, `lr=0.0003`, `temporal_lr=0.001`, `weight_decay=0.01`.

## 3. Summary Table (Mean ± SD across 5 Seeds)

| Arm | Scenario | β̂ | θ̂0 | log RR | log RR bias | Feasible RMSE | CF-RMSE (age / lag) | Inter. AUROC | Inter. AUPRC | Inter. BCE | Gate ΔBCE | β=0 ΔBCE | All AUROC | All AUPRC | All BCE | Sel. Epoch | Last Epoch |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **A** | **S0** | 0.0138 ± 0.0085 | -0.2356 ± 0.0229 | 0.0186 ± 0.0115 | 0.0186 ± 0.0115 | 0.0770 ± 0.0046 | 0.0771 ± 0.0046 / 0.0773 ± 0.0046 | 0.8447 ± 0.0014 | 0.7054 ± 0.0033 | 0.3924 ± 0.0016 | -0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.7352 ± 0.0018 | 0.5326 ± 0.0015 | 0.4789 ± 0.0009 | 49.40 ± 6.62 | 59.40 ± 6.62 |
| **A** | **S1** | 0.0376 ± 0.0112 | -0.2972 ± 0.0502 | 0.0523 ± 0.0158 | 0.0523 ± 0.0158 | 0.0892 ± 0.0102 | 0.0894 ± 0.0102 / 0.0897 ± 0.0102 | 0.8375 ± 0.0017 | 0.6869 ± 0.0032 | 0.4097 ± 0.0019 | 0.0000 ± 0.0001 | 0.0000 ± 0.0000 | 0.7480 ± 0.0012 | 0.5467 ± 0.0020 | 0.4767 ± 0.0011 | 52.40 ± 9.18 | 62.40 ± 9.18 |
| **A** | **S2** | -1.1537 ± 0.0593 | -0.3686 ± 0.0269 | -1.5913 ± 0.0961 | 1.5265 ± 0.0961 | 0.1179 ± 0.0077 | 0.1184 ± 0.0077 / 0.1184 ± 0.0076 | 0.9198 ± 0.0008 | 0.8457 ± 0.0024 | 0.2917 ± 0.0017 | 0.1485 ± 0.0267 | 0.0868 ± 0.0153 | 0.7640 ± 0.0015 | 0.5865 ± 0.0019 | 0.4536 ± 0.0005 | 65.40 ± 12.01 | 75.40 ± 12.01 |
| **A** | **S3** | 0.8969 ± 0.0446 | -0.2980 ± 0.0409 | 1.2521 ± 0.0568 | -1.8658 ± 0.0568 | 0.1351 ± 0.0044 | 0.1355 ± 0.0044 / 0.1370 ± 0.0044 | 0.8478 ± 0.0023 | 0.7350 ± 0.0025 | 0.3861 ± 0.0020 | 0.0486 ± 0.0087 | 0.0322 ± 0.0041 | 0.7381 ± 0.0007 | 0.5405 ± 0.0014 | 0.4835 ± 0.0005 | 48.20 ± 5.02 | 58.20 ± 5.02 |
| **A_T** | **S0** | 0.0000 ± 0.0000 | -0.2342 ± 0.0235 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0769 ± 0.0047 | 0.0769 ± 0.0047 / 0.0772 ± 0.0047 | 0.8444 ± 0.0016 | 0.7051 ± 0.0037 | 0.3927 ± 0.0020 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.7348 ± 0.0018 | 0.5321 ± 0.0019 | 0.4791 ± 0.0009 | 49.20 ± 6.76 | 59.20 ± 6.76 |
| **A_T** | **S1** | 0.0000 ± 0.0000 | -0.3061 ± 0.0322 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0913 ± 0.0066 | 0.0914 ± 0.0066 / 0.0917 ± 0.0066 | 0.8375 ± 0.0017 | 0.6871 ± 0.0031 | 0.4097 ± 0.0020 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.7480 ± 0.0015 | 0.5467 ± 0.0028 | 0.4767 ± 0.0013 | 54.80 ± 5.72 | 64.80 ± 5.72 |
| **A_T** | **S2** | 0.0000 ± 0.0000 | -0.3718 ± 0.0367 | 0.0000 ± 0.0000 | 3.1179 ± 0.0000 | 0.2544 ± 0.0010 | 0.2555 ± 0.0010 / 0.2557 ± 0.0009 | 0.9028 ± 0.0030 | 0.8099 ± 0.0054 | 0.3239 ± 0.0047 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.7617 ± 0.0016 | 0.5782 ± 0.0017 | 0.4576 ± 0.0012 | 66.40 ± 12.78 | 76.40 ± 12.78 |
| **A_T** | **S3** | 0.0000 ± 0.0000 | -0.3065 ± 0.0605 | 0.0000 ± 0.0000 | -3.1179 ± 0.0000 | 0.2313 ± 0.0004 | 0.2318 ± 0.0004 / 0.2346 ± 0.0002 | 0.8340 ± 0.0026 | 0.7106 ± 0.0062 | 0.4043 ± 0.0031 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.7359 ± 0.0009 | 0.5337 ± 0.0021 | 0.4866 ± 0.0006 | 51.00 ± 6.52 | 61.00 ± 6.52 |
| **B** | **S0** | 0.0171 ± 0.0088 | -0.1567 ± 0.0171 | 0.0225 ± 0.0115 | 0.0225 ± 0.0115 | 0.0617 ± 0.0033 | 0.0618 ± 0.0033 / 0.0620 ± 0.0033 | 0.8453 ± 0.0008 | 0.7083 ± 0.0015 | 0.3908 ± 0.0007 | -0.0000 ± 0.0001 | 0.0000 ± 0.0000 | 0.5952 ± 0.0014 | 0.3468 ± 0.0015 | 0.6176 ± 0.0002 | 36.80 ± 2.77 | 46.80 ± 2.77 |
| **B** | **S2** | -2.0077 ± 0.1521 | -0.2735 ± 0.0588 | -2.6582 ± 0.1797 | 0.4597 ± 0.1797 | 0.0445 ± 0.0088 | 0.0446 ± 0.0089 / 0.0447 ± 0.0089 | 0.9244 ± 0.0013 | 0.8548 ± 0.0022 | 0.2825 ± 0.0024 | 0.2883 ± 0.0237 | 0.1396 ± 0.0071 | 0.6466 ± 0.0007 | 0.4053 ± 0.0010 | 0.5905 ± 0.0006 | 46.80 ± 7.12 | 56.80 ± 7.12 |

## 4. Step 3 Free-Refit Check

| Arm | Scenario | Seed | Trained β̂ | Free-Refit β | |Δβ| | Refit θ̂0 | Iter | Stopped On | Grad L∞ |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **A** | **S2** | 42 | -1.0522 | -1.0214 | 0.0308 | -0.2830 | 2000 | `iteration_cap` | 1.72e-03 |
| **A** | **S2** | 43 | -1.1763 | -1.1132 | 0.0631 | -0.3339 | 2000 | `iteration_cap` | 1.01e-03 |
| **A** | **S2** | 44 | -1.1674 | -1.1237 | 0.0437 | -0.3436 | 2000 | `iteration_cap` | 8.61e-04 |
| **A** | **S2** | 45 | -1.1645 | -1.1835 | 0.0190 | -0.2841 | 2000 | `iteration_cap` | 7.40e-04 |
| **A** | **S2** | 46 | -1.2080 | -1.1866 | 0.0214 | -0.3276 | 2000 | `iteration_cap` | 5.91e-04 |
| **B** | **S2** | 42 | -2.1334 | -2.3493 | 0.2158 | -0.1474 | 2000 | `iteration_cap` | 4.95e-03 |
| **B** | **S2** | 43 | -2.0485 | -2.5253 | 0.4768 | -0.1846 | 2000 | `iteration_cap` | 3.91e-03 |
| **B** | **S2** | 44 | -1.8386 | -2.5045 | 0.6659 | 0.0073 | 2000 | `iteration_cap` | 5.12e-03 |
| **B** | **S2** | 45 | -1.8566 | -2.4667 | 0.6102 | -0.1223 | 2000 | `iteration_cap` | 3.36e-03 |
| **B** | **S2** | 46 | -2.1616 | -2.5453 | 0.3837 | -0.1536 | 2000 | `iteration_cap` | 5.74e-03 |
| **A** | **S3** | 42 | 0.8852 | 0.9127 | 0.0275 | -0.3106 | 2000 | `iteration_cap` | 1.38e-03 |
| **A** | **S3** | 43 | 0.8608 | 0.8738 | 0.0130 | -0.2131 | 2000 | `iteration_cap` | 8.84e-04 |
| **A** | **S3** | 44 | 0.9121 | 0.9867 | 0.0746 | -0.1959 | 2000 | `iteration_cap` | 1.89e-03 |
| **A** | **S3** | 45 | 0.8596 | 0.7295 | 0.1300 | -0.1945 | 2000 | `iteration_cap` | 6.13e-04 |
| **A** | **S3** | 46 | 0.9669 | 0.9829 | 0.0161 | -0.1692 | 2000 | `iteration_cap` | 3.02e-03 |

## 5. Step 4 Decision Rules (C0–C5)

### C0 Convergence

| Cell | Label | Converged Seeds | Early Stopped (< max_epochs) | β Settled (<0.05 over 10 ep) |
| :---: | :---: | :---: | :---: | :---: |
| **A-S0** | `CONVERGED` | 5/5 | 5/5 | 5/5 |
| **A-S1** | `CONVERGED` | 5/5 | 5/5 | 5/5 |
| **A-S2** | `CONVERGED` | 5/5 | 5/5 | 5/5 |
| **A-S3** | `BETA_NOT_SETTLED` | 3/5 | 5/5 | 3/5 |
| **A_T-S0** | `CONVERGED` | 5/5 | 5/5 | 5/5 |
| **A_T-S1** | `CONVERGED` | 5/5 | 5/5 | 5/5 |
| **A_T-S2** | `CONVERGED` | 5/5 | 5/5 | 5/5 |
| **A_T-S3** | `CONVERGED` | 5/5 | 5/5 | 5/5 |
| **B-S0** | `CONVERGED` | 5/5 | 5/5 | 5/5 |
| **B-S2** | `BETA_NOT_SETTLED` | 0/5 | 5/5 | 0/5 |

### C1 Training Reaches Optimum

- **A-S2:** `REACHES_OPTIMUM` — 5/5 seeds within 0.2 of free refit (mean |Δβ| = `0.0356` ± `0.0182`).
- **B-S2:** _Not applied (C0: BETA_NOT_SETTLED)_ — 0/5 seeds within 0.2 of free refit (mean |Δβ| = `0.4705` ± `0.1803`).
- **A-S3:** _Not applied (C0: BETA_NOT_SETTLED)_ — 5/5 seeds within 0.2 of free refit (mean |Δβ| = `0.0522` ± `0.0500`).

### C2 Agreement with Previous Refit

- **A-S2:** `CONSISTENT_A` — seed-mean β̂ = `-1.1537` ± `0.0593` (95% CI `[-1.2273, -1.0800]`; interval `[-1.3, -0.7]`).
- **B-S2:** _Not applied (C0: BETA_NOT_SETTLED)_ — seed-mean β̂ = `-2.0077` ± `0.1521` (95% CI `[-2.1966, -1.8188]`; interval `[-2.6, -1.9]`).

### C3 Null Controls

- **A-S0:** `NULL_VIOLATED` — seed-mean β̂ = `0.0138` ± `0.0085` (95% CI `[0.0032, 0.0243]`).
- **A-S1:** `NULL_VIOLATED` — seed-mean β̂ = `0.0376` ± `0.0112` (95% CI `[0.0236, 0.0515]`).
- **B-S0:** `NULL_VIOLATED` — seed-mean β̂ = `0.0171` ± `0.0088` (95% CI `[0.0062, 0.0280]`).

### C4 Sign Reversal

- **A-S3:** _Not applied (C0: BETA_NOT_SETTLED)_ — seed-mean β̂ = `0.8969` ± `0.0446` (95% CI `[0.8415, 0.9523]`).

### C5 Matched Comparison (Arm A vs Arm A_T, Paired by Seed)

- **Scenario S2** (`DTR_BETTER_SURFACE`):
  - `surface_rmse_feasible`: A=0.1179, A_T=0.2544, Δ(A − A_T) = `-0.1365` (95% t-CI `[-0.1449, -0.1282]`, p=`1.4196e-06`)
  - `inter_bce`: A=0.2917, A_T=0.3239, Δ(A − A_T) = `-0.0321` (95% t-CI `[-0.0396, -0.0246]`, p=`2.8615e-04`)
  - `all_auroc`: A=0.7640, A_T=0.7617, Δ(A − A_T) = `0.0022` (95% t-CI `[-0.0004, 0.0048]`, p=`7.4678e-02`)
  - `all_auprc`: A=0.5865, A_T=0.5782, Δ(A − A_T) = `0.0083` (95% t-CI `[0.0043, 0.0123]`, p=`4.4470e-03`)
- **Scenario S3** (`DTR_BETTER_SURFACE`):
  - `surface_rmse_feasible`: A=0.1351, A_T=0.2313, Δ(A − A_T) = `-0.0962` (95% t-CI `[-0.1016, -0.0908]`, p=`1.0154e-06`)
  - `inter_bce`: A=0.3861, A_T=0.4043, Δ(A − A_T) = `-0.0182` (95% t-CI `[-0.0215, -0.0149]`, p=`1.0494e-04`)
  - `all_auroc`: A=0.7381, A_T=0.7359, Δ(A − A_T) = `0.0022` (95% t-CI `[0.0012, 0.0032]`, p=`3.3019e-03`)
  - `all_auprc`: A=0.5405, A_T=0.5337, Δ(A − A_T) = `0.0068` (95% t-CI `[0.0046, 0.0090]`, p=`1.0580e-03`)

## 6. Figures

- [beta_trajectories_s2.png](file:///home/suraj/Git/Age-conditioned-pediatric-EHR/artifacts/g10_step1_convergence/figures/beta_trajectories_s2.png)
- [loss_curves.png](file:///home/suraj/Git/Age-conditioned-pediatric-EHR/artifacts/g10_step1_convergence/figures/loss_curves.png)
- [profile_curves.png](file:///home/suraj/Git/Age-conditioned-pediatric-EHR/artifacts/g10_step1_convergence/figures/profile_curves.png)

## 7. Deviations from Protocol

- Step 1/2 training runs (50 jobs) executed at commit `9c52c11e8444a4a2130dbab0db2e6dcfc13a9391` on CPU (12 workers); Step 3 refits and S2 profile grids executed at commit `6aa0e2a4f5abdb9e25b459b7f2f981a3e128be6b` on `AMD Radeon AI PRO R9700` GPU (`cuda`, 1 worker, after adding `--device` support to `run_refit_and_profile.py` with no changes to model, data, configs, or training code).
