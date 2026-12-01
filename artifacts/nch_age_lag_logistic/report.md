# Task N01: Age × Lag Interaction in NCH Diagnosis Recurrence (Model-Free Check)

## Decision Outcome

**Outcome A (interaction present).** 6 of 20 selected CCS diagnosis families satisfy every criterion of the decision rule. Sign pattern among clear families: **mixed signs** (5 positive $\gamma$ [slower decay in older children, $\beta_{\mathrm{DTR}} < 0$] vs. 1 negative $\gamma$ [faster decay in older children, $\beta_{\mathrm{DTR}} > 0$]). The pooled heterogeneous Wald test strongly rejects equal $\gamma_k$ across families ($\chi^2 = 113.97$, $\text{df} = 19$, $p = 1.472e-15$), while the pooled shared $\gamma$ is attenuated toward zero ($\hat{\gamma}_{\text{shared}} = +0.0436$, 95% CI $[+0.0149, +0.0722]$, $p = 0.002871$). Together, mixed signs, a rejected heterogeneity Wald test, and a small/attenuated shared γ indicate **partial cancellation across diagnosis families**. Next step: DTR with a separate beta per family group.

---

## 1. Stage-2 Data Definitions & Cohort Verification (Step 0)

- **Code vocabulary:** Frozen MIMIC Stage-1 vocabulary (`data/processed/code_vocab.json`, $|V| = 30{,}635$ plus `UNK` at index $30{,}635$). Within NCH diagnoses (`canonical_events_clean.parquet`), raw events are `ICD10` ($996{,}560$ total, $66.8\%$) and `ICD9` ($495{,}890$ total, $33.2\%$), rolled up via PheWAS v1.2 into `PHE_*` tokens ($57.6\%$ of train shard events), unmapped vocab codes `ICD10_*` ($27.4\%$) / `ICD9_*` ($4.8\%$), and `UNK` ($10.2\%$, excluded from target vectors).
- **Target visit & prediction cutoff $t^*$:** Each forecast window corresponds to `(patient, visit_k)` predicting next chronological pre-sleep-study `encounter_id` $V_{k+1}$, with `target_time` $= \min(\text{event\_time} \in V_{k+1})$. Historical input events are all diagnosis events strictly before `target_time` (`event_time < target_time`). Matching `baselines/mimic/encounter_batch.py` (`tokens_to_encounter_batch`), the prediction cutoff $t^*$ is `t_last`, the timestamp of the last historical event strictly before `target_time` (`days_to_target_visit = target_time - t* > 0`).
- **Age at $t^*$:** `age_at_event_days / 365.25` evaluated at $t^*$ (`age_years` $\in [0, 18)$ across every window; $z = (a - 9)/9$).
- **Lag $\Delta t$:** `days_since_last = t* - t_last_family_occurrence` ($\ge 0$ days from the most recent prior occurrence of the family up to $t^*$), transformed via $\tau = \log(1 + \Delta t_{\text{days}} / 7)$.
- **Cohort & split reconciliation (3,475 vs. 3,420):**
  - Total pediatric first-study cohort (`splits_report.json`): **3,475** patients (train=2,433, val=522, test=520).
  - Excluded before tensorization: **55** patients with $<2$ pre-index diagnosis encounters (3 with 0 pre-index diagnosis events and 52 with 1 pre-index diagnosis encounter).
  - Written to `diagnoses_only` tensorized shards: **3,420** patients (train=2,397, val=512, test=511; zero overlap).
  - Forecast windows: train=137,405 valid (137,714 upper bound), val=33,256 valid (33,321 upper bound), test=28,147 valid (28,215 upper bound).
  - Active target codes in DTR-C test evaluation (`>=5` test positives): **1,172**.
- **Note on full vs. 256-token history:** DTR-C's `NCHForecastDataset` uses `max_seq_len=256`, which truncates older history in ~50% of windows. This model-free analysis uses each window's full strict-past history before `target_time` so `history_span_days` and `prior_count` are unattenuated.

---

## 2. Diagnosis Family Grouping & Selection (Step 1)

- **Grouping:** HCUP Single-Level Clinical Classifications Software (CCS) using the repository's existing tables (`data/processed/mappings/ccs_dx_icd10cm_2019_1.zip` for ICD-10-CM and `Single_Level_CCS_2015.zip` for ICD-9-CM).
- **Event coverage:** 1,059,298 / 1,063,639 pre-index diagnosis events mapped (**99.59%**); **4,341 (0.41%)** dropped (redacted, IMO local, or unmapped codes). Shard-to-parquet 1-to-1 verification mismatches: **0**.
- **Data integrity checks (Step 2):** `min(days_since_last) = 0.000000` ($\ge 0$), `min(days_to_target_visit) = 0.000694` ($> 0$), `min(prior_count) = 1` ($\ge 1$), `age_years` $\in [0.000, 17.977]$, target leakage violations = **0**. Total rows cached: **1,908,898**.

### Selected Top 20 CCS Families (Train + Val)

| Rank | CCS ID | Family Label | Eligible Windows | Positives | Outcome Rate | Positive Patients |
| :---: | :---: | :--- | ---: | ---: | ---: | ---: |
| 1 | `CCS_58` | Other nutritional; endocrine; and metabolic disorders | 125,370 | 28,537 | 22.76% | 1,392 |
| 2 | `CCS_217` | Other congenital anomalies | 86,975 | 25,630 | 29.47% | 733 |
| 3 | `CCS_654` | Developmental disorders | 92,251 | 22,384 | 24.26% | 814 |
| 4 | `CCS_254` | Rehabilitation care; fitting of prostheses; and adjustment of devices | 63,539 | 15,294 | 24.07% | 304 |
| 5 | `CCS_95` | Other nervous system disorders | 99,705 | 14,268 | 14.31% | 833 |
| 6 | `CCS_259` | Residual codes; unclassified | 125,071 | 13,882 | 11.10% | 2,145 |
| 7 | `CCS_155` | Other gastrointestinal disorders | 111,903 | 12,596 | 11.26% | 1,083 |
| 8 | `CCS_133` | Other lower respiratory disease | 124,810 | 12,291 | 9.85% | 1,970 |
| 9 | `CCS_82` | Paralysis | 28,280 | 10,794 | 38.17% | 148 |
| 10 | `CCS_83` | Epilepsy; convulsions | 42,149 | 8,979 | 21.30% | 316 |
| 11 | `CCS_134` | Other upper respiratory disease | 100,237 | 8,099 | 8.08% | 1,151 |
| 12 | `CCS_128` | Asthma | 52,053 | 7,645 | 14.69% | 539 |
| 13 | `CCS_94` | Other ear and sense organ disorders | 90,036 | 7,553 | 8.39% | 851 |
| 14 | `CCS_652` | Attention-deficit conduct and disruptive behavior disorders | 40,253 | 7,450 | 18.51% | 532 |
| 15 | `CCS_126` | Other upper respiratory infections | 113,578 | 6,731 | 5.93% | 1,261 |
| 16 | `CCS_655` | Disorders usually diagnosed in infancy childhood or adolescence | 26,131 | 6,666 | 25.51% | 227 |
| 17 | `CCS_257` | Other aftercare | 117,609 | 6,572 | 5.59% | 1,039 |
| 18 | `CCS_211` | Other connective tissue disease | 67,067 | 5,579 | 8.32% | 492 |
| 19 | `CCS_213` | Cardiac and circulatory congenital anomalies | 46,371 | 5,409 | 11.66% | 294 |
| 20 | `CCS_255` | Administrative/social admission | 91,736 | 5,352 | 5.83% | 871 |

---

## 3. Primary, Pooled, and Sensitivity Model Results (Train + Val, Step 3)

### 3a. Sanity Check & Per-Family Primary Models (`y ~ z + tau + z:tau + log1p(prior_count)`)

- **Recency sanity check:** **20 / 20** selected families have a negative main effect of $\tau$ (`beta_tau < 0`), confirming strong recency recurrence.
- **Sign mapping to DTR:** In DTR, $\beta < 0$ (slower decay in older children, Scenario S2) flattens the negative $\tau$ slope at higher $z$, appearing here as **$\gamma > 0$**. Conversely, $\gamma < 0$ corresponds to $\beta > 0$ (faster decay in older children, Scenario S3).

| Family | $\hat{\beta}_\tau$ | $\hat{\gamma}$ (`z:tau`) | Cluster SE | Cluster 95% CI | Cluster p | BH q | Bootstrap 95% CI | Spline Wald p | $\Delta_{16-2}$ Drop (pp) [Boot CI] | Clear? |
| :--- | ---: | ---: | ---: | :---: | ---: | ---: | :---: | ---: | :---: | :---: |
| `CCS_58` (Other nutritional, endocr…) | -0.5859 | +0.1047 | 0.0368 | [+0.0326, +0.1768] | 0.004443 | 0.01481 | [+0.0321, +0.1777] | 0.0003249 | -2.72 [-5.17, -0.37] | **YES** |
| `CCS_217` (Other congenital anomalies) | -0.6937 | +0.1581 | 0.0393 | [+0.0811, +0.2351] | 5.707e-05 | 0.001141 | [+0.0773, +0.2342] | 1.811e-08 | -7.76 [-10.62, -5.09] | **YES** |
| `CCS_654` (Developmental disorders) | -0.7199 | +0.0210 | 0.0471 | [-0.0713, +0.1133] | 0.656 | 0.656 | [-0.0767, +0.1124] | 0.07801 | -2.25 [-5.05, +0.56] | No |
| `CCS_254` (Rehabilitation care, fitt…) | -1.4665 | -0.1327 | 0.0882 | [-0.3055, +0.0402] | 0.1324 | 0.1766 | [-0.3459, +0.0157] | 0.0008172 | -3.78 [-7.64, -0.30] | No |
| `CCS_95` (Other nervous system diso…) | -0.7411 | -0.0636 | 0.0398 | [-0.1416, +0.0144] | 0.1098 | 0.1569 | [-0.1437, +0.0152] | 0.004831 | +5.71 [+3.26, +8.33] | No |
| `CCS_259` (Residual codes, unclassif…) | -0.3795 | +0.0269 | 0.0219 | [-0.0160, +0.0698] | 0.2188 | 0.2432 | [-0.0148, +0.0728] | 0.4128 | +2.27 [+0.76, +3.74] | No |
| `CCS_155` (Other gastrointestinal di…) | -0.4672 | +0.0764 | 0.0267 | [+0.0241, +0.1287] | 0.004205 | 0.01481 | [+0.0262, +0.1261] | 0.0166 | -3.36 [-4.60, -2.20] | **YES** |
| `CCS_133` (Other lower respiratory d…) | -0.4186 | +0.0131 | 0.0280 | [-0.0419, +0.0680] | 0.6411 | 0.656 | [-0.0433, +0.0651] | 0.2998 | -1.01 [-2.59, +0.78] | No |
| `CCS_82` (Paralysis) | -0.6766 | +0.1326 | 0.0978 | [-0.0590, +0.3242] | 0.1749 | 0.2075 | [-0.0401, +0.3388] | 0.04259 | -3.26 [-12.30, +3.76] | No |
| `CCS_83` (Epilepsy, convulsions) | -0.7702 | +0.1317 | 0.0571 | [+0.0198, +0.2435] | 0.02106 | 0.05264 | [+0.0178, +0.2437] | 0.001426 | +2.06 [-1.92, +5.70] | No |
| `CCS_134` (Other upper respiratory d…) | -0.4316 | +0.0504 | 0.0373 | [-0.0227, +0.1235] | 0.1764 | 0.2075 | [-0.0159, +0.1229] | 0.07578 | -2.59 [-4.22, -0.88] | No |
| `CCS_128` (Asthma) | -0.5998 | +0.1505 | 0.0452 | [+0.0620, +0.2390] | 0.0008644 | 0.004322 | [+0.0587, +0.2409] | 0.0009529 | -6.83 [-9.72, -3.94] | **YES** |
| `CCS_94` (Other ear and sense organ…) | -0.5235 | -0.0779 | 0.0429 | [-0.1620, +0.0062] | 0.0695 | 0.1305 | [-0.1590, +0.0050] | 0.0596 | -1.58 [-3.14, +0.11] | No |
| `CCS_652` (Attention-deficit conduct…) | -0.7351 | +0.1861 | 0.0539 | [+0.0805, +0.2918] | 0.0005525 | 0.003683 | [+0.0797, +0.2812] | 0.009197 | +1.52 [-2.24, +5.16] | No |
| `CCS_126` (Other upper respiratory i…) | -0.3637 | -0.0468 | 0.0268 | [-0.0992, +0.0057] | 0.08073 | 0.1305 | [-0.0983, +0.0051] | 0.007545 | -1.42 [-2.41, -0.32] | No |
| `CCS_655` (Disorders usually diagnos…) | -0.8942 | +0.1955 | 0.0882 | [+0.0227, +0.3683] | 0.02657 | 0.05904 | [+0.0281, +0.3846] | 0.08437 | +1.66 [-2.79, +6.04] | No |
| `CCS_257` (Other aftercare) | -0.3579 | -0.1046 | 0.0298 | [-0.1630, -0.0461] | 0.0004531 | 0.003683 | [-0.1596, -0.0462] | 0.01054 | +1.66 [+0.38, +2.99] | **YES** |
| `CCS_211` (Other connective tissue d…) | -0.6944 | +0.0992 | 0.0576 | [-0.0136, +0.2121] | 0.08482 | 0.1305 | [-0.0070, +0.2146] | 0.1205 | -0.43 [-2.08, +1.26] | No |
| `CCS_213` (Cardiac and circulatory c…) | -0.6710 | +0.1348 | 0.0558 | [+0.0255, +0.2442] | 0.01566 | 0.04473 | [+0.0249, +0.2454] | 2.444e-06 | -2.31 [-5.81, +1.91] | **YES** |
| `CCS_255` (Administrative/social adm…) | -0.3857 | +0.0785 | 0.0452 | [-0.0100, +0.1670] | 0.08227 | 0.1305 | [-0.0107, +0.1818] | 6.218e-14 | -3.19 [-4.49, -1.98] | No |

### 3b. Pooled Models (Test for Cancellation)

- **Shared pooled model (1 common `z:tau`):** $\hat{\gamma}_{\text{shared}} = +0.04356$ (cluster SE $= 0.01461$, cluster 95% CI $[+0.01492, +0.07220]$, $p = 0.002871$; 1000-rep patient bootstrap 95% CI $[+0.01530, +0.07164]$).
- **Heterogeneous pooled model (family-specific `z:tau`):** Cluster-robust Wald test of $H_0: \gamma_1 = \dots = \gamma_{20}$: $\chi^2 = 113.97$ ($\text{df} = 19$, $p = 1.472e-15$).

### 3c. Sensitivity Summary & Detectability Bounds

| Family | 3c.1 Covariates $\hat{\gamma}$ (p) | 3c.3 1-Win/Pat $\hat{\gamma}$ (p) | Same Sign & Sig across 3c.1 / 3c.3? | Detectability: $\Delta_{16-2}$ Drop Bounds (pp) from Cluster CI |
| :--- | :---: | :---: | :---: | :---: |
| `CCS_58` | +0.0643 (0.0749) | +0.1125 (0.138) | False / False | CI excludes 0 |
| `CCS_217` | +0.1061 (0.0021) | -0.3676 (0.0373) | True / False | CI excludes 0 |
| `CCS_654` | -0.0129 (0.758) | -0.0798 (0.608) | False / False | [-0.94, -3.55] pp |
| `CCS_254` | -0.0909 (0.265) | +0.4282 (0.276) | True / False | [+1.26, -8.74] pp |
| `CCS_95` | -0.0436 (0.22) | -0.0301 (0.796) | True / True | [+6.77, +4.62] pp |
| `CCS_259` | +0.0215 (0.264) | +0.1630 (0.00615) | True / False | [+1.98, +2.53] pp |
| `CCS_155` | +0.0879 (4.84e-05) | +0.0551 (0.643) | True / False | CI excludes 0 |
| `CCS_133` | -0.0132 (0.634) | +0.0494 (0.417) | False / True | [-1.11, -0.91] pp |
| `CCS_82` | +0.1433 (0.0888) | +0.5224 (0.0774) | True / True | [-1.87, -5.25] pp |
| `CCS_83` | +0.1026 (0.0598) | -0.0699 (0.77) | False / False | CI excludes 0 |
| `CCS_134` | -0.0154 (0.662) | -0.1101 (0.289) | False / False | [-2.56, -2.60] pp |
| `CCS_128` | +0.1108 (0.00335) | +0.1523 (0.301) | True / False | CI excludes 0 |
| `CCS_94` | -0.0326 (0.281) | -0.3099 (0.0249) | True / False | [-1.29, -1.79] pp |
| `CCS_652` | +0.1338 (0.0111) | +0.2809 (0.134) | True / False | CI excludes 0 |
| `CCS_126` | -0.0882 (0.000203) | -0.0722 (0.517) | False / True | [-1.55, -1.26] pp |
| `CCS_655` | +0.1813 (0.0225) | +0.1500 (0.53) | True / False | CI excludes 0 |
| `CCS_257` | -0.1009 (0.000329) | +0.0215 (0.878) | True / False | CI excludes 0 |
| `CCS_211` | +0.0551 (0.306) | -0.0305 (0.872) | True / False | [+0.38, -1.30] pp |
| `CCS_213` | +0.1457 (0.000375) | +0.2454 (0.221) | True / False | CI excludes 0 |
| `CCS_255` | -0.0748 (0.0368) | +0.4861 (0.000485) | False / False | [-3.23, -3.11] pp |

---

## 4. Test-Split Replication & Figures (Step 4)

All 6 families meeting the decision rule on `train+val` preserve the exact same sign on the held-out `test` split (511 patients; e.g., `CCS_213` $p=0.0512$, `CCS_217` $p=0.0859$, `CCS_128` $p=0.1138$, `CCS_257` $p=0.1535$), though none individually exclude $0$ at $p<0.05$ on `test` due to ~6× smaller sample size. Across all 20 families, 4 non-clear families (`CCS_133`, `CCS_83`, `CCS_134`, `CCS_655`) show significant positive $\gamma$ on `test`.

| Family | Clear on Train+Val? | Test n | Test Pos | Train+Val $\hat{\gamma}$ | Test $\hat{\gamma}$ (Cluster 95% CI) | Test p | Replicates? |
| :--- | :---: | ---: | ---: | ---: | :---: | ---: | :---: |
| `CCS_58` | YES | 20,221 | 4,887 | +0.1047 | +0.0760 [-0.0424, +0.1944] | 0.2084 | No |
| `CCS_217` | YES | 14,522 | 4,188 | +0.1581 | +0.1611 [-0.0227, +0.3449] | 0.08587 | No |
| `CCS_654` | No | 13,986 | 3,442 | +0.0210 | +0.1064 [-0.0881, +0.3008] | 0.2838 | No |
| `CCS_254` | No | 10,292 | 1,996 | -0.1327 | -0.0335 [-0.4900, +0.4231] | 0.8857 | No |
| `CCS_95` | No | 16,319 | 2,175 | -0.0636 | -0.0498 [-0.2132, +0.1136] | 0.5501 | No |
| `CCS_259` | No | 20,681 | 2,830 | +0.0269 | +0.0295 [-0.1070, +0.1660] | 0.6721 | No |
| `CCS_155` | YES | 18,037 | 2,127 | +0.0764 | +0.0427 [-0.0659, +0.1513] | 0.4408 | No |
| `CCS_133` | No | 20,080 | 2,188 | +0.0131 | +0.1219 [+0.0353, +0.2085] | 0.005776 | **YES** |
| `CCS_82` | No | 4,161 | 1,606 | +0.1326 | +0.3285 [-0.1387, +0.7957] | 0.1682 | No |
| `CCS_83` | No | 7,548 | 1,809 | +0.1317 | +0.2684 [+0.0145, +0.5223] | 0.03824 | **YES** |
| `CCS_134` | No | 16,443 | 1,601 | +0.0504 | +0.1771 [+0.0655, +0.2887] | 0.001868 | **YES** |
| `CCS_128` | YES | 7,861 | 1,258 | +0.1505 | +0.1322 [-0.0317, +0.2960] | 0.1138 | No |
| `CCS_94` | No | 13,804 | 1,172 | -0.0779 | +0.0732 [-0.0886, +0.2351] | 0.3752 | No |
| `CCS_652` | No | 5,603 | 1,203 | +0.1861 | +0.1445 [-0.0899, +0.3789] | 0.227 | No |
| `CCS_126` | No | 18,732 | 1,152 | -0.0468 | +0.0186 [-0.0997, +0.1369] | 0.7583 | No |
| `CCS_655` | No | 3,033 | 492 | +0.1955 | +0.5158 [+0.2602, +0.7713] | 7.618e-05 | **YES** |
| `CCS_257` | YES | 18,822 | 1,064 | -0.1046 | -0.0737 [-0.1749, +0.0275] | 0.1535 | No |
| `CCS_211` | No | 10,804 | 927 | +0.0992 | +0.0506 [-0.2129, +0.3141] | 0.7068 | No |
| `CCS_213` | YES | 7,844 | 883 | +0.1348 | +0.2445 [-0.0013, +0.4903] | 0.05118 | No |
| `CCS_255` | No | 14,981 | 865 | +0.0785 | +0.1715 [-0.0172, +0.3602] | 0.07486 | No |

### Generated Figures

- [Forest plot of γ by family](file:///home/suraj/Git/Age-conditioned-pediatric-EHR/artifacts/nch_age_lag_logistic/figures/forest_gamma_by_family.png)
- [Predicted P(y) vs. lag for top 6 |γ| families](file:///home/suraj/Git/Age-conditioned-pediatric-EHR/artifacts/nch_age_lag_logistic/figures/predicted_prob_vs_lag_top6.png)
- [Empirical recurrence grid heatmaps for top 6 |γ| families](file:///home/suraj/Git/Age-conditioned-pediatric-EHR/artifacts/nch_age_lag_logistic/figures/empirical_grid_heatmaps_top6.png)

---

## 5. Caveats & Limitations

- **Observational EHR data:** This analysis is purely observational; recurrence of a diagnosis code reflects clinical coding, billing, and follow-up visit patterns rather than biological disease persistence alone.
- **Age-dependent visit cadence:** Outpatient visit frequency and inter-visit intervals vary with developmental age (e.g., frequent infant well-child/acute visits vs. sparser adolescent specialty follow-ups), which can shape lag distributions and unmeasured confounding.
- **Residual/administrative CCS groups:** The top 20 families selected strictly by positive count include both specific clinical conditions (e.g., Asthma, Epilepsy, ADHD/conduct, Congenital anomalies, Acute URI, Otitis media) and administrative/aftercare categories (`CCS_254`, `CCS_255`, `CCS_257`, `CCS_259`).
- **Sequence truncation in DTR-C:** DTR-C's Stage-2 loader truncates to `max_seq_len=256` tokens (`max_encounters=64`), whereas this model-free check evaluates full strict-past history; truncation attenuates long-lag interaction signal in heavy-utilization patients.
