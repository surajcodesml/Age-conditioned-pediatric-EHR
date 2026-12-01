# Gen 10 Shared-Gate Diagnostic Experiment Report (`g10_shared_gate_test`)

## 1. Provenance & Integrity Verification

- **Git Commit:** `56207b74d6794cfcc21056b077407d724184a1ea`
- **Reference Phase 0 Config (`r0`):** `configs/gen9/r0.yaml` (SHA-256: `bb4fcbdebdd34cfec61fc685afe26a8796041bd568858ac39550dafde2206aeb`)
- **Arm A Config:** `configs/g10_shared_gate_test/arm_a.yaml` (SHA-256: `53072c40bbab230a2d63f8a397b90e7afa1268bc966d38db4b01ef79f1547bec`)
- **Arm B Config:** `configs/g10_shared_gate_test/arm_b.yaml` (SHA-256: `dbbabd993fbe7af82a1080e6637e4aa9258afe65f6ea3f65551b49012f65a1ad`)
- **Canonical S2 Data Files:**
  - `synthetic_age_temporal/outputs/data/seed20260922/controlled/S2/examples.parquet`: `9388d9df18b3b668392e96730c6fb63b3985da9436df605934b05107c3f04d00`
  - `synthetic_age_temporal/outputs/data/seed20260922/controlled/S2/labels.npz`: `cb7b171a834a96c3247cfc1bfdf204951caa54966f8750df4ba363faa855794e`
  - `synthetic_age_temporal/outputs/data/seed20260922/controlled/S2/meta.json`: `6c7c7f286a4d928222813763a0d802dbb57eff72dd9b5e9bb261e43f4cc15044`
  - `synthetic_age_temporal/outputs/data/seed20260922/controlled/S2/target_specs.json`: `8129c08dcb2127ad3f6321e19ac2343c2bad6f2d17e781c9c37e908938477f91`
- **Canonical S0 Data Files:**
  - `synthetic_age_temporal/outputs/data/seed20260922/controlled/S0/examples.parquet`: `c3ad701a31fd38dd4624553c41bd915913338716841b1c233d7f2da61379fab0`
  - `synthetic_age_temporal/outputs/data/seed20260922/controlled/S0/labels.npz`: `446fd2752bb09f26bb9782d5d0e95bb66393e84dbef98b3db98329ce61b71ae4`
  - `synthetic_age_temporal/outputs/data/seed20260922/controlled/S0/meta.json`: `94b187ebc0f5bd3422b23fafb2be90303a9e4c7d3cc63e31995a11fc2393ed83`
  - `synthetic_age_temporal/outputs/data/seed20260922/controlled/S0/target_specs.json`: `a422bcb1910fc2226711f6f6f0f3d7262cfa202bb376de3c61aa2b7278299665`
- **Rule 4 Check (`β = 0.0` at step 0 across all 20 runs):** `True`

## 2. Preflight Summary (from Run Manifests & `preflight.md`)

- See full preflight record in [preflight.md](file:///home/suraj/Git/Age-conditioned-pediatric-EHR/artifacts/g10_shared_gate_test/preflight.md).
- **Optimizer:** `AdamW` (`use_e1_temporal_group: False`).
- **Warmup Phase (epochs 1..2):** `beta.requires_grad = False`.
  - Group 0 (`base_params`): `lr=0.0003`, `weight_decay=0.01`, 16 tensors (59264 params)
  - Group 1 (`temp_params_warmup`): `lr=0.001`, `weight_decay=0.0`, 1 tensors (1 params)
- **Unfreeze Phase (epochs 3..10):** `beta.requires_grad = True`.
  - Group 0 (`base_params`): `lr=0.0003`, `weight_decay=0.01`, 16 tensors (59264 params: content_query, bias, encounter_encoder.code_emb.weight, encounter_encoder.attn_net.0.weight, ...)
  - Group 1 (`temp_params`): `lr=0.001`, `weight_decay=0.0`, 2 tensors (2 params: theta0, beta)
- **Early Stopping:** `patience=3`, `min_epochs=5`, `max_epochs=10`, strict `val_bce < best_val_bce` on the arm's loss mask.
- **Interaction Targets:** indices `[0, 1, 2, 3, 4, 5, 6, 7]`.

## 3. Step 2 Summary Table (Test Split, Interaction Targets, Mean ± SD across 5 Seeds)

| Arm | Scenario | β̂ | θ̂0 | log RR | log RR bias | Feasible RMSE | CF-RMSE (age / lag) | Inter. AUROC | Inter. AUPRC | Inter. BCE | Gate-Shuffle ΔBCE | β=0 ΔBCE | Selected Epoch |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **A** | **S2** | -0.1411 ± 0.1077 | -0.1358 ± 0.0113 | -0.2030 ± 0.1543 | 2.9148 ± 0.1543 | 0.2490 ± 0.0107 | 0.2501 ± 0.0107 / 0.2498 ± 0.0108 | 0.8711 ± 0.0162 | 0.7465 ± 0.0286 | 0.3729 ± 0.0203 | 0.0045 ± 0.0037 | 0.0041 ± 0.0034 | 10.00 ± 0.00 |
| **A** | **S0** | -0.0129 ± 0.0207 | -0.0796 ± 0.0045 | -0.0175 ± 0.0280 | -0.0175 ± 0.0280 | 0.0477 ± 0.0011 | 0.0478 ± 0.0011 / 0.0479 ± 0.0010 | 0.8242 ± 0.0065 | 0.6737 ± 0.0097 | 0.4134 ± 0.0062 | 0.0000 ± 0.0000 | -0.0000 ± 0.0001 | 10.00 ± 0.00 |
| **B** | **S2** | -0.2170 ± 0.0843 | -0.1745 ± 0.0262 | -0.3151 ± 0.1209 | 2.8027 ± 0.1209 | 0.2387 ± 0.0096 | 0.2399 ± 0.0096 / 0.2396 ± 0.0096 | 0.8749 ± 0.0079 | 0.7594 ± 0.0167 | 0.3651 ± 0.0098 | 0.0067 ± 0.0031 | 0.0059 ± 0.0027 | 10.00 ± 0.00 |
| **B** | **S0** | 0.0018 ± 0.0182 | -0.0678 ± 0.0124 | 0.0024 ± 0.0242 | 0.0024 ± 0.0242 | 0.0454 ± 0.0021 | 0.0455 ± 0.0021 / 0.0456 ± 0.0022 | 0.8272 ± 0.0041 | 0.6823 ± 0.0068 | 0.4092 ± 0.0049 | -0.0000 ± 0.0000 | -0.0000 ± 0.0000 | 10.00 ± 0.00 |

### Paired Difference on S2 (Arm B − Arm A across Seeds 42–46)

- **Mean Δβ̂ (Arm B − Arm A):** `-0.0759` (SD `0.0608`), 95% t-CI `[-0.1514, -0.0004]`, paired t = `-2.7893`, p = `4.9345e-02`

## 4. Step 3 Profile Diagnostic Summary (S2 Checkpoints, Float64 L-BFGS)

### 4.1 Mean Slice vs Profile BCE Across β Grid (5 Seeds)

| Arm | β | Slice Train (arm) | Slice Val (arm) | Profile Train (arm) | Profile Val (arm) | Profile Train (inter) | Profile Val (inter) | Profile θ̂0 | Mean L-BFGS Iter |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **A** | 0.00 | 0.481925 ± 0.006193 | 0.484339 ± 0.006045 | 0.444372 ± 0.002709 | 0.461951 ± 0.000334 | 0.302859 ± 0.004688 | 0.316229 ± 0.002281 | 0.0993 ± 0.0708 | 500.0 |
| **A** | -0.25 | 0.480590 ± 0.006690 | 0.483002 ± 0.006526 | 0.442151 ± 0.002302 | 0.459661 ± 0.001313 | 0.294512 ± 0.003245 | 0.308292 ± 0.001449 | 0.1589 ± 0.0804 | 500.0 |
| **A** | -0.50 | 0.480478 ± 0.007124 | 0.482929 ± 0.006952 | 0.441152 ± 0.002357 | 0.458965 ± 0.001941 | 0.288223 ± 0.003080 | 0.301877 ± 0.000882 | 0.1899 ± 0.0748 | 500.0 |
| **A** | -1.00 | 0.484002 ± 0.007837 | 0.486664 ± 0.007685 | 0.441005 ± 0.003257 | 0.458683 ± 0.001657 | 0.277172 ± 0.003609 | 0.288517 ± 0.002314 | 0.2280 ± 0.0611 | 500.0 |
| **A** | -1.50 | 0.491989 ± 0.008412 | 0.494940 ± 0.008311 | 0.441977 ± 0.002914 | 0.459792 ± 0.001371 | 0.269989 ± 0.002568 | 0.280127 ± 0.001979 | 0.2917 ± 0.0718 | 500.0 |
| **A** | -2.00 | 0.503246 ± 0.008869 | 0.506402 ± 0.008829 | 0.443797 ± 0.002642 | 0.461025 ± 0.001159 | 0.267132 ± 0.002501 | 0.275516 ± 0.001691 | 0.3520 ± 0.0723 | 500.0 |
| **A** | -2.50 | 0.516337 ± 0.009089 | 0.519554 ± 0.009099 | 0.446378 ± 0.002727 | 0.463144 ± 0.001099 | 0.267482 ± 0.002290 | 0.274621 ± 0.001702 | 0.4365 ± 0.0905 | 500.0 |
| **A** | -3.00 | 0.529816 ± 0.008904 | 0.532971 ± 0.008967 | 0.449206 ± 0.002623 | 0.465191 ± 0.000966 | 0.269908 ± 0.001725 | 0.275473 ± 0.002460 | 0.5036 ± 0.1054 | 500.0 |
| **B** | 0.00 | 0.367184 ± 0.006624 | 0.368056 ± 0.008384 | 0.298449 ± 0.003608 | 0.319152 ± 0.001581 | 0.298449 ± 0.003608 | 0.319152 ± 0.001581 | -0.2486 ± 0.0727 | 500.0 |
| **B** | -0.25 | 0.361155 ± 0.007043 | 0.361488 ± 0.008635 | 0.289443 ± 0.004234 | 0.311768 ± 0.003750 | 0.289443 ± 0.004234 | 0.311768 ± 0.003750 | -0.1048 ± 0.0921 | 500.0 |
| **B** | -0.50 | 0.356754 ± 0.007656 | 0.356632 ± 0.009045 | 0.283505 ± 0.004231 | 0.302979 ± 0.003604 | 0.283505 ± 0.004231 | 0.302979 ± 0.003604 | -0.0113 ± 0.0698 | 500.0 |
| **B** | -1.00 | 0.353342 ± 0.009647 | 0.352677 ± 0.010720 | 0.273546 ± 0.003562 | 0.289824 ± 0.002556 | 0.273546 ± 0.003562 | 0.289824 ± 0.002556 | 0.1464 ± 0.0787 | 500.0 |
| **B** | -1.50 | 0.356986 ± 0.012718 | 0.356230 ± 0.013710 | 0.268475 ± 0.003261 | 0.281472 ± 0.003320 | 0.268475 ± 0.003261 | 0.281472 ± 0.003320 | 0.3107 ± 0.0781 | 500.0 |
| **B** | -2.00 | 0.366617 ± 0.016701 | 0.366029 ± 0.017732 | 0.267709 ± 0.003081 | 0.275633 ± 0.003027 | 0.267709 ± 0.003081 | 0.275633 ± 0.003027 | 0.4746 ± 0.0891 | 500.0 |
| **B** | -2.50 | 0.380700 ± 0.021137 | 0.380308 ± 0.022198 | 0.268424 ± 0.003316 | 0.274181 ± 0.004257 | 0.268424 ± 0.003316 | 0.274181 ± 0.004257 | 0.6258 ± 0.0827 | 500.0 |
| **B** | -3.00 | 0.397484 ± 0.025251 | 0.397188 ± 0.026313 | 0.271259 ± 0.003096 | 0.276083 ± 0.003896 | 0.271259 ± 0.003096 | 0.276083 ± 0.003896 | 0.7611 ± 0.0634 | 500.0 |

### 4.2 Per-Seed Optimum Check & Free Refit (S2)

| Arm | Seed | Ckpt β̂ | Ckpt Train BCE | Profile(β̂) Train BCE | Profile(-2.5) Train BCE | Free-Refit β | Free-Refit Iter |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **A** | 42 | -0.2564 | 0.474105 | 0.439708 | 0.442507 | -1.0476 | 500 |
| **A** | 43 | -0.2147 | 0.474827 | 0.441409 | 0.445300 | -1.0388 | 500 |
| **A** | 44 | -0.1034 | 0.480664 | 0.444152 | 0.447365 | -0.9327 | 500 |
| **A** | 45 | -0.1520 | 0.484092 | 0.441919 | 0.446811 | -1.0067 | 500 |
| **A** | 46 | 0.0207 | 0.490925 | 0.449125 | 0.449906 | -0.9636 | 500 |
| **B** | 42 | -0.3322 | 0.355945 | 0.292786 | 0.266362 | -2.4184 | 500 |
| **B** | 43 | -0.2800 | 0.354988 | 0.287025 | 0.266447 | -2.2273 | 500 |
| **B** | 44 | -0.1407 | 0.358624 | 0.288569 | 0.266846 | -2.2412 | 500 |
| **B** | 45 | -0.1749 | 0.374006 | 0.294241 | 0.274196 | -2.1466 | 500 |
| **B** | 46 | -0.1571 | 0.365167 | 0.293096 | 0.268268 | -2.2775 | 500 |

## 5. Step 4 Decision Rules

- **R1 (Reproduction):** `REPRODUCTION_PASSED` — Arm A S2 mean β̂ = `-0.1411` (± `0.1077`, 95% CI `[-0.2749, -0.0074]`; required range `[-0.36, +0.07]`).
- **R2 (Shared Gate):** `SHARED_GATE_NOT_PRIMARY` — Arm B S2 mean β̂ = `-0.2170` (± `0.0843`, 95% CI `[-0.3217, -0.1123]`). Paired (Arm B − Arm A) = `-0.0759` (95% t-CI `[-0.1514, -0.0004]`).
- **R3 (Null Control, Arm A S0):** `NULL_OK` — mean β̂ = `-0.0129` (± `0.0207`, 95% CI `[-0.0386, 0.0128]`).
- **R3 (Null Control, Arm B S0):** `NULL_OK` — mean β̂ = `0.0018` (± `0.0182`, 95% CI `[-0.0208, 0.0244]`).
- **R4 (Optimum, Arm A S2):** `CHECKPOINT_IS_PREFERRED` — profile train BCE at β = -2.5 is lower than at profile(β̂) in `0/5` seeds (and lower than raw checkpoint BCE in `5/5` seeds); mean free-refit β = `-0.9979` ± `0.0491`.
- **R4 (Optimum, Arm B S2):** `BETTER_OPTIMUM_EXISTS` — profile train BCE at β = -2.5 is lower than at profile(β̂) in `5/5` seeds (and lower than raw checkpoint BCE in `5/5` seeds); mean free-refit β = `-2.2622` ± `0.0996`.

## 6. Figures

- [beta_trajectories_s2.png](file:///home/suraj/Git/Age-conditioned-pediatric-EHR/artifacts/g10_shared_gate_test/figures/beta_trajectories_s2.png)
- [slice_and_profile_curves.png](file:///home/suraj/Git/Age-conditioned-pediatric-EHR/artifacts/g10_shared_gate_test/figures/slice_and_profile_curves.png)

## 7. Deviations from Protocol

- Step 1/2 training runs executed at commit `56207b74d6794cfcc21056b077407d724184a1ea`; Step 3 profile diagnostic executed at commit `dfaeecdd43cc10e6890934f9da95556f31591d5a` (after fixing float32-caching / float64-L-BFGS dtype ordering in `run_profile.py`, with no changes to model, data, configs, or training code).
- Arm B early-stopping validation BCE uses the arm's own masked loss (`loss_target_mask = interaction`) rather than all 32 targets (though because the 24 unmasked output heads stay identically zero, all-32 validation BCE is strictly an affine transformation of interaction-only validation BCE, yielding identical checkpoint selection).
- Step 3 L-BFGS profile refit is executed in float64 (matching `scripts/gen10/profile_refit.py`) with `tolerance_grad=1e-8` and `tolerance_change=1e-12` (max 500 iterations); R4 compares profile train BCE at beta = -2.5 against profile train BCE refitted at checkpoint beta_hat (apples-to-apples on the profile curve), while also logging raw checkpoint BCE.
