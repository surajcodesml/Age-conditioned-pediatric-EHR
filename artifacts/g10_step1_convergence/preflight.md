# Preflight Report: `g10_step1_convergence`

## a. Configs & Diffs Against `g10_shared_gate_test`

Copied `configs/g10_shared_gate_test/arm_a.yaml` and `configs/g10_shared_gate_test/arm_b.yaml` to [`configs/g10_step1_convergence/arm_a.yaml`](file:///home/suraj/Git/Age-conditioned-pediatric-EHR/configs/g10_step1_convergence/arm_a.yaml) and [`configs/g10_step1_convergence/arm_b.yaml`](file:///home/suraj/Git/Age-conditioned-pediatric-EHR/configs/g10_step1_convergence/arm_b.yaml), changing ONLY `max_epochs = 100`, `min_epochs = 10`, and `patience = 10`:

```diff
--- configs/g10_shared_gate_test/arm_a.yaml
+++ configs/g10_step1_convergence/arm_a.yaml
@@ -24,10 +24,10 @@
 lr: 0.0003
 temporal_lr: 0.001
 weight_decay: 0.01
-max_epochs: 10
+max_epochs: 100
 warmup_epochs: 2
-patience: 3
-min_epochs: 5
+patience: 10
+min_epochs: 10
 grad_clip: 1.0
 batch_size: 64
 loss_target_mask: all
```

```diff
--- configs/g10_shared_gate_test/arm_b.yaml
+++ configs/g10_step1_convergence/arm_b.yaml
@@ -24,10 +24,10 @@
 lr: 0.0003
 temporal_lr: 0.001
 weight_decay: 0.01
-max_epochs: 10
+max_epochs: 100
 warmup_epochs: 2
-patience: 3
-min_epochs: 5
+patience: 10
+min_epochs: 10
 grad_clip: 1.0
 batch_size: 64
 loss_target_mask: interaction
```

## b. Temporal-Only Arm `a_t` (`configs/g10_step1_convergence/arm_a_t.yaml`)

Uses the Gen 9 Phase 0 `r0_temporal_only` arm option (`arm: temporal_only`), defined in:
1. [`configs/gen9/r0_temporal_only.yaml`](file:///home/suraj/Git/Age-conditioned-pediatric-EHR/configs/gen9/r0_temporal_only.yaml#L1-L4):
   ```yaml
   arm_id: r0_temporal_only
   model_type: dtr_c
   encoder_type: attention_pooling
   arm: temporal_only
   ```
2. [`baselines/dtr_c/model.py`](file:///home/suraj/Git/Age-conditioned-pediatric-EHR/baselines/dtr_c/model.py#L260-L261) and [lines 330–337](file:///home/suraj/Git/Age-conditioned-pediatric-EHR/baselines/dtr_c/model.py#L330-L337):
   ```python
   self.use_age_temporal = arm in ("age_temporal", "global_decay")
   ...
   if not self.use_age_temporal:
       self.beta.requires_grad_(False)
   ```
3. [`scripts/gen9/run_arm.py`](file:///home/suraj/Git/Age-conditioned-pediatric-EHR/scripts/gen9/run_arm.py#L179-L180):
   ```python
   if phase_name == "warmup" or cfg.get("arm") == "temporal_only":
       model.beta.requires_grad_(False)
   ```

Diff of [`configs/g10_step1_convergence/arm_a_t.yaml`](file:///home/suraj/Git/Age-conditioned-pediatric-EHR/configs/g10_step1_convergence/arm_a_t.yaml) against `configs/g10_step1_convergence/arm_a.yaml`:
```diff
--- configs/g10_step1_convergence/arm_a.yaml
+++ configs/g10_step1_convergence/arm_a_t.yaml
@@ -1,7 +1,7 @@
-arm_id: arm_a
+arm_id: arm_a_t
 model_type: dtr_c
 encoder_type: attention_pooling
-arm: age_temporal
+arm: temporal_only
```

## c. Data Artifacts & SHA-256 Verification (`seed20260922/controlled`)

### Verified Matching `artifacts/g10_shared_gate_test/report.md`:
- **S0:**
  - `synthetic_age_temporal/outputs/data/seed20260922/controlled/S0/examples.parquet`: `c3ad701a31fd38dd4624553c41bd915913338716841b1c233d7f2da61379fab0` (MATCH)
  - `synthetic_age_temporal/outputs/data/seed20260922/controlled/S0/labels.npz`: `446fd2752bb09f26bb9782d5d0e95bb66393e84dbef98b3db98329ce61b71ae4` (MATCH)
  - `synthetic_age_temporal/outputs/data/seed20260922/controlled/S0/meta.json`: `94b187ebc0f5bd3422b23fafb2be90303a9e4c7d3cc63e31995a11fc2393ed83` (MATCH)
  - `synthetic_age_temporal/outputs/data/seed20260922/controlled/S0/target_specs.json`: `a422bcb1910fc2226711f6f6f0f3d7262cfa202bb376de3c61aa2b7278299665` (MATCH)
- **S2:**
  - `synthetic_age_temporal/outputs/data/seed20260922/controlled/S2/examples.parquet`: `9388d9df18b3b668392e96730c6fb63b3985da9436df605934b05107c3f04d00` (MATCH)
  - `synthetic_age_temporal/outputs/data/seed20260922/controlled/S2/labels.npz`: `cb7b171a834a96c3247cfc1bfdf204951caa54966f8750df4ba363faa855794e` (MATCH)
  - `synthetic_age_temporal/outputs/data/seed20260922/controlled/S2/meta.json`: `6c7c7f286a4d928222813763a0d802dbb57eff72dd9b5e9bb261e43f4cc15044` (MATCH)
  - `synthetic_age_temporal/outputs/data/seed20260922/controlled/S2/target_specs.json`: `8129c08dcb2127ad3f6321e19ac2343c2bad6f2d17e781c9c37e908938477f91` (MATCH)

### Recorded Hashes for S1 & S3:
- **S1** (`beta_true = 0.0`, `age_main_effect = 1.2`):
  - `synthetic_age_temporal/outputs/data/seed20260922/controlled/S1/examples.parquet`: `32cc36bf347a741f7d9f12fc31353de59bc7d74e27cbe843b2c780b45babebfe`
  - `synthetic_age_temporal/outputs/data/seed20260922/controlled/S1/labels.npz`: `ed86c0bc29a81b598dd3f8b8ebaf453afb10d001fe370c7180458e9fb6140859`
  - `synthetic_age_temporal/outputs/data/seed20260922/controlled/S1/meta.json`: `c189deadfe0a92350a94022e5106d4f440a1b59c199903a34d4ae9dc55e4b1f6`
  - `synthetic_age_temporal/outputs/data/seed20260922/controlled/S1/target_specs.json`: `a6bae412acb32f9d6e77b99dbb6bb68f3f4d8542a0bb8601c51de078f126f551`
- **S3** (`beta_true = +2.5`):
  - `synthetic_age_temporal/outputs/data/seed20260922/controlled/S3/examples.parquet`: `27c059ff0451bde7d378ce4d2790ec38ece5e98635d7bc201517d404d43990b6`
  - `synthetic_age_temporal/outputs/data/seed20260922/controlled/S3/labels.npz`: `aa7374091319d7d014e16f862bd4a0118306bf0fc3e2a86db8dd6df339b1bcc3`
  - `synthetic_age_temporal/outputs/data/seed20260922/controlled/S3/meta.json`: `bed8251976c7c7d84fe6454986341759342621bd41f44d25866b2116fdf3f0ad`
  - `synthetic_age_temporal/outputs/data/seed20260922/controlled/S3/target_specs.json`: `30ba8b1b98d7b93b8bc37fa97289f9656651e58daead8bad166d13d9ecfc46bf`

## d. Per-Epoch Logging & Contract Tests

- [`scripts/g10_step1_convergence/run_experiment.py`](file:///home/suraj/Git/Age-conditioned-pediatric-EHR/scripts/g10_step1_convergence/run_experiment.py) writes per-epoch `epoch_log.csv` (`epoch`, `train_loss`, `val_bce`, `val_bce_all32`, `val_bce_inter8`, `theta0`, `beta`, `grad_norm_beta`, `elapsed_s`) for every run, asserts `init_beta == 0.0` at step 0, and records `selected_epoch`, `last_epoch_run`, `early_stopped`, `early_stopped_before_max_epochs`, `beta_at_selected_epoch`, and `beta_10_epochs_before_selected`.
- Added [`tests/test_step1_convergence_contracts.py`](file:///home/suraj/Git/Age-conditioned-pediatric-EHR/tests/test_step1_convergence_contracts.py) verifying config diffs and `temporal_only` freezing.
- Ran `python3 -m pytest tests/ -v`: **46 passed**.

