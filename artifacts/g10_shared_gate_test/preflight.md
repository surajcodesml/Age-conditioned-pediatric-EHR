# Preflight Report: `g10_shared_gate_test`

## a. Gen 9 Phase 0 Reference Arm `r0` Configuration (`dtr_c_attention_age_temporal`)

- **Config Path:** [`configs/gen9/r0.yaml`](file:///home/suraj/Git/Age-conditioned-pediatric-EHR/configs/gen9/r0.yaml)
- **Config SHA-256:** `bb4fcbdebdd34cfec61fc685afe26a8796041bd568858ac39550dafde2206aeb`
- **Verified Equivalence:** Loaded dictionary matches [`artifacts/gen9_arch_synth/phase0/r0/S2_d20260922_m42/config.yaml`](file:///home/suraj/Git/Age-conditioned-pediatric-EHR/artifacts/gen9_arch_synth/phase0/r0/S2_d20260922_m42/config.yaml) (`Equal dicts: True`).
- **Training Runner:** [`scripts/gen9/run_arm.py`](file:///home/suraj/Git/Age-conditioned-pediatric-EHR/scripts/gen9/run_arm.py)
- **Model Architecture:** `model_type: dtr_c`, `encoder_type: attention_pooling`, `arm: age_temporal`, `d_model: 64`, `dropout: 0.0`, `beta_mode: global`, `theta0_mode: global`, `query_mode: shared`, `lambda_link: softplus`, `age_basis: linear`, `age_conditioning: prediction`, `retention_floor: off`, `aggregation: raw_sum`, `persistence_centering: none`, `use_e1_temporal_group: false`, `use_e2_refit: false`.
- **Optimizer:** `AdamW`
- **Learning Rates:** `lr = 0.0003` (`base_params`), `temporal_lr = 0.001` (`temp_params`)
- **Parameter Groups & Weight Decay (`use_e1_temporal_group: false`):**
  - During warmup (`epoch <= 2`):
    - Group 0 (`base_params`): all trainable parameters except `model.theta0` (`model.beta.requires_grad` is `False`), `lr = 0.0003`, `weight_decay = 0.01`.
    - Group 1 (`temp_params`): `[model.theta0]`, `lr = 0.001`, `weight_decay = 0.0`.
  - After warmup (`epoch >= 3`):
    - Group 0 (`base_params`): all trainable parameters except `model.theta0` and `model.beta`, `lr = 0.0003`, `weight_decay = 0.01`.
    - Group 1 (`temp_params`): `[model.theta0, model.beta]`, `lr = 0.001`, `weight_decay = 0.0`.
  - Therefore, **both `θ0` and `β` receive `weight_decay = 0.0`** in Group 1 (`temp_params`).
- **β Schedule:** **Staged**. `model.beta` is initialized to `0.0` (`DTRCModel.__init__`, line 317) and frozen (`requires_grad_(False)`) during `warmup_epochs: 2` (epochs 1–2), then unfrozen (`requires_grad_(True)`) and placed in `temp_params` when the optimizer is rebuilt at `epoch == warmup_epochs + 1 = 3`.
- **Epochs:** `max_epochs = 10`, `warmup_epochs = 2`, `min_epochs = 5`, `batch_size = 64`, `grad_clip = 1.0`.
- **Early-Stopping Rule:** `patience = 3`. After each epoch, compute `val_bce` as the mean across `val_loader` batches of `BCE(logits, labels)`. If `val_bce < best_val_bce` (strict inequality), update `best_val_bce`, deep-copy `model.state_dict()` into `best_state`, and reset `patience_left = 3`; otherwise `patience_left -= 1`. Stop early if `epoch >= min_epochs` (`5`) and `patience_left <= 0`. Restore `best_state` at the end of training.

## b. Canonical `S0` and `S2` Data Artifacts Used by Phase 0

Both scenarios reside under `synthetic_age_temporal/outputs/data/seed20260922/controlled/` (`data_seed = 20260922`, `cohort = controlled`, `n_examples = 7007`, split `train=4906 / val=1070 / test=1031`, `n_targets = 32`). Files loaded by `load_scenario_dir`:

### Scenario `S0` (`beta_true = 0.0`)
- `synthetic_age_temporal/outputs/data/seed20260922/controlled/S0/examples.parquet`: `c3ad701a31fd38dd4624553c41bd915913338716841b1c233d7f2da61379fab0`
- `synthetic_age_temporal/outputs/data/seed20260922/controlled/S0/labels.npz`: `446fd2752bb09f26bb9782d5d0e95bb66393e84dbef98b3db98329ce61b71ae4`
- `synthetic_age_temporal/outputs/data/seed20260922/controlled/S0/meta.json`: `94b187ebc0f5bd3422b23fafb2be90303a9e4c7d3cc63e31995a11fc2393ed83`
- `synthetic_age_temporal/outputs/data/seed20260922/controlled/S0/target_specs.json`: `a422bcb1910fc2226711f6f6f0f3d7262cfa202bb376de3c61aa2b7278299665`

### Scenario `S2` (`beta_true = -2.5`)
- `synthetic_age_temporal/outputs/data/seed20260922/controlled/S2/examples.parquet`: `9388d9df18b3b668392e96730c6fb63b3985da9436df605934b05107c3f04d00`
- `synthetic_age_temporal/outputs/data/seed20260922/controlled/S2/labels.npz`: `cb7b171a834a96c3247cfc1bfdf204951caa54966f8750df4ba363faa855794e`
- `synthetic_age_temporal/outputs/data/seed20260922/controlled/S2/meta.json`: `6c7c7f286a4d928222813763a0d802dbb57eff72dd9b5e9bb261e43f4cc15044`
- `synthetic_age_temporal/outputs/data/seed20260922/controlled/S2/target_specs.json`: `8129c08dcb2127ad3f6321e19ac2343c2bad6f2d17e781c9c37e908938477f91`

## c. Interaction Target Definition & Indices

In [`scripts/gen9/run_arm.py`](file:///home/suraj/Git/Age-conditioned-pediatric-EHR/scripts/gen9/run_arm.py#L401-L402), the existing `Inter. AUROC` metric (`inter_auroc`) is computed as:
```python
n_inter = min(8, y_true.shape[1])
m_inter = multilabel_metrics(y_true[:, :n_inter], y_pred[:, :n_inter])
```
This matches `target_specs.json` in both `S0` and `S2`, where targets `Y00`–`Y07` have `"mechanism": "interaction"`.
- **Interaction target indices:** `[0, 1, 2, 3, 4, 5, 6, 7]` (8 targets).

## d. Non-Interaction Target Label Generation

From [`synthetic_age_temporal/ground_truth.py`](file:///home/suraj/Git/Age-conditioned-pediatric-EHR/synthetic_age_temporal/ground_truth.py#L197-L245) (with `temporal_lambda0 = 0.8` from `synthetic_age_temporal/config.py:81` and `sample_targets` at line 302):

```python
        R_temp = np.exp(-temporal_lambda0 * signals.tau)
...
    for k, sp in enumerate(specs):
        w = np.asarray(sp["weight_vector"], dtype=np.float64)
        mech = sp["mechanism"]
        b = float(sp["bias"])
        gamma = float(sp["gamma"])
        if mech == "null":
            # Fixed prevalence via calibrated bias; ignore history.
            logits[k] = b
            continue
        if mech == "age_only":
            age_coef = spec_sc.age_main_effect if spec_sc.age_main_effect != 0 else 1.0
            logits[k] = b + age_coef * gamma * z
            continue
        if signals.tau.size == 0:
            content = 0.0
            weighted_R = 0.0
        else:
            w_ev = w[code_idx]
            if mech == "content_only":
                # Occurrence only (ignore lag/age).
                present = np.zeros(len(codes), dtype=np.float64)
                for ci in code_idx:
                    present[ci] = 1.0
                content = float(np.dot(w, present))
                logits[k] = b + content
                continue
            if mech == "temporal_only" or (
                mech == "interaction" and not spec_sc.has_interaction
            ):
                scale = float(sp.get("relevance_scale", RELEVANCE_LOGIT_SCALE))
                weighted_R = float(np.dot(w_ev, R_temp)) * scale
                age_term = 0.0
                if scenario == "S1":
                    age_term = float(spec_sc.age_main_effect) * gamma * z
                logits[k] = b + age_term + weighted_R
                continue
...
    logits = logits + noise
    probs = np.asarray(sigmoid(logits), dtype=np.float64)
```

Dependence of the 24 non-interaction targets in `S0` and `S2` (where `scenario != "S1"`, so `age_term = 0.0`):
1. **`temporal_only` (indices `[8, 9, 10, 11, 12, 13]`, 6 targets):** Depends on **event lag only** (via `R_temp = exp(-0.8 * tau)`), not on age.
2. **`age_only` (indices `[14, 15, 16, 17, 18, 19]`, 6 targets):** Depends on **age only** (via `z = (age - 9)/9`), not on event lag.
3. **`content_only` (indices `[20, 21, 22, 23, 24, 25]`, 6 targets):** Depends on **neither** event lag nor age (depends only on occurrence of signal codes).
4. **`null` (indices `[26, 27, 28, 29, 30, 31]`, 6 targets):** Depends on **neither** event lag nor age (fixed calibrated bias + i.i.d. Gaussian noise).

(Additionally, in `S0`, `spec_sc.has_interaction = False`, so targets `0–7` also fall into the `R_temp` branch and depend on event lag only, not on age.)

## e. `loss_target_mask` Config Flag & Contract Tests

- Added `resolve_loss_target_mask` and `compute_bce_loss` in [`scripts/gen9/run_arm.py`](file:///home/suraj/Git/Age-conditioned-pediatric-EHR/scripts/gen9/run_arm.py#L61-L101), controlled by config key `loss_target_mask` (default: `"all"` / `None`).
- Created arm configs [`configs/g10_shared_gate_test/arm_a.yaml`](file:///home/suraj/Git/Age-conditioned-pediatric-EHR/configs/g10_shared_gate_test/arm_a.yaml) (`loss_target_mask: all`) and [`configs/g10_shared_gate_test/arm_b.yaml`](file:///home/suraj/Git/Age-conditioned-pediatric-EHR/configs/g10_shared_gate_test/arm_b.yaml) (`loss_target_mask: interaction`), identical to `configs/gen9/r0.yaml` in all other hyperparameters.
- Added unit tests in [`tests/test_loss_target_mask.py`](file:///home/suraj/Git/Age-conditioned-pediatric-EHR/tests/test_loss_target_mask.py) verifying exact bit-identity (`torch.equal`) of loss and gradients under default `loss_target_mask` and exact zero gradient on non-interaction output heads under `loss_target_mask: interaction`.
- Ran `python3 -m pytest tests/ -v`: **44 passed** (all existing contract tests + 3 new tests).
