# Developmental Temporal Retrieval (DTR) Audit & Verification Follow-up (v2)

This directory contains the complete reproduction package, empirical datasets, diagnostic scripts, figures, and audit reports resolving inconsistencies from the initial audit and conducting multi-seed architecture replication.

---

## Directory Contents

| File / Subdirectory | Description |
| :--- | :--- |
| **`verification_report.md`** | In-depth verification of C04 decoupling, C05/C06 mixture symmetry, Step-0 gradient dynamics ($W=0$), ground-truth S2 calibration, and checkpoint provenance. |
| **`corrected_audit_report.md`** | Comprehensive audit report summarizing the 12 core scientific questions, gradient interference analysis, functional age bypass, and architecture selection. |
| **`gradient_interference.csv`** | Exact autograd decomposition of $\nabla_\beta L$ into target groups (interaction, temporal, age, content, null) showing 92% cancellation. |
| **`optimization_comparison.csv`** | Empirical results across supervision regimes G0 (all 32), G1 (interaction-only 8), G2 (group balanced), and G3 (staged optimization) across S0–S3. |
| **`age_bypass_functional.csv`** | Signal-only vs full clinical background experiments, age probe $R^2$, and counterfactual age intervention predictions. |
| **`aggregation_robustness.csv`** | Evaluation of gradient sensitivity to acute clinical signal across history lengths ($0$ to $80$ encounters) for Variants A, C, and D. |
| **`oracle_component_validation.csv`** | Isolated one-at-a-time component substitutions on S2 (Full Learned, True Gate at Init, True Gate at Eval, Uniform Relevance, Linear Readout, Signal-Only). |
| **`step0_dynamics_audit.csv`** | Trajectory of parameter gradient norms and % zero-grad tensors across steps 0 to 100 for zero init, Gaussian init, and PyTorch default. |
| **`architecture_comparison_5seed.csv`** | Matched 5-seed replication across architectures A, B, C, D and scenarios S0, S1, S2, S3 with both temporal-only ($\beta=0$) and age-temporal arms. |
| **`figures/`** | Publication-quality 300-DPI diagnostic figures. |
| **`predictions/`** | Reusable test predictions, probabilities, and labels for all evaluated arms. |

---

## Reproduction Commands

All experiments use the active Conda environment:
```bash
conda activate ehr
# Environment Python: /home/suraj/miniconda3/envs/ehr/bin/python
```

### 1. Step-0 Gradient Dynamics Audit
```bash
/home/suraj/miniconda3/envs/ehr/bin/python artifacts/dtr_architecture_audit/followup_v2/audit_step0_dynamics.py
```

### 2. Exact Gradient Decomposition by Target Group
```bash
/home/suraj/miniconda3/envs/ehr/bin/python artifacts/dtr_architecture_audit/followup_v2/audit_gradient_interference.py
```

### 3. Controlled Supervision Regimes (G0–G3)
```bash
/home/suraj/miniconda3/envs/ehr/bin/python artifacts/dtr_architecture_audit/followup_v2/run_supervision_experiments.py
```

### 4. Functional Age Bypass & Counterfactual Interventions
```bash
/home/suraj/miniconda3/envs/ehr/bin/python artifacts/dtr_architecture_audit/followup_v2/run_functional_age_bypass.py
```

### 5. Aggregation Robustness & History-Length Stress Tests
```bash
/home/suraj/miniconda3/envs/ehr/bin/python artifacts/dtr_architecture_audit/followup_v2/audit_aggregation_robustness.py
```

### 6. Isolated Oracle Ladder
```bash
/home/suraj/miniconda3/envs/ehr/bin/python artifacts/dtr_architecture_audit/followup_v2/run_isolated_oracle_components.py
```

### 7. Five-Seed Architecture Replication
```bash
/home/suraj/miniconda3/envs/ehr/bin/python artifacts/dtr_architecture_audit/followup_v2/run_5seed_replication.py
```

### 8. Diagnostic Figures Generation
```bash
/home/suraj/miniconda3/envs/ehr/bin/python artifacts/dtr_architecture_audit/followup_v2/generate_followup_figures.py
```

---

## Generated Diagnostic Figures

1. **`figures/step0_gradient_dynamics.png`**:
   - Shows parameter gradient norms and unfreezing of upstream parameters after Step 0.
2. **`figures/gradient_interference_decomposition.png`**:
   - Decomposes $\nabla_\beta L$ into interaction vs non-interaction groups showing sign opposition.
3. **`figures/supervision_regimes_comparison.png`**:
   - Compares $\beta$ recovery and gate-shuffle $\Delta\text{BCE}$ across G0, G1, G2, G3.
4. **`figures/age_bypass_functional_evidence.png`**:
   - Contrasts signal-only ($R^2 \approx 0$) vs full background ($R^2 \approx 0.80$) and shows gate attenuation.
5. **`figures/aggregation_history_length_robustness.png`**:
   - Demonstrates 71-fold gradient dilution in Variant D vs stability in Variants A and C.
6. **`figures/isolated_oracle_components.png`**:
   - Evaluates isolated component contributions from full learned baseline to oracle ceiling.
