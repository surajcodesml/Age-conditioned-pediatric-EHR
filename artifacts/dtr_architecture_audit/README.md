# Developmental Temporal Retrieval (DTR) Architecture Audit

This directory contains the complete scientific audit, mathematical identifiability corrections, component oracle ladder, and empirical benchmark comparisons for the Developmental Temporal Retrieval (DTR) framework.

## Directory Structure

```
artifacts/dtr_architecture_audit/
├── audit_report.md                # Comprehensive final audit report answering the 10 audit questions
├── unified_dtr.py                 # Identifiable unified ConfigurableDTR implementing Variants A, B, C, D
├── test_contracts.py              # 23 deterministic contract tests (invariance, shapes, monotonicity)
├── contract_tests.json            # Deterministic test results (23/23 PASSED)
├── test_checkpoint_conversion.py  # Exact float32 checkpoint converter & equivalence test (2.38e-7 diff)
├── audit_initial_gradients.py     # Step-0 gradient flow diagnostics (identifies frozen zero-init params)
├── component_diagnostics.csv      # Parameter-by-parameter gradient norms at Step 0
├── eval_4_condition_shuffle.py    # 4-condition age-shuffle intervention isolating gate vs age-head confound
├── eval_4_condition_results.json  # Quantitative decomposition of age-shuffle BCE degradation
├── eval_age_bypass_probes.py      # Cross-validated linear probes measuring age decoding from encounters
├── age_bypass_results.csv         # Age decoding R^2, MAE, and accuracy (signal vs background vs count)
├── run_oracle_ladder.py           # Component-level oracle ladder (O0-O5) isolating retrieval bottlenecks
├── oracle_component_results.csv   # AUROC, AUPRC, and BCE across ladder stages O0 to O5
├── audit_actual_decay.py          # Per-encounter and probe-age lambda_m(a) decay diagnostics
├── actual_decay_diagnostics.json  # Learned decay parameters and surface RMSE
├── tiny_overfit_test.py           # Controlled synthetic test validating direct beta gradient recovery
├── run_architecture_comparisons.py# Full benchmark comparison of Variants A, B, C, D across S0-S3
├── architecture_comparison.csv    # Benchmark comparison results table
├── generate_audit_figures.py      # Script to render all diagnostic figures
├── predictions/                   # Numpy arrays of prediction logits across oracle stages O0-O5
└── figures/                       # Publication-quality diagnostic figures
    ├── actual_learned_decay.png
    ├── oracle_ladder_progression.png
    ├── age_bypass_probes.png
    └── four_condition_shuffle_decomposition.png
```

## Quick Reproduction

```bash
# 1. Activate conda environment
source /home/suraj/miniconda3/etc/profile.d/conda.sh
conda activate ehr

# 2. Run deterministic contract tests
python artifacts/dtr_architecture_audit/test_contracts.py

# 3. Test exact checkpoint conversion equivalence
python artifacts/dtr_architecture_audit/test_checkpoint_conversion.py

# 4. Run Step-0 initial gradient flow audit
python artifacts/dtr_architecture_audit/audit_initial_gradients.py

# 5. Run 4-condition age-shuffle decomposition
python artifacts/dtr_architecture_audit/eval_4_condition_shuffle.py

# 6. Run age bypass decoding probes
python artifacts/dtr_architecture_audit/eval_age_bypass_probes.py

# 7. Run component oracle ladder (O0 - O5)
python artifacts/dtr_architecture_audit/run_oracle_ladder.py

# 8. Run actual decay diagnostics
python artifacts/dtr_architecture_audit/audit_actual_decay.py

# 9. Run tiny overfit test
python artifacts/dtr_architecture_audit/tiny_overfit_test.py

# 10. Run architecture comparison across S0-S3
python artifacts/dtr_architecture_audit/run_architecture_comparisons.py

# 11. Generate diagnostic figures
python artifacts/dtr_architecture_audit/generate_audit_figures.py
```

See [audit_report.md](audit_report.md) for the detailed scientific report and analysis.
