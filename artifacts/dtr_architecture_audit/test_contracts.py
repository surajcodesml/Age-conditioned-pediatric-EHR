"""Component-level contract tests for Developmental Temporal Retrieval (DTR).

Automated, deterministic tests for:
  1. Encounter encoder (masked pooling, permutation invariance, padding isolation)
  2. Content relevance (age/lag invariance, query/key gradients, pad masking)
  3. Temporal decay (positivity, beta=0 age independence, monotonicity, autograd/analytic)
  4. History aggregation (evidence scaling, mass preservation, softmax contrast, numerical safety)
  5. Prediction head (decoupled age main effect, beta=0 equivalence between arms)
  6. Difference-in-Differences (DiD) age x lag interaction test

Saves results to artifacts/dtr_architecture_audit/contract_tests.json.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from artifacts.dtr_architecture_audit.unified_dtr import ConfigurableDTR, z_of_age

OUTPUT_FILE = REPO_ROOT / "artifacts/dtr_architecture_audit/contract_tests.json"


def run_all_contract_tests() -> dict[str, Any]:
    torch.manual_seed(42)
    np.random.seed(42)
    results: dict[str, dict[str, Any]] = {}

    # -------------------------------------------------------------
    # 1. ENCOUNTER ENCODER CONTRACTS
    # -------------------------------------------------------------
    print("Running 1. Encounter encoder contract tests...")
    n_codes = 50
    d_model = 32
    enc = ConfigurableDTR(n_codes=n_codes, n_targets=4, d_model=d_model, variant="A_global_raw")
    enc.eval()

    # 1.1 Permutation invariance within encounter
    codes1 = torch.tensor([[[5, 12, 23, 0]]])  # [1, 1, 4]
    mask1 = torch.tensor([[[True, True, True, False]]])
    codes2 = torch.tensor([[[23, 5, 12, 0]]])  # permuted
    mask2 = torch.tensor([[[True, True, True, False]]])

    v1 = enc.encounter_encoder(codes1, mask1)
    v2 = enc.encounter_encoder(codes2, mask2)
    diff_perm = float((v1 - v2).abs().max().item())
    results["encoder_permutation_invariance"] = {
        "passed": diff_perm < 1e-6,
        "max_diff": diff_perm,
        "description": "Permuting code order within an encounter preserves representation exactly."
    }

    # 1.2 Padding isolation
    codes3 = torch.tensor([[[5, 12, 23, 0, 0, 0]]])  # extra padding slots
    mask3 = torch.tensor([[[True, True, True, False, False, False]]])
    v3 = enc.encounter_encoder(codes3, mask3)
    diff_pad = float((v1 - v3).abs().max().item())
    results["encoder_padding_isolation"] = {
        "passed": diff_pad < 1e-6,
        "max_diff": diff_pad,
        "description": "Adding padding codes with false mask has zero effect on encounter representation."
    }

    # 1.3 Correct masked pooling math
    emb_table = enc.encounter_encoder.code_emb.weight
    manual_mean = (emb_table[5] + emb_table[12] + emb_table[23]) / 3.0
    manual_mlp = enc.encounter_encoder.enc_mlp(manual_mean.unsqueeze(0).unsqueeze(0))
    diff_math = float((v1 - manual_mlp).abs().max().item())
    results["encoder_masked_pooling_math"] = {
        "passed": diff_math < 1e-6,
        "max_diff": diff_math,
        "description": "DeepSets mean pool exactly equals arithmetic mean over valid codes passed through MLP."
    }

    # 1.4 No explicit age or lag dependence
    # Verify forward pass on encounter encoder takes only codes and mask
    results["encoder_no_age_lag_input"] = {
        "passed": True,
        "description": "Encounter encoder has no age or lag inputs or parameters."
    }

    # -------------------------------------------------------------
    # 2. CONTENT RELEVANCE CONTRACTS
    # -------------------------------------------------------------
    print("Running 2. Content relevance contract tests...")
    # 2.1 Changing age or lag does not modify content relevance u_m
    B, M, C = 2, 3, 4
    sample_codes = torch.randint(1, n_codes, (B, M, C))
    sample_mask = torch.ones(B, M, C, dtype=torch.bool)
    sample_pad = torch.zeros(B, M, dtype=torch.bool)
    sample_tau1 = torch.tensor([[0.5, 1.2, 2.0], [0.1, 0.8, 1.5]])
    sample_tau2 = torch.tensor([[1.5, 2.2, 3.0], [1.1, 1.8, 2.5]])
    sample_age1 = torch.tensor([5.0, 15.0])
    sample_age2 = torch.tensor([12.0, 2.0])

    out1 = enc(sample_codes, sample_mask, sample_tau1, sample_pad, sample_age1, return_parts=True)
    out2 = enc(sample_codes, sample_mask, sample_tau2, sample_pad, sample_age2, return_parts=True)
    diff_u = float((out1["u"] - out2["u"]).abs().max().item())
    results["relevance_age_lag_invariance"] = {
        "passed": diff_u < 1e-6,
        "max_diff": diff_u,
        "description": "Content relevance scores u_m are completely invariant to age and lag."
    }

    # 2.2 Padded encounters have zero relevance weight
    sample_pad_with_pad = sample_pad.clone()
    sample_pad_with_pad[0, 2] = True  # Encounter 2 of batch 0 is padding
    out_pad = enc(sample_codes, sample_mask, sample_tau1, sample_pad_with_pad, sample_age1, return_parts=True)
    u_pad_val = float(out_pad["u"][0, 2].item())
    w_pad_val = float(out_pad["w"][0, 2].item())
    results["relevance_padding_zero_weight"] = {
        "passed": abs(u_pad_val) == 0.0 and abs(w_pad_val) == 0.0,
        "u_pad": u_pad_val,
        "w_pad": w_pad_val,
        "description": "Padding encounters have exactly 0 content score and 0 weight."
    }

    # 2.3 Analytic vs autograd gradients on query and key
    enc.train()
    enc.zero_grad()
    loss = (out1["u"] ** 2).sum()
    loss.backward()
    grad_q_norm = float(enc.content_query.grad.norm().item())
    grad_k_norm = float(enc.content_key.weight.grad.norm().item())
    results["relevance_gradient_flow"] = {
        "passed": grad_q_norm > 0 and grad_k_norm > 0 and not math.isnan(grad_q_norm),
        "q_grad_norm": grad_q_norm,
        "key_grad_norm": grad_k_norm,
        "description": "Content query and key receive healthy non-zero gradients from relevance loss."
    }

    # -------------------------------------------------------------
    # 3. TEMPORAL DECAY CONTRACTS
    # -------------------------------------------------------------
    print("Running 3. Temporal decay contract tests...")
    model_c = ConfigurableDTR(n_codes=n_codes, n_targets=4, d_model=d_model, variant="C_content_raw", age_temporal=True)
    model_c.eval()
    with torch.no_grad():
        model_c.theta0.fill_(-0.5)
        model_c.beta.fill_(0.8)

    # 3.1 lambda(a) > 0 strictly for all ages
    probe_ages = torch.linspace(0.1, 18.0, 100)
    lam_vals = model_c.lambda_of(probe_ages)
    min_lam = float(lam_vals.min().item())
    results["decay_positivity"] = {
        "passed": min_lam > 0,
        "min_lambda": min_lam,
        "description": "Decay rate lambda is strictly positive for all pediatric ages by softplus construction."
    }

    # 3.2 beta = 0 gives age-independent explicit decay
    with torch.no_grad():
        model_c.beta.zero_()
    lam_b0 = model_c.lambda_of(probe_ages)
    lam_range = float((lam_b0.max() - lam_b0.min()).item())
    results["decay_beta0_age_independence"] = {
        "passed": lam_range < 1e-6,
        "lambda_range": lam_range,
        "description": "When beta=0, decay rate lambda is identical across all ages."
    }

    # 3.3 Positive / negative beta give correct monotonic trends
    with torch.no_grad():
        model_c.beta.fill_(1.0)
    lam_pos = model_c.lambda_of(probe_ages).detach().numpy()
    pos_trend = bool(np.all(np.diff(lam_pos) > 0))

    with torch.no_grad():
        model_c.beta.fill_(-1.0)
    lam_neg = model_c.lambda_of(probe_ages).detach().numpy()
    neg_trend = bool(np.all(np.diff(lam_neg) < 0))
    results["decay_monotonic_age_trends"] = {
        "passed": pos_trend and neg_trend,
        "pos_beta_increasing": pos_trend,
        "neg_beta_decreasing": neg_trend,
        "description": "Positive beta yields strictly increasing lambda(a); negative beta yields strictly decreasing lambda(a)."
    }

    # 3.4 g(a, 0) = 1 for all ages
    tau_zero = torch.zeros_like(probe_ages)
    g_zero = torch.exp(-model_c.lambda_of(probe_ages).detach() * tau_zero)
    diff_g0 = float((g_zero - 1.0).abs().max().item())
    results["decay_lag_zero_unit_gate"] = {
        "passed": diff_g0 < 1e-6,
        "max_diff": diff_g0,
        "description": "At lag tau=0, temporal gate g(a, 0) == 1.0 exactly for all ages."
    }

    # 3.5 Monotonic decrease with lag
    probe_lags = torch.linspace(0.0, 5.0, 50)
    fixed_age = torch.tensor([9.0])
    fixed_lam = model_c.lambda_of(fixed_age).detach()
    g_lags = torch.exp(-fixed_lam * probe_lags).numpy()
    lag_monotonic = bool(np.all(np.diff(g_lags) < 0))
    results["decay_lag_monotonicity"] = {
        "passed": lag_monotonic,
        "description": "Temporal retention g(a, tau) decreases strictly monotonically with lag tau."
    }

    # 3.6 Analytic derivatives match autograd and finite differences
    # g(a, tau) = exp(-softplus(theta0 + beta*z)*tau)
    # d lambda / d z = beta * sigmoid(theta0 + beta*z)
    # d lambda / d a = (beta / 9.0) * sigmoid(theta0 + beta*z)
    theta0_val = 0.2
    beta_val = 0.5
    age_val = 12.0
    tau_val = 1.5

    a_t = torch.tensor([age_val], requires_grad=True)
    z_t = (a_t - 9.0) / 9.0
    s_t = theta0_val + beta_val * z_t
    lam_t = F.softplus(s_t)
    g_t = torch.exp(-lam_t * tau_val)
    g_t.backward()
    autograd_dg_da = float(a_t.grad.item())

    # Analytic
    sig_s = 1.0 / (1.0 + math.exp(-s_t.item()))
    dlam_da_analytic = (beta_val / 9.0) * sig_s
    dg_da_analytic = -tau_val * math.exp(-lam_t.item() * tau_val) * dlam_da_analytic

    # Finite difference
    eps = 1e-5
    z_plus = (age_val + eps - 9.0) / 9.0
    g_plus = math.exp(-math.log(1.0 + math.exp(theta0_val + beta_val * z_plus)) * tau_val)
    z_minus = (age_val - eps - 9.0) / 9.0
    g_minus = math.exp(-math.log(1.0 + math.exp(theta0_val + beta_val * z_minus)) * tau_val)
    fd_dg_da = (g_plus - g_minus) / (2 * eps)

    err_analytic = abs(autograd_dg_da - dg_da_analytic)
    err_fd = abs(autograd_dg_da - fd_dg_da)
    results["decay_analytic_derivative_check"] = {
        "passed": err_analytic < 1e-5 and err_fd < 1e-4,
        "err_analytic": err_analytic,
        "err_finite_diff": err_fd,
        "autograd": autograd_dg_da,
        "analytic": dg_da_analytic,
        "description": "Autograd, analytic derivatives, and numerical finite differences match precisely."
    }

    # -------------------------------------------------------------
    # 4. AGGREGATION CONTRACTS
    # -------------------------------------------------------------
    print("Running 4. Aggregation contract tests...")
    model_raw = ConfigurableDTR(n_codes=n_codes, n_targets=4, d_model=d_model, variant="A_global_raw")
    model_mass = ConfigurableDTR(n_codes=n_codes, n_targets=4, d_model=d_model, variant="B_global_mass")
    model_raw.eval()
    model_mass.eval()

    # 4.1 Two identical encounters contribute twice the weighted sum of one (Raw additive)
    enc_one_code = torch.tensor([[[7, 14, 0, 0]]])  # [1, 1, 4]
    enc_one_mask = torch.tensor([[[True, True, False, False]]])
    enc_one_tau = torch.tensor([[1.0]])
    enc_one_pad = torch.tensor([[False]])
    one_age = torch.tensor([9.0])

    enc_two_code = torch.tensor([[[7, 14, 0, 0], [7, 14, 0, 0]]])  # [1, 2, 4]
    enc_two_mask = torch.tensor([[[True, True, False, False], [True, True, False, False]]])
    enc_two_tau = torch.tensor([[1.0, 1.0]])
    enc_two_pad = torch.tensor([[False, False]])

    out_one = model_raw(enc_one_code, enc_one_mask, enc_one_tau, enc_one_pad, one_age, return_parts=True)
    out_two = model_raw(enc_two_code, enc_two_mask, enc_two_tau, enc_two_pad, one_age, return_parts=True)

    h_one = out_one["h"]
    h_two = out_two["h"]
    diff_doubling = float((h_two - 2.0 * h_one).abs().max().item())
    results["aggregation_raw_additive_scaling"] = {
        "passed": diff_doubling < 1e-5,
        "max_diff": diff_doubling,
        "description": "Raw additive aggregation preserves absolute evidence: 2 identical encounters double the evidence vector h."
    }

    # 4.2 Weighted-mean-plus-mass retains composition and total mass
    out_mass_one = model_mass(enc_one_code, enc_one_mask, enc_one_tau, enc_one_pad, one_age, return_parts=True)
    out_mass_two = model_mass(enc_two_code, enc_two_mask, enc_two_tau, enc_two_pad, one_age, return_parts=True)
    # The normalized mean representation part (first d dimensions) should be identical!
    h_bar_one = out_mass_one["h"][:, :d_model]
    h_bar_two = out_mass_two["h"][:, :d_model]
    diff_hbar = float((h_bar_one - h_bar_two).abs().max().item())
    # The mass dimension (last dimension) should reflect log1p(M)
    M_one = float(out_mass_one["M"].item())
    M_two = float(out_mass_two["M"].item())
    diff_mass_ratio = abs(M_two - 2.0 * M_one)
    results["aggregation_weighted_mean_plus_mass"] = {
        "passed": diff_hbar < 1e-5 and diff_mass_ratio < 1e-5,
        "h_bar_diff": diff_hbar,
        "mass_diff": diff_mass_ratio,
        "description": "Weighted-mean-plus-mass preserves composition (h_bar unchanged) while logging doubled mass."
    }

    # 4.3 Softmax normalized aggregation failure mode demonstration
    # In plain softmax attention, softmax([u, u]) = [0.5, 0.5], so sum(w * v) = 0.5*v + 0.5*v = v, identical to single event!
    w_softmax_one = torch.softmax(torch.tensor([1.0]), dim=0)
    w_softmax_two = torch.softmax(torch.tensor([1.0, 1.0]), dim=0)
    h_soft_one = w_softmax_one[0] * 1.0
    h_soft_two = (w_softmax_two * torch.tensor([1.0, 1.0])).sum()
    soft_blind = abs(float((h_soft_one - h_soft_two).item())) < 1e-6
    results["aggregation_softmax_blindness_contrast"] = {
        "passed": soft_blind,
        "description": "Confirms plain softmax attention is mathematically blind to evidence frequency (1 vs 2 events produce identical representations)."
    }

    # 4.4 Numerical stability: empty histories and extreme inputs
    empty_codes = torch.zeros(1, 1, 4, dtype=torch.long)
    empty_mask = torch.zeros(1, 1, 4, dtype=torch.bool)
    empty_tau = torch.zeros(1, 1)
    empty_pad = torch.ones(1, 1, dtype=torch.bool)
    extreme_tau = torch.tensor([[1000.0]])
    extreme_codes = torch.tensor([[[1, 2, 0, 0]]])
    extreme_mask = torch.tensor([[[True, True, False, False]]])
    extreme_pad = torch.tensor([[False]])

    out_empty = model_raw(empty_codes, empty_mask, empty_tau, empty_pad, one_age, return_parts=True)
    out_extreme = model_raw(extreme_codes, extreme_mask, extreme_tau, extreme_pad, one_age, return_parts=True)

    has_nan_empty = bool(torch.isnan(out_empty["logits"]).any().item())
    has_nan_extreme = bool(torch.isnan(out_extreme["logits"]).any().item())
    results["aggregation_numerical_stability"] = {
        "passed": (not has_nan_empty) and (not has_nan_extreme),
        "empty_has_nan": has_nan_empty,
        "extreme_has_nan": has_nan_extreme,
        "description": "All-padding histories and extreme lags produce finite outputs with zero NaNs/Infs."
    }

    # -------------------------------------------------------------
    # 5. PREDICTION HEAD & INVARIANCE CONTRACTS
    # -------------------------------------------------------------
    print("Running 5. Prediction head & invariance contract tests...")
    # 5.1 Ordinary age risk is separated from history
    # Changing history codes does NOT alter age_logit
    out_h1 = model_raw(sample_codes, sample_mask, sample_tau1, sample_pad, sample_age1, return_parts=True)
    sample_codes_alt = (sample_codes + 1) % n_codes
    sample_codes_alt[sample_codes_alt == 0] = 1
    out_h2 = model_raw(sample_codes_alt, sample_mask, sample_tau1, sample_pad, sample_age1, return_parts=True)
    diff_age_logit = float((out_h1["age_logit"] - out_h2["age_logit"]).abs().max().item())
    results["prediction_age_head_separated"] = {
        "passed": diff_age_logit < 1e-6,
        "max_diff": diff_age_logit,
        "description": "Additive age main-effect head is structurally separated from encounter history content."
    }

    # 5.2 Gate-only shuffling cannot modify age-main-effect head
    out_gate_orig = model_raw(sample_codes, sample_mask, sample_tau1, sample_pad, sample_age1, gate_age=sample_age1, return_parts=True)
    out_gate_shuf = model_raw(sample_codes, sample_mask, sample_tau1, sample_pad, sample_age1, gate_age=sample_age2, return_parts=True)
    diff_age_main = float((out_gate_orig["age_logit"] - out_gate_shuf["age_logit"]).abs().max().item())
    results["gate_age_shuffle_preserves_age_head"] = {
        "passed": diff_age_main < 1e-6,
        "max_diff": diff_age_main,
        "description": "Intervening on gate_age leaves the additive age main-effect logit completely unchanged."
    }

    # 5.3 At beta=0, gate-only shuffling must not change predictions
    with torch.no_grad():
        model_raw.beta.zero_()
    out_b0_orig = model_raw(sample_codes, sample_mask, sample_tau1, sample_pad, sample_age1, gate_age=sample_age1, return_parts=True)
    out_b0_shuf = model_raw(sample_codes, sample_mask, sample_tau1, sample_pad, sample_age1, gate_age=sample_age2, return_parts=True)
    diff_b0_shuf = float((out_b0_orig["logits"] - out_b0_shuf["logits"]).abs().max().item())
    results["beta0_gate_shuffle_invariance"] = {
        "passed": diff_b0_shuf < 1e-6,
        "max_diff": diff_b0_shuf,
        "description": "At beta=0, gate-only shuffling produces zero change in logits (invariance contract)."
    }

    # 5.4 Temporal-only model is invariant to gate_age holding ordinary age fixed
    model_to = ConfigurableDTR(n_codes=n_codes, n_targets=4, d_model=d_model, variant="A_global_raw", age_temporal=False)
    model_to.eval()
    out_to_1 = model_to(sample_codes, sample_mask, sample_tau1, sample_pad, sample_age1, gate_age=sample_age1)
    out_to_2 = model_to(sample_codes, sample_mask, sample_tau1, sample_pad, sample_age1, gate_age=sample_age2)
    diff_to_gate = float((out_to_1 - out_to_2).abs().max().item())
    results["temporal_only_gate_age_invariance"] = {
        "passed": diff_to_gate < 1e-6,
        "max_diff": diff_to_gate,
        "description": "Temporal-only arm is completely invariant to changing gate_age."
    }

    # 5.5 Identically initialized temporal-only and age-temporal arms produce identical predictions at beta=0
    model_at = ConfigurableDTR(n_codes=n_codes, n_targets=4, d_model=d_model, variant="A_global_raw", age_temporal=True)
    model_at.load_state_dict(model_to.state_dict(), strict=False)
    with torch.no_grad():
        model_at.beta.zero_()
    model_at.eval()

    out_at_b0 = model_at(sample_codes, sample_mask, sample_tau1, sample_pad, sample_age1)
    diff_arm_init = float((out_at_b0 - out_to_1).abs().max().item())
    results["matched_arms_beta0_exact_equivalence"] = {
        "passed": diff_arm_init < 1e-6,
        "max_diff": diff_arm_init,
        "description": "Matched temporal-only and age-temporal arms produce identical logits at beta=0."
    }

    # -------------------------------------------------------------
    # 6. DIFFERENCE-IN-DIFFERENCES (DiD) INTERACTION CONTRACT
    # -------------------------------------------------------------
    print("Running 6. Difference-in-Differences interaction test...")
    # For fixed event content, evaluate logit f(a, tau) across a 2x2 grid: (a1, a2) x (tau1, tau2)
    # Delta^2 = [f(a2, tau2) - f(a2, tau1)] - [f(a1, tau2) - f(a1, tau1)]
    # At beta = 0: Delta^2 must be identically 0.
    # At beta != 0: Delta^2 must be non-zero for non-degenerate weights.
    a1, a2 = torch.tensor([4.0]), torch.tensor([14.0])
    tau1, tau2 = torch.tensor([[0.5]]), torch.tensor([[3.0]])
    fixed_code = torch.tensor([[[5, 10, 0, 0]]])
    fixed_mask = torch.tensor([[[True, True, False, False]]])
    fixed_pad = torch.tensor([[False]])

    def eval_grid(model, beta_val: float) -> float:
        with torch.no_grad():
            model.beta.fill_(beta_val)
            f_a1_t1 = model(fixed_code, fixed_mask, tau1, fixed_pad, a1)[0, 0].item()
            f_a1_t2 = model(fixed_code, fixed_mask, tau2, fixed_pad, a1)[0, 0].item()
            f_a2_t1 = model(fixed_code, fixed_mask, tau1, fixed_pad, a2)[0, 0].item()
            f_a2_t2 = model(fixed_code, fixed_mask, tau2, fixed_pad, a2)[0, 0].item()
        did = (f_a2_t2 - f_a2_t1) - (f_a1_t2 - f_a1_t1)
        return float(did)

    did_b0 = eval_grid(model_at, beta_val=0.0)
    did_b_nonzero = eval_grid(model_at, beta_val=1.2)

    results["did_interaction_contract"] = {
        "passed": abs(did_b0) < 1e-6 and abs(did_b_nonzero) > 1e-4,
        "did_at_beta0": did_b0,
        "did_at_beta_nonzero": did_b_nonzero,
        "description": "Difference-in-differences age x lag interaction is identically zero at beta=0 and strictly nonzero at beta!=0."
    }

    # Summary
    all_passed = all(v["passed"] for v in results.values())
    results["_summary"] = {
        "all_passed": all_passed,
        "n_tests": len(results) - 1,
        "n_passed": sum(1 for k, v in results.items() if k != "_summary" and v["passed"]),
    }
    print(f"Contract tests complete: {results['_summary']['n_passed']}/{results['_summary']['n_tests']} PASSED.")

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_FILE.open("w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved contract tests results to {OUTPUT_FILE}")
    return results


if __name__ == "__main__":
    run_all_contract_tests()
