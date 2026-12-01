"""Actual per-encounter learned temporal-decay diagnostics.

Evaluates:
  1. Global scalar-only decay: lambda_scalar(a) = softplus(theta0 + beta * z(a))
  2. Actual per-encounter decay: lambda_m(a) = softplus(theta0 + r^T v_m + beta * z(a))
  3. Distribution across pediatric age bands (<1, 1-5, 6-11, 12-17)
  4. Counterfactual decay on fixed encounter embeddings across multiple ages
  5. Gate values at standard lags (7, 30, 90, 180, 365, 730 days)
  6. Gate values on injected synthetic signal encounters vs oracle gate
  7. True-versus-learned gate RMSE and surface RMSE

Outputs to:
  - artifacts/dtr_architecture_audit/actual_decay_diagnostics.json
  - figures/actual_learned_decay.png
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "synthetic_age_temporal"))

from ladder.cached_data import cached_dtr_loaders
from config import SCENARIO_SPECS, SIGNAL_LAGS_DAYS, lambda_true, tau_from_days
from artifacts.dtr_architecture_audit.unified_dtr import ConfigurableDTR, convert_legacy_checkpoint

OUTPUT_JSON = REPO_ROOT / "artifacts/dtr_architecture_audit/actual_decay_diagnostics.json"
OUTPUT_FIG = REPO_ROOT / "artifacts/dtr_architecture_audit/figures/actual_learned_decay.png"


def run_actual_decay_diagnostics():
    device = torch.device("cpu")
    print("Loading test loader for scenario S2...")
    _, _, test_loader, vocab, info = cached_dtr_loaders("S2", data_seed=20260922, batch_size=32)
    n_codes = int(info["n_codes"])
    n_targets = int(info["n_targets"])

    # Load C00 trained checkpoint
    ckpt_path = REPO_ROOT / "artifacts/dtr_atomic_followup/C00_current_dtr/s2/age_temporal/seed_0/checkpoint_best.pt"
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    legacy_sd = {k.replace("base.", ""): v for k, v in ckpt["state_dict"].items()}

    model = ConfigurableDTR(
        n_codes=n_codes,
        n_targets=n_targets,
        d_model=64,
        variant="C_content_raw",
        age_temporal=True,
        identifiable_biases=True,
    )
    converted_sd = convert_legacy_checkpoint(legacy_sd, model)
    model.load_state_dict(converted_sd)
    model.eval()

    all_lambdas = []
    all_offsets = []
    all_ages = []
    all_taus = []
    all_is_signal = []
    all_v = []

    with torch.no_grad():
        for b in test_loader:
            parts = model(
                enc_code_ids=b["enc_code_ids"],
                enc_code_mask=b["enc_code_mask"],
                enc_tau=b["enc_tau"],
                enc_padding_mask=b["enc_padding_mask"],
                age=b["age"],
                return_parts=True,
            )
            hist = ~b["enc_padding_mask"]
            lam = parts["lambda"]
            off = parts["offset"]
            tau = b["enc_tau"]
            n_sig = b["enc_n_signal"]
            age_b = b["age"]
            v = parts["v"]

            for i in range(b["age"].shape[0]):
                m_valid = hist[i]
                if not m_valid.any():
                    continue
                a_i = float(age_b[i].item())
                lam_i = lam[i][m_valid].cpu().numpy()
                off_i = off[i][m_valid].cpu().numpy()
                tau_i = tau[i][m_valid].cpu().numpy()
                sig_i = (n_sig[i][m_valid] > 0).cpu().numpy()
                v_i = v[i][m_valid].cpu().numpy()

                all_lambdas.extend(lam_i.tolist())
                all_offsets.extend(off_i.tolist())
                all_ages.extend([a_i] * len(lam_i))
                all_taus.extend(tau_i.tolist())
                all_is_signal.extend(sig_i.tolist())
                all_v.append(v_i)

    lambdas = np.array(all_lambdas)
    offsets = np.array(all_offsets)
    ages = np.array(all_ages)
    taus = np.array(all_taus)
    is_signal = np.array(all_is_signal, dtype=bool)

    # 1. Global scalar-only decay curve
    probe_ages = np.linspace(0.5, 18.0, 100)
    z_probe = (probe_ages - 9.0) / 9.0
    th0 = float(model.theta0.item())
    beta = float(model.beta.item())
    global_lambda_curve = np.log1p(np.exp(th0 + beta * z_probe))

    # 2. Per-encounter decay distributions by age band
    age_bands = [
        ("<1", 0.0, 1.0),
        ("1-5", 1.0, 6.0),
        ("6-11", 6.0, 12.0),
        ("12-17", 12.0, 18.01),
    ]
    band_stats = {}
    for name, lo, hi in age_bands:
        mask = (ages >= lo) & (ages < hi)
        if not np.any(mask):
            continue
        sub_lam = lambdas[mask]
        sub_off = offsets[mask]
        band_stats[name] = {
            "n_encounters": int(np.sum(mask)),
            "lambda_median": float(np.median(sub_lam)),
            "lambda_mean": float(np.mean(sub_lam)),
            "lambda_std": float(np.std(sub_lam)),
            "lambda_q10": float(np.percentile(sub_lam, 10)),
            "lambda_q25": float(np.percentile(sub_lam, 25)),
            "lambda_q75": float(np.percentile(sub_lam, 75)),
            "lambda_q90": float(np.percentile(sub_lam, 90)),
            "lambda_min": float(np.min(sub_lam)),
            "lambda_max": float(np.max(sub_lam)),
            "offset_mean": float(np.mean(sub_off)),
            "offset_std": float(np.std(sub_off)),
        }

    # 3. Counterfactual decay on fixed encounter embeddings across ages
    # Pick 200 random valid encounters
    v_all = np.concatenate(all_v, axis=0)
    sample_idx = np.random.choice(v_all.shape[0], size=min(200, v_all.shape[0]), replace=False)
    v_sample = torch.from_numpy(v_all[sample_idx]).float()
    with torch.no_grad():
        r_v = model.persistence_projection(v_sample).squeeze(-1).numpy()  # [N_sample]

    cf_ages = [0.5, 3.0, 6.0, 9.0, 12.0, 15.0, 18.0]
    cf_decay_stats = {}
    for a in cf_ages:
        z_a = (a - 9.0) / 9.0
        lam_cf = np.log1p(np.exp(th0 + r_v + beta * z_a))
        cf_decay_stats[str(a)] = {
            "mean_lambda": float(np.mean(lam_cf)),
            "median_lambda": float(np.median(lam_cf)),
            "std_lambda": float(np.std(lam_cf)),
            "min_lambda": float(np.min(lam_cf)),
            "max_lambda": float(np.max(lam_cf)),
        }

    # 4. Gate values at standard lags (7, 30, 90, 180, 365, 730 days) across age 3 vs 15
    standard_lags = [7.0, 30.0, 90.0, 180.0, 365.0, 730.0]
    standard_taus = tau_from_days(standard_lags)
    gate_lag_table = {}
    for lag_days, tau_val in zip(standard_lags, standard_taus):
        gate_lag_table[f"lag_{int(lag_days)}d"] = {}
        for test_age in [3.0, 9.0, 15.0]:
            z_a = (test_age - 9.0) / 9.0
            # median content gate
            lam_median = np.median(np.log1p(np.exp(th0 + r_v + beta * z_a)))
            g_median = np.exp(-lam_median * tau_val)
            g_scalar = np.exp(-np.log1p(np.exp(th0 + beta * z_a)) * tau_val)
            gate_lag_table[f"lag_{int(lag_days)}d"][f"age_{int(test_age)}"] = {
                "gate_median_content": float(g_median),
                "gate_scalar": float(g_scalar),
            }

    # 5. Gate RMSE on injected synthetic signal encounters
    signal_g_learned = np.exp(-lambdas[is_signal] * taus[is_signal])
    signal_ages = ages[is_signal]
    signal_taus = taus[is_signal]
    spec_s2 = SCENARIO_SPECS["S2"]
    # S2 ground truth generator lambda: lambda_true(a, theta0, beta) for S2
    signal_lam_true = np.array([lambda_true(a, spec_s2.theta0, spec_s2.beta_true) for a in signal_ages])
    signal_g_true = np.exp(-signal_lam_true * signal_taus)

    gate_signal_rmse = float(np.sqrt(np.mean((signal_g_learned - signal_g_true) ** 2)))
    gate_signal_mae = float(np.mean(np.abs(signal_g_learned - signal_g_true)))

    # Surface RMSE across 5x5 grid: ages [3, 6, 9, 12, 15] x lags [30, 90, 180, 365, 730]
    grid_ages = [3.0, 6.0, 9.0, 12.0, 15.0]
    grid_lags = [30.0, 90.0, 180.0, 365.0, 730.0]
    grid_taus = tau_from_days(grid_lags)
    surface_errors = []
    for a in grid_ages:
        lam_t = lambda_true(a, spec_s2.theta0, spec_s2.beta_true)
        z_a = (a - 9.0) / 9.0
        lam_l = np.median(np.log1p(np.exp(th0 + r_v + beta * z_a)))
        for t in grid_taus:
            g_t = np.exp(-lam_t * t)
            g_l = np.exp(-lam_l * t)
            surface_errors.append((g_l - g_t) ** 2)
    surface_rmse = float(np.sqrt(np.mean(surface_errors)))

    report = {
        "architecture": "C_content_raw (trained C00 reference)",
        "learned_theta0": th0,
        "learned_beta": beta,
        "n_total_valid_encounters": len(lambdas),
        "n_signal_encounters": int(np.sum(is_signal)),
        "global_scalar_decay_range": [float(np.min(global_lambda_curve)), float(np.max(global_lambda_curve))],
        "band_statistics": band_stats,
        "counterfactual_decay_stats": cf_decay_stats,
        "gate_at_standard_lags": gate_lag_table,
        "gate_signal_rmse": gate_signal_rmse,
        "gate_signal_mae": gate_signal_mae,
        "age_lag_surface_rmse": surface_rmse,
    }

    print("\n=== ACTUAL LEARNED TEMPORAL-DECAY REPORT ===")
    print(f"Learned theta0: {th0:.4f}, beta: {beta:.4f}")
    print(f"Signal Gate RMSE:  {gate_signal_rmse:.4f}")
    print(f"Surface RMSE:      {surface_rmse:.4f}")
    print("\nDecay distributions by age band:")
    for b_name, s in band_stats.items():
        print(f"  {b_name:6s}: median={s['lambda_median']:.4f}, mean={s['lambda_mean']:.4f} +/- {s['lambda_std']:.4f}, "
              f"IQR=[{s['lambda_q25']:.4f}, {s['lambda_q75']:.4f}]")

    print("\nGate values at standard lags (median content):")
    for lag_k, age_dict in gate_lag_table.items():
        print(f"  {lag_k:8s} | Age 3: {age_dict['age_3']['gate_median_content']:.4f} | "
              f"Age 9: {age_dict['age_9']['gate_median_content']:.4f} | Age 15: {age_dict['age_15']['gate_median_content']:.4f}")

    # Plot figure
    plt.figure(figsize=(10, 5))
    plt.subplot(1, 2, 1)
    plt.plot(probe_ages, global_lambda_curve, "k--", label=r"Global scalar $\lambda(a)$", linewidth=2)
    for a in cf_ages:
        z_a = (a - 9.0) / 9.0
        lam_cf = np.log1p(np.exp(th0 + r_v + beta * z_a))
        plt.scatter([a] * len(lam_cf), lam_cf, alpha=0.15, color="teal", s=10)
    plt.title(r"Actual Per-Encounter Decay $\lambda_m(a)$ vs Age")
    plt.xlabel("Age (years)")
    plt.ylabel(r"Decay Rate $\lambda$")
    plt.grid(True, alpha=0.3)
    plt.legend()

    plt.subplot(1, 2, 2)
    for a in [3.0, 9.0, 15.0]:
        z_a = (a - 9.0) / 9.0
        lam_med = np.median(np.log1p(np.exp(th0 + r_v + beta * z_a)))
        days = np.linspace(0, 730, 200)
        taus_curve = tau_from_days(days)
        plt.plot(days, np.exp(-lam_med * taus_curve), label=f"Age {int(a)} yr")
    plt.title("Actual Temporal Gate $g(a, \Delta t)$ Decay Curves")
    plt.xlabel(r"Lag $\Delta t$ (days)")
    plt.ylabel("Retention Gate $g$")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()

    OUTPUT_FIG.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(OUTPUT_FIG, dpi=150)
    plt.close()
    print(f"Saved figure to {OUTPUT_FIG}")

    with OUTPUT_JSON.open("w") as f:
        json.dump(report, f, indent=2)
    print(f"Saved diagnostics to {OUTPUT_JSON}")


if __name__ == "__main__":
    run_actual_decay_diagnostics()
