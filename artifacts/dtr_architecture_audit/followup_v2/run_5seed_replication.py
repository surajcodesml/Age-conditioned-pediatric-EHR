"""Five-Seed Replicated Architecture Comparison (Section 3).

Evaluates:
  - Variant A: Global scalar decay + raw additive aggregation (A_global_raw)
  - Variant B: Global scalar decay + mass-aware weighted mean (B_global_mass, reference)
  - Variant C: Content-dependent persistence + raw additive aggregation (C_content_raw)
  - Variant D: Content-dependent persistence + mass-aware weighted mean (D_content_mass)

Across Scenarios:
  - S0: Null / no temporal or age effect (beta_true = 0.0)
  - S1: Age main effect only, temporal decay age-independent (beta_true = 0.0)
  - S2: Canonical developmental interaction: younger decays faster (beta_true = -2.5)
  - S3: Inverted developmental interaction: older decays faster (beta_true = +2.5)

Across 5 Matched Seeds:
  Seeds: [42, 43, 44, 45, 46]
  Arms: temporal_only (beta=0 frozen) vs age_temporal (beta learned)

Measures:
  - Predictive: Interaction-target & All-target AUROC, AUPRC, BCE; AT minus TO paired gains
  - Mechanistic: Learned beta, theta0, Surface RMSE, Gate-only shuffle delta-BCE, beta=0 delta-BCE
  - Summary: Mean +/- standard deviation across seeds

Saves to:
  artifacts/dtr_architecture_audit/followup_v2/architecture_comparison_5seed.csv
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "synthetic_age_temporal"))

from artifacts.dtr_architecture_audit.unified_dtr import ConfigurableDTR
from synthetic_age_temporal.config import (
    SURFACE_AGES,
    SURFACE_LAGS_DAYS,
    lambda_true,
    tau_from_days,
)
from synthetic_age_temporal.dataset_dtr import make_dtr_loaders
from synthetic_age_temporal.evaluate import classification_metrics

SCENARIOS = {
    "S0": {"dir": REPO_ROOT / "synthetic_age_temporal/outputs/data/seed20260922/controlled/S0", "beta_true": 0.0},
    "S1": {"dir": REPO_ROOT / "synthetic_age_temporal/outputs/data/seed20260922/controlled/S1", "beta_true": 0.0},
    "S2": {"dir": REPO_ROOT / "synthetic_age_temporal/outputs/data/seed20260922/controlled/S2", "beta_true": -2.5},
    "S3": {"dir": REPO_ROOT / "synthetic_age_temporal/outputs/data/seed20260922/controlled/S3", "beta_true": 2.5},
}

VARIANTS = ["A_global_raw", "B_global_mass", "C_content_raw", "D_content_mass"]
SEEDS = [42, 43, 44, 45, 46]


def compute_surface_rmse(model: ConfigurableDTR, beta_true: float, device: torch.device) -> float:
    ages = np.asarray(SURFACE_AGES, dtype=np.float64)
    lam_t = lambda_true(ages, 0.0, beta_true)
    errs = []
    for a, lt in zip(ages, lam_t):
        age_t = torch.tensor([float(a)], device=device)
        lam_learned = float(model.lambda_of(age_t)[0].item())
        for d in SURFACE_LAGS_DAYS:
            t = float(tau_from_days(d))
            errs.append((math.exp(-lam_learned * t) - math.exp(-lt * t)) ** 2)
    return math.sqrt(np.mean(errs))


@torch.no_grad()
def evaluate_arm(
    model: ConfigurableDTR,
    loader,
    device: torch.device,
    beta_true: float,
    age_temporal: bool,
) -> dict[str, float]:
    model.eval()
    all_y, all_logits = [], []
    all_logits_gshuf, all_logits_b0 = [], []

    # Prepare shuffled ages for gate shuffle
    if age_temporal:
        ages_list = [batch["age"] for batch in loader]
        full_ages = torch.cat(ages_list, dim=0)
        perm = torch.randperm(full_ages.size(0))
        shuffled_ages = full_ages[perm].to(device)

    ptr = 0
    for batch in loader:
        b = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
        bsz = b["age"].size(0)

        l_norm = model(
            enc_code_ids=b["enc_code_ids"],
            enc_code_mask=b["enc_code_mask"],
            enc_tau=b["enc_tau"],
            enc_padding_mask=b["enc_padding_mask"],
            age=b["age"],
        )
        all_y.append(b["labels"].cpu().numpy())
        all_logits.append(l_norm.cpu().numpy())

        if age_temporal:
            g_shuf = shuffled_ages[ptr : ptr + bsz]
            l_gshuf = model(
                enc_code_ids=b["enc_code_ids"],
                enc_code_mask=b["enc_code_mask"],
                enc_tau=b["enc_tau"],
                enc_padding_mask=b["enc_padding_mask"],
                age=b["age"],
                gate_age=g_shuf,
            )
            l_b0 = model(
                enc_code_ids=b["enc_code_ids"],
                enc_code_mask=b["enc_code_mask"],
                enc_tau=b["enc_tau"],
                enc_padding_mask=b["enc_padding_mask"],
                age=b["age"],
                beta_zero=True,
            )
            all_logits_gshuf.append(l_gshuf.cpu().numpy())
            all_logits_b0.append(l_b0.cpu().numpy())
            ptr += bsz

    y_test = np.concatenate(all_y, axis=0)
    logits_test = np.concatenate(all_logits, axis=0)

    m_all = classification_metrics(y_test, logits_test)
    m_inter = classification_metrics(y_test[:, :8], logits_test[:, :8])

    out = {
        "all_bce": m_all["bce"],
        "all_auroc": m_all.get("micro_auroc", float("nan")),
        "all_auprc": m_all.get("micro_auprc", float("nan")),
        "inter_bce": m_inter["bce"],
        "inter_auroc": m_inter.get("micro_auroc", float("nan")),
        "inter_auprc": m_inter.get("micro_auprc", float("nan")),
        "learned_beta": float(model.beta.item()),
        "learned_theta0": float(model.theta0.item()),
        "surface_rmse": compute_surface_rmse(model, beta_true, device),
    }

    if age_temporal:
        logits_gshuf = np.concatenate(all_logits_gshuf, axis=0)
        logits_b0 = np.concatenate(all_logits_b0, axis=0)
        m_gshuf = classification_metrics(y_test[:, :8], logits_gshuf[:, :8])
        m_b0 = classification_metrics(y_test[:, :8], logits_b0[:, :8])
        out["delta_bce_gate_shuf"] = m_gshuf["bce"] - m_inter["bce"]
        out["delta_bce_b0"] = m_b0["bce"] - m_inter["bce"]
    else:
        out["delta_bce_gate_shuf"] = 0.0
        out["delta_bce_b0"] = 0.0

    return out


def train_single_arm(
    scenario_name: str,
    variant: str,
    seed: int,
    age_temporal: bool,
    sc_info: dict[str, Any],
    train_loader,
    val_loader,
    test_loader,
    info: dict[str, Any],
    device: torch.device,
    max_epochs: int = 15,
) -> dict[str, Any]:
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = ConfigurableDTR(
        n_codes=info["n_codes"],
        n_targets=info["n_targets"],
        d_model=64,
        variant=variant,
        age_temporal=age_temporal,
        identifiable_biases=True,
    ).to(device)

    temporal_params = [model.theta0, model.beta]
    temporal_ids = {id(p) for p in temporal_params}
    base_params = [p for p in model.parameters() if id(p) not in temporal_ids and p.requires_grad]

    params = [{"params": base_params, "lr": 1e-3, "weight_decay": 1e-2}]
    if age_temporal:
        params.append({"params": temporal_params, "lr": 1e-2, "weight_decay": 0.0})
    else:
        params.append({"params": [model.theta0], "lr": 1e-2, "weight_decay": 0.0})

    opt = AdamW(params)
    loss_fn = nn.BCEWithLogitsLoss()

    best_val = float("inf")
    best_sd = None

    for epoch in range(1, max_epochs + 1):
        model.train()
        for batch in train_loader:
            b = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
            opt.zero_grad()
            logits = model(
                enc_code_ids=b["enc_code_ids"],
                enc_code_mask=b["enc_code_mask"],
                enc_tau=b["enc_tau"],
                enc_padding_mask=b["enc_padding_mask"],
                age=b["age"],
            )
            loss = loss_fn(logits, b["labels"])
            loss.backward()
            opt.step()

        # Validation
        model.eval()
        val_losses = []
        with torch.no_grad():
            for batch in val_loader:
                b = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
                logits = model(
                    enc_code_ids=b["enc_code_ids"],
                    enc_code_mask=b["enc_code_mask"],
                    enc_tau=b["enc_tau"],
                    enc_padding_mask=b["enc_padding_mask"],
                    age=b["age"],
                )
                vl = loss_fn(logits, b["labels"])
                val_losses.append(vl.item())

        mean_val = float(np.mean(val_losses))
        if mean_val < best_val:
            best_val = mean_val
            best_sd = {k: v.clone() for k, v in model.state_dict().items()}

    if best_sd is not None:
        model.load_state_dict(best_sd)

    metrics = evaluate_arm(model, test_loader, device, sc_info["beta_true"], age_temporal)
    metrics.update({
        "scenario": scenario_name,
        "variant": variant,
        "seed": seed,
        "arm": "age_temporal" if age_temporal else "temporal_only",
        "beta_true": sc_info["beta_true"],
    })
    return metrics


def run_5seed_comparison():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Running Five-Seed Architecture Replication on {device}...")

    out_csv = REPO_ROOT / "artifacts/dtr_architecture_audit/followup_v2/architecture_comparison_5seed.csv"
    summary_rows = []

    for sc_name, sc_info in SCENARIOS.items():
        print(f"\n========================================================")
        print(f" Scenario: {sc_name} (beta_true = {sc_info['beta_true']})")
        print(f"========================================================")

        train_loader, val_loader, test_loader, vocab, info = make_dtr_loaders(
            sc_info["dir"], batch_size=64, target_idx=None
        )

        for variant in VARIANTS:
            for seed in SEEDS:
                # 1. Temporal Only Arm
                res_to = train_single_arm(
                    sc_name, variant, seed, age_temporal=False,
                    sc_info=sc_info, train_loader=train_loader, val_loader=val_loader,
                    test_loader=test_loader, info=info, device=device,
                    max_epochs=10,
                )
                # 2. Age-Temporal Arm
                res_at = train_single_arm(
                    sc_name, variant, seed, age_temporal=True,
                    sc_info=sc_info, train_loader=train_loader, val_loader=val_loader,
                    test_loader=test_loader, info=info, device=device,
                    max_epochs=10,
                )

                row = {
                    "scenario": sc_name,
                    "variant": variant,
                    "seed": seed,
                    "beta_true": sc_info["beta_true"],
                    "to_inter_bce": round(res_to["inter_bce"], 4),
                    "to_inter_auroc": round(res_to["inter_auroc"], 4),
                    "to_inter_auprc": round(res_to["inter_auprc"], 4),
                    "at_inter_bce": round(res_at["inter_bce"], 4),
                    "at_inter_auroc": round(res_at["inter_auroc"], 4),
                    "at_inter_auprc": round(res_at["inter_auprc"], 4),
                    "gain_inter_bce": round(res_to["inter_bce"] - res_at["inter_bce"], 4),
                    "gain_inter_auroc": round(res_at["inter_auroc"] - res_to["inter_auroc"], 4),
                    "gain_inter_auprc": round(res_at["inter_auprc"] - res_to["inter_auprc"], 4),
                    "learned_beta": round(res_at["learned_beta"], 4),
                    "learned_theta0": round(res_at["learned_theta0"], 4),
                    "surface_rmse": round(res_at["surface_rmse"], 4),
                    "delta_bce_gate_shuf": round(res_at["delta_bce_gate_shuf"], 5),
                    "delta_bce_b0": round(res_at["delta_bce_b0"], 5),
                }
                summary_rows.append(row)
                df = pd.DataFrame(summary_rows)
                df.to_csv(out_csv, index=False)
                print(f"    [{sc_name} {variant} seed {seed}] TO AUROC={row['to_inter_auroc']:.4f} -> AT AUROC={row['at_inter_auroc']:.4f} (Δ={row['gain_inter_auroc']:+.4f}), beta={row['learned_beta']:+.4f}", flush=True)

            # Print aggregate across 5 seeds for this variant
            var_rows = [r for r in summary_rows if r["scenario"] == sc_name and r["variant"] == variant]
            mean_gain_auroc = np.mean([r["gain_inter_auroc"] for r in var_rows])
            std_gain_auroc = np.std([r["gain_inter_auroc"] for r in var_rows])
            mean_beta = np.mean([r["learned_beta"] for r in var_rows])
            std_beta = np.std([r["learned_beta"] for r in var_rows])
            mean_rmse = np.mean([r["surface_rmse"] for r in var_rows])
            std_rmse = np.std([r["surface_rmse"] for r in var_rows])

            print(
                f"  [{sc_name} {variant:15s}] (5 seeds) beta: {mean_beta:+.4f} ± {std_beta:.4f} | "
                f"Surface RMSE: {mean_rmse:.4f} ± {std_rmse:.4f} | "
                f"Inter ΔAUROC: {mean_gain_auroc:+.4f} ± {std_gain_auroc:.4f}",
                flush=True,
            )

    print(f"\nSaved 5-seed architecture comparison to {out_csv}")
    return df


if __name__ == "__main__":
    run_5seed_comparison()
