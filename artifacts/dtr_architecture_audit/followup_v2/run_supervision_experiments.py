"""Controlled Supervision Experiments (G0, G1, G2, G3) across Scenarios S0-S3.

Experiments:
  G0: Standard mean BCE over all 32 targets
  G1: Loss computed ONLY over the 8 interaction targets (targets 0..7)
  G2: Group-balanced loss: (L_inter + L_temp + L_age + L_content + L_null) / 5
  G3: Staged optimization:
      Stage 1: Freeze beta and theta0, train content representations and heads (10 epochs)
      Stage 2: Freeze content/heads, train beta and theta0 on interaction loss (5 epochs)
      Stage 3: Joint fine-tuning (5 epochs)

Evaluates:
  - beta recovery
  - surface RMSE against ground truth
  - Gate-only shuffle delta-BCE
  - beta=0 ablation delta-BCE
  - Interaction-target AUROC, AUPRC, BCE

Saves to:
  artifacts/dtr_architecture_audit/followup_v2/optimization_comparison.csv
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
def evaluate_regime(
    model: ConfigurableDTR,
    loader,
    device: torch.device,
    beta_true: float,
) -> dict[str, float]:
    model.eval()
    all_y = []
    all_logits = []
    all_logits_gate_shuf = []
    all_logits_b0 = []

    # Get shuffled ages for gate shuffle
    ages_list = []
    for batch in loader:
        ages_list.append(batch["age"])
    full_ages = torch.cat(ages_list, dim=0)
    perm = torch.randperm(full_ages.size(0))
    shuffled_ages = full_ages[perm].to(device)

    ptr = 0
    for batch in loader:
        b = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
        bsz = b["age"].size(0)
        g_shuf = shuffled_ages[ptr : ptr + bsz]
        ptr += bsz

        # Normal forward
        l_norm = model(
            enc_code_ids=b["enc_code_ids"],
            enc_code_mask=b["enc_code_mask"],
            enc_tau=b["enc_tau"],
            enc_padding_mask=b["enc_padding_mask"],
            age=b["age"],
        )
        # Gate shuffle forward (gate_age shuffled, age head unchanged)
        l_gshuf = model(
            enc_code_ids=b["enc_code_ids"],
            enc_code_mask=b["enc_code_mask"],
            enc_tau=b["enc_tau"],
            enc_padding_mask=b["enc_padding_mask"],
            age=b["age"],
            gate_age=g_shuf,
        )
        # beta = 0 ablation forward
        l_b0 = model(
            enc_code_ids=b["enc_code_ids"],
            enc_code_mask=b["enc_code_mask"],
            enc_tau=b["enc_tau"],
            enc_padding_mask=b["enc_padding_mask"],
            age=b["age"],
            beta_zero=True,
        )

        all_y.append(b["labels"].cpu().numpy())
        all_logits.append(l_norm.cpu().numpy())
        all_logits_gate_shuf.append(l_gshuf.cpu().numpy())
        all_logits_b0.append(l_b0.cpu().numpy())

    y_true = np.concatenate(all_y, axis=0)
    logits = np.concatenate(all_logits, axis=0)
    logits_gshuf = np.concatenate(all_logits_gate_shuf, axis=0)
    logits_b0 = np.concatenate(all_logits_b0, axis=0)

    # Interaction targets are index 0..7
    y_inter = y_true[:, :8]
    l_inter = logits[:, :8]
    l_inter_gshuf = logits_gshuf[:, :8]
    l_inter_b0 = logits_b0[:, :8]

    m_norm = classification_metrics(y_inter, l_inter)
    m_gshuf = classification_metrics(y_inter, l_inter_gshuf)
    m_b0 = classification_metrics(y_inter, l_inter_b0)

    delta_bce_gate_shuf = m_gshuf["bce"] - m_norm["bce"]
    delta_bce_b0 = m_b0["bce"] - m_norm["bce"]
    surface_rmse = compute_surface_rmse(model, beta_true, device)

    return {
        "inter_auroc": m_norm.get("micro_auroc", float("nan")),
        "inter_auprc": m_norm.get("micro_auprc", float("nan")),
        "inter_bce": m_norm["bce"],
        "delta_bce_gate_shuf": delta_bce_gate_shuf,
        "delta_bce_b0": delta_bce_b0,
        "surface_rmse": surface_rmse,
        "learned_beta": float(model.beta.item()),
        "learned_theta0": float(model.theta0.item()),
    }


def train_regime(
    regime: str,
    scenario_name: str,
    sc_info: dict[str, Any],
    train_loader,
    val_loader,
    test_loader,
    info: dict[str, Any],
    device: torch.device,
    max_epochs: int = 15,
    seed: int = 42,
) -> dict[str, Any]:
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = ConfigurableDTR(
        n_codes=info["n_codes"],
        n_targets=info["n_targets"],
        d_model=64,
        variant="C_content_raw",
        age_temporal=True,
        identifiable_biases=True,
    ).to(device)

    temporal_params = [model.theta0, model.beta]
    temporal_ids = {id(p) for p in temporal_params}
    base_params = [p for p in model.parameters() if id(p) not in temporal_ids and p.requires_grad]

    target_groups = {
        "interaction": list(range(0, 8)),
        "temporal_only": list(range(8, 14)),
        "age_only": list(range(14, 20)),
        "content_only": list(range(20, 26)),
        "null": list(range(26, 32)),
    }

    opt = AdamW([
        {"params": base_params, "lr": 1e-3, "weight_decay": 1e-2},
        {"params": temporal_params, "lr": 1e-2, "weight_decay": 0.0},
    ])
    loss_fn = nn.BCEWithLogitsLoss()

    best_val_loss = float("inf")
    best_sd = None

    for epoch in range(1, max_epochs + 1):
        model.train()

        # Handle G3 staging
        if regime == "G3":
            if epoch <= 6:
                # Stage 1: Freeze temporal parameters
                model.beta.requires_grad_(False)
                model.theta0.requires_grad_(False)
                for p in base_params:
                    p.requires_grad_(True)
            elif epoch <= 11:
                # Stage 2: Freeze base parameters, train temporal
                model.beta.requires_grad_(True)
                model.theta0.requires_grad_(True)
                for p in base_params:
                    p.requires_grad_(False)
            else:
                # Stage 3: Joint fine-tuning
                model.beta.requires_grad_(True)
                model.theta0.requires_grad_(True)
                for p in base_params:
                    p.requires_grad_(True)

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

            if regime == "G0":
                # All 32 targets standard mean BCE
                loss = loss_fn(logits, b["labels"])
            elif regime == "G1":
                # Only 8 interaction targets
                loss = F.binary_cross_entropy_with_logits(logits[:, :8], b["labels"][:, :8])
            elif regime == "G2":
                # Group-balanced loss
                g_losses = []
                for grp_indices in target_groups.values():
                    g_losses.append(F.binary_cross_entropy_with_logits(logits[:, grp_indices], b["labels"][:, grp_indices]))
                loss = sum(g_losses) / len(g_losses)
            elif regime == "G3":
                # In stage 2 (temporal training), focus loss on interaction targets
                if 7 <= epoch <= 11:
                    loss = F.binary_cross_entropy_with_logits(logits[:, :8], b["labels"][:, :8])
                else:
                    loss = loss_fn(logits, b["labels"])

            loss.backward()
            opt.step()

        # Validation on interaction loss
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
                vl = F.binary_cross_entropy_with_logits(logits[:, :8], b["labels"][:, :8])
                val_losses.append(vl.item())

        mean_val_loss = float(np.mean(val_losses))
        if mean_val_loss < best_val_loss:
            best_val_loss = mean_val_loss
            best_sd = {k: v.clone() for k, v in model.state_dict().items()}

    # Load best checkpoint and evaluate
    if best_sd is not None:
        model.load_state_dict(best_sd)

    metrics = evaluate_regime(model, test_loader, device, sc_info["beta_true"])
    metrics["regime"] = regime
    metrics["scenario"] = scenario_name
    metrics["beta_true"] = sc_info["beta_true"]
    return metrics


def run_all_supervision_experiments():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Running Controlled Supervision Experiments (G0, G1, G2, G3) on {device}...")

    results = []
    regimes = ["G0", "G1", "G2", "G3"]

    for sc_name, sc_info in SCENARIOS.items():
        print(f"\n========================================================")
        print(f" Scenario: {sc_name} (beta_true = {sc_info['beta_true']})")
        print(f"========================================================")

        train_loader, val_loader, test_loader, vocab, info = make_dtr_loaders(
            sc_info["dir"], batch_size=64, target_idx=None
        )

        for reg in regimes:
            print(f"--- Running Regime {reg} on {sc_name} ---", flush=True)
            res = train_regime(
                regime=reg,
                scenario_name=sc_name,
                sc_info=sc_info,
                train_loader=train_loader,
                val_loader=val_loader,
                test_loader=test_loader,
                info=info,
                device=device,
                max_epochs=15,
            )
            results.append(res)
            print(
                f"  [{reg}] beta: {res['learned_beta']:+.4f} (True: {res['beta_true']:+.1f}), "
                f"Surface RMSE: {res['surface_rmse']:.4f}, "
                f"Inter AUROC: {res['inter_auroc']:.4f}, Inter BCE: {res['inter_bce']:.4f}, "
                f"Gate Shuffle ΔBCE: {res['delta_bce_gate_shuf']:+.5f}, Beta0 ΔBCE: {res['delta_bce_b0']:+.5f}",
                flush=True,
            )

    df = pd.DataFrame(results)
    out_csv = REPO_ROOT / "artifacts/dtr_architecture_audit/followup_v2/optimization_comparison.csv"
    df.to_csv(out_csv, index=False)
    print(f"\nSaved supervision comparison results to {out_csv}")
    return df


if __name__ == "__main__":
    run_all_supervision_experiments()
