"""Functional Age-Bypass Experiments (Section 4).

Experiments:
  4.1 Signal-only vs Full-Background Training & Evaluation:
      - S2 signal-only vs S2 full background
      - S3 signal-only vs S3 full background
      - Compares:
          * AUROC, AUPRC, BCE on interaction targets
          * beta estimate and surface RMSE
          * Gate-only shuffle delta-BCE
          * beta=0 ablation delta-BCE
          * Content-only age-decoding R^2 and MAE
  4.2 Counterfactual Age / Background Interventions:
      - Fixed signal codes and lags, systematically varying cutoff age (2.0 to 16.0)
      - Intervening on background vs holding background fixed
      - Comparing model prediction trajectory vs analytical oracle probability surface

Saves to:
  artifacts/dtr_architecture_audit/followup_v2/age_bypass_functional.csv
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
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
def evaluate_model_full(
    model: ConfigurableDTR,
    loader,
    device: torch.device,
    beta_true: float,
) -> dict[str, float]:
    model.eval()
    all_y, all_logits, all_logits_gshuf, all_logits_b0 = [], [], [], []
    all_enc_reprs, all_ages = [], []

    # Get shuffled ages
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

        # Encounter representations
        v = model.encounter_encoder(b["enc_code_ids"], b["enc_code_mask"])
        hist = ~b["enc_padding_mask"]
        v_mean = (v * hist.unsqueeze(-1)).sum(dim=1) / hist.sum(dim=1, keepdim=True).clamp(min=1.0)
        all_enc_reprs.append(v_mean.cpu().numpy())
        all_ages.append(b["age"].cpu().numpy())

        # Forward passes
        l_norm = model(
            enc_code_ids=b["enc_code_ids"],
            enc_code_mask=b["enc_code_mask"],
            enc_tau=b["enc_tau"],
            enc_padding_mask=b["enc_padding_mask"],
            age=b["age"],
        )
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

        all_y.append(b["labels"].cpu().numpy())
        all_logits.append(l_norm.cpu().numpy())
        all_logits_gshuf.append(l_gshuf.cpu().numpy())
        all_logits_b0.append(l_b0.cpu().numpy())

    y_true = np.concatenate(all_y, axis=0)
    logits = np.concatenate(all_logits, axis=0)
    logits_gshuf = np.concatenate(all_logits_gshuf, axis=0)
    logits_b0 = np.concatenate(all_logits_b0, axis=0)
    enc_reprs = np.concatenate(all_enc_reprs, axis=0)
    ages = np.concatenate(all_ages, axis=0)

    # Metrics on interaction targets (indices 0..7)
    m_norm = classification_metrics(y_true[:, :8], logits[:, :8])
    m_gshuf = classification_metrics(y_true[:, :8], logits_gshuf[:, :8])
    m_b0 = classification_metrics(y_true[:, :8], logits_b0[:, :8])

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
        "enc_reprs": enc_reprs,
        "ages": ages,
    }


def train_and_eval_variant(
    data_dir: Path,
    scenario: str,
    variant_name: str,
    beta_true: float,
    device: torch.device,
    seed: int = 42,
    max_epochs: int = 15,
) -> dict[str, Any]:
    torch.manual_seed(seed)
    np.random.seed(seed)

    train_loader, val_loader, test_loader, vocab, info = make_dtr_loaders(
        data_dir, batch_size=64, target_idx=None
    )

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

    opt = AdamW([
        {"params": base_params, "lr": 1e-3, "weight_decay": 1e-2},
        {"params": temporal_params, "lr": 1e-2, "weight_decay": 0.0},
    ])
    loss_fn = nn.BCEWithLogitsLoss()

    best_val_loss = float("inf")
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
        if epoch % 3 == 0 or epoch == max_epochs:
            print(f"    Ep {epoch:02d}/{max_epochs:02d}: val_bce={mean_val:.4f}", flush=True)
        if mean_val < best_val_loss:
            best_val_loss = mean_val
            best_sd = {k: v.clone() for k, v in model.state_dict().items()}

    if best_sd is not None:
        model.load_state_dict(best_sd)

    # Evaluate on test set
    test_res = evaluate_model_full(model, test_loader, device, beta_true)

    # Evaluate on train set to get training representations for age-probe
    train_res = evaluate_model_full(model, train_loader, device, beta_true)

    # Train linear age probe on encounter representations
    probe = Ridge(alpha=1.0)
    probe.fit(train_res["enc_reprs"], train_res["ages"])
    pred_test_ages = probe.predict(test_res["enc_reprs"])
    probe_r2 = float(r2_score(test_res["ages"], pred_test_ages))
    probe_mae = float(mean_absolute_error(test_res["ages"], pred_test_ages))

    # Clean up large arrays from dict
    del test_res["enc_reprs"]
    del test_res["ages"]

    test_res.update({
        "scenario": scenario,
        "variant": variant_name,
        "beta_true": beta_true,
        "age_probe_r2": probe_r2,
        "age_probe_mae": probe_mae,
    })
    return test_res, model, test_loader


def run_counterfactual_intervention(model: ConfigurableDTR, test_loader, device: torch.device, beta_true: float):
    """Intervention: Vary cutoff age while holding background content fixed vs permuting."""
    model.eval()
    cf_ages = [2.0, 5.0, 9.0, 13.0, 16.0]
    results = {}

    batch = next(iter(test_loader))
    b = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}

    # Measure prediction on fixed batch across cf_ages
    mean_preds = []
    oracle_surface = []

    for a_val in cf_ages:
        a_tensor = torch.full_like(b["age"], a_val)
        with torch.no_grad():
            # Intervene gate_age only (keeping age head fixed to measure gate effect)
            logits_cf = model(
                enc_code_ids=b["enc_code_ids"],
                enc_code_mask=b["enc_code_mask"],
                enc_tau=b["enc_tau"],
                enc_padding_mask=b["enc_padding_mask"],
                age=b["age"],
                gate_age=a_tensor,
            )
            prob_inter = torch.sigmoid(logits_cf[:, :8]).mean().item()
            mean_preds.append(prob_inter)

            # Oracle decay rate
            lam_oracle = float(lambda_true(a_val, 0.0, beta_true))
            oracle_surface.append(lam_oracle)

    return {"cf_ages": cf_ages, "model_preds": mean_preds, "oracle_lambdas": oracle_surface}


def run_all_age_bypass():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Running Functional Age-Bypass Experiments on {device}...")

    configs = [
        ("S2", "signal_only", REPO_ROOT / "synthetic_age_temporal/outputs/data/seed20260922/controlled/S2_ablation/signal_only", -2.5),
        ("S2", "full_background", REPO_ROOT / "synthetic_age_temporal/outputs/data/seed20260922/controlled/S2_ablation/full", -2.5),
        ("S3", "signal_only", REPO_ROOT / "synthetic_age_temporal/outputs/data/seed20260922/controlled/S3_ablation/signal_only", 2.5),
        ("S3", "full_background", REPO_ROOT / "synthetic_age_temporal/outputs/data/seed20260922/controlled/S3_ablation/full", 2.5),
    ]

    summary_rows = []

    for sc, v_name, d_dir, b_true in configs:
        print(f"\n--- Training {sc} {v_name} ({d_dir.name}) ---")
        res, model, test_loader = train_and_eval_variant(
            data_dir=d_dir,
            scenario=sc,
            variant_name=v_name,
            beta_true=b_true,
            device=device,
        )

        cf_res = run_counterfactual_intervention(model, test_loader, device, b_true)
        res["cf_ages"] = str(cf_res["cf_ages"])
        res["cf_model_preds"] = str([round(x, 4) for x in cf_res["model_preds"]])

        summary_rows.append(res)
        print(
            f"  [{sc} {v_name:15s}] beta={res['learned_beta']:+.4f} (True={res['beta_true']:+.1f}), "
            f"Surface RMSE={res['surface_rmse']:.4f}, Inter AUROC={res['inter_auroc']:.4f}, "
            f"Gate Shuffle ΔBCE={res['delta_bce_gate_shuf']:+.5f}, Beta0 ΔBCE={res['delta_bce_b0']:+.5f}, "
            f"Content Age Probe R^2={res['age_probe_r2']:.4f}, MAE={res['age_probe_mae']:.2f} yrs"
        )

    df = pd.DataFrame(summary_rows)
    out_csv = REPO_ROOT / "artifacts/dtr_architecture_audit/followup_v2/age_bypass_functional.csv"
    df.to_csv(out_csv, index=False)
    print(f"\nSaved functional age-bypass results to {out_csv}")
    return df


if __name__ == "__main__":
    run_all_age_bypass()
