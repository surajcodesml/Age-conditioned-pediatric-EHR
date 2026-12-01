"""Matched Synthetic Comparison of DTR Architecture Variants A, B, C, D across S0-S3.

Evaluates:
- Variant A: A_global_raw (Global scalar decay, raw additive aggregation)
- Variant B: B_global_mass (Global scalar decay, mass-preserving aggregation)
- Variant C: C_content_raw (Content-dependent decay, raw additive aggregation)
- Variant D: D_content_mass (Content-dependent decay, mass-preserving aggregation)

Across scenarios:
- S0: Null / no temporal or age effect
- S1: Age-invariant temporal decay
- S2: Canonical age-dependent decay (younger decays faster, beta = -2.5)
- S3: Inverted age-dependent decay (older decays faster, beta = +2.5)

Matched arms:
- temporal_only (beta = 0 frozen)
- age_temporal (beta trainable, init 0)

Outputs:
- artifacts/dtr_architecture_audit/architecture_comparison.csv
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.nn import BCEWithLogitsLoss
from torch.optim import AdamW

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "synthetic_age_temporal"))

from artifacts.dtr_architecture_audit.unified_dtr import ConfigurableDTR
from synthetic_age_temporal.config import (
    PROBE_AGES,
    SURFACE_AGES,
    SURFACE_LAGS_DAYS,
    lambda_true,
    tau_from_days,
)
from synthetic_age_temporal.dataset_dtr import make_dtr_loaders
from synthetic_age_temporal.evaluate import classification_metrics

SCENARIOS = {
    "S0": {
        "dir": REPO_ROOT / "synthetic_age_temporal/outputs/data/seed20260922/controlled/S0",
        "beta_true": 0.0,
        "theta0_true": 0.0,
    },
    "S1": {
        "dir": REPO_ROOT / "synthetic_age_temporal/outputs/data/seed20260922/controlled/S1",
        "beta_true": 0.0,
        "theta0_true": 0.0,
    },
    "S2": {
        "dir": REPO_ROOT / "synthetic_age_temporal/outputs/data/seed20260922/controlled/S2",
        "beta_true": -2.5,
        "theta0_true": 0.0,
    },
    "S3": {
        "dir": REPO_ROOT / "synthetic_age_temporal/outputs/data/seed20260922/controlled/S3",
        "beta_true": 2.5,
        "theta0_true": 0.0,
    },
}

VARIANTS = [
    "A_global_raw",
    "B_global_mass",
    "C_content_raw",
    "D_content_mass",
]


def set_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def move_batch(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    out = {}
    for k, v in batch.items():
        if torch.is_tensor(v):
            out[k] = v.to(device)
        else:
            out[k] = v
    return out


@torch.no_grad()
def evaluate_model(
    model: ConfigurableDTR,
    loader,
    device: torch.device,
    gate_age_override: torch.Tensor | None = None,
    age_override: torch.Tensor | None = None,
    beta_zero: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    ys, logits = [], []
    ptr = 0
    for batch in loader:
        b = move_batch(batch, device)
        bsz = b["age"].size(0)
        g_age = gate_age_override[ptr : ptr + bsz] if gate_age_override is not None else None
        m_age = age_override[ptr : ptr + bsz] if age_override is not None else b["age"]
        ptr += bsz

        out = model(
            enc_code_ids=b["enc_code_ids"],
            enc_code_mask=b["enc_code_mask"],
            enc_tau=b["enc_tau"],
            enc_padding_mask=b["enc_padding_mask"],
            age=m_age,
            gate_age=g_age,
            beta_zero=beta_zero,
        )
        ys.append(b["labels"].cpu().numpy())
        logits.append(out.cpu().numpy())
    return np.concatenate(ys), np.concatenate(logits)


def compute_surface_rmse(
    model: ConfigurableDTR,
    beta_true: float,
    theta0_true: float,
    device: torch.device,
) -> float:
    ages = np.asarray(SURFACE_AGES, dtype=np.float64)
    lam_t = lambda_true(ages, theta0_true, beta_true)
    errs = []
    for a, lt in zip(ages, lam_t):
        age_t = torch.tensor([float(a)], device=device)
        lam_learned = float(model.lambda_of(age_t)[0].item())
        for d in SURFACE_LAGS_DAYS:
            t = float(tau_from_days(d))
            g_true = np.exp(-lt * t)
            g_learned = np.exp(-lam_learned * t)
            errs.append((g_learned - g_true) ** 2)
    return float(np.sqrt(np.mean(errs)))


def train_single_arm(
    scenario_name: str,
    scenario_info: dict[str, Any],
    variant: str,
    age_temporal: bool,
    train_loader,
    val_loader,
    test_loader,
    info: dict[str, Any],
    device: torch.device,
    max_epochs: int = 25,
    patience: int = 6,
    lr: float = 1e-3,
    seed: int = 42,
) -> tuple[ConfigurableDTR, dict[str, Any]]:
    set_seed(seed)
    arm_name = "age_temporal" if age_temporal else "temporal_only"
    print(f"\n>>> Training [{scenario_name}] [{variant}] [{arm_name}] on {device}...")

    model = ConfigurableDTR(
        n_codes=info["n_codes"],
        n_targets=info["n_targets"],
        d_model=64,
        variant=variant,
        age_temporal=age_temporal,
        identifiable_biases=True,
    ).to(device)

    # Param groups: 10x lr for temporal parameters (beta, theta0)
    temporal_params = [model.theta0]
    if age_temporal:
        temporal_params.append(model.beta)
    temporal_ids = {id(p) for p in temporal_params}
    base_params = [p for p in model.parameters() if id(p) not in temporal_ids and p.requires_grad]

    opt = AdamW([
        {"params": base_params, "lr": lr, "weight_decay": 1e-2},
        {"params": temporal_params, "lr": 10 * lr, "weight_decay": 0.0},
    ])
    loss_fn = BCEWithLogitsLoss()

    best_val_bce = float("inf")
    best_state = None
    patience_left = patience

    for ep in range(1, max_epochs + 1):
        model.train()
        train_loss, train_n = 0.0, 0
        for batch in train_loader:
            b = move_batch(batch, device)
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
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            train_loss += float(loss.item()) * b["labels"].size(0)
            train_n += b["labels"].size(0)

        train_loss /= max(train_n, 1)

        # Validation evaluation
        y_val, logits_val = evaluate_model(model, val_loader, device)
        val_metrics = classification_metrics(y_val, logits_val)
        val_bce = val_metrics["bce"]
        val_auroc = val_metrics["micro_auroc"]

        beta_val = float(model.beta.item())
        theta0_val = float(model.theta0.item())

        if ep % 2 == 0 or ep == max_epochs or val_bce < best_val_bce:
            print(
                f"  [{scenario_name}][{variant}][{arm_name}] Ep {ep:02d}: "
                f"Train={train_loss:.4f}, ValBCE={val_bce:.4f}, ValAUROC={val_auroc:.3f}, "
                f"beta={beta_val:+.3f}, theta0={theta0_val:+.3f}",
                flush=True,
            )

        if val_bce < best_val_bce - 1e-5:
            best_val_bce = val_bce
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            patience_left = patience
        else:
            patience_left -= 1
            if patience_left <= 0:
                print(f"  Early stopping at epoch {ep} (best ValBCE={best_val_bce:.4f})")
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    # Comprehensive Test Evaluation
    y_test, logits_test = evaluate_model(model, test_loader, device)

    # 1. All 32 targets
    all_metrics = classification_metrics(y_test, logits_test)

    # 2. Interaction targets (0 to 7)
    inter_metrics = classification_metrics(y_test[:, :8], logits_test[:, :8])

    res = {
        "scenario": scenario_name,
        "variant": variant,
        "arm": arm_name,
        "all_bce": all_metrics["bce"],
        "all_auroc": all_metrics["micro_auroc"],
        "all_auprc": all_metrics["micro_auprc"],
        "inter_bce": inter_metrics["bce"],
        "inter_auroc": inter_metrics["micro_auroc"],
        "inter_auprc": inter_metrics["micro_auprc"],
        "learned_beta": float(model.beta.item()),
        "learned_theta0": float(model.theta0.item()),
        "beta_true": scenario_info["beta_true"],
        "theta0_true": scenario_info["theta0_true"],
        "y_test": y_test,
        "logits_test": logits_test,
    }

    # If age_temporal, run isolated interventions
    if age_temporal:
        res["surface_rmse"] = compute_surface_rmse(
            model, scenario_info["beta_true"], scenario_info["theta0_true"], device
        )

        # Prepare age shuffle pool
        all_ages = []
        for batch in test_loader:
            all_ages.append(batch["age"].numpy())
        flat_ages = np.concatenate(all_ages)
        rng = np.random.default_rng(42)
        shuffled_flat = torch.tensor(rng.permutation(flat_ages), dtype=torch.float32, device=device)

        # Condition 2: Gate-only shuffle
        _, logits_gate_shuf = evaluate_model(
            model, test_loader, device, gate_age_override=shuffled_flat
        )
        m_gate_shuf = classification_metrics(y_test[:, :8], logits_gate_shuf[:, :8])
        res["inter_bce_gate_shuffle"] = m_gate_shuf["bce"]
        res["delta_bce_gate_shuffle"] = m_gate_shuf["bce"] - inter_metrics["bce"]

        # Condition 3: Age-head only shuffle
        _, logits_head_shuf = evaluate_model(
            model, test_loader, device, age_override=shuffled_flat, gate_age_override=torch.tensor(flat_ages, dtype=torch.float32, device=device)
        )
        m_head_shuf = classification_metrics(y_test[:, :8], logits_head_shuf[:, :8])
        res["inter_bce_head_shuffle"] = m_head_shuf["bce"]
        res["delta_bce_head_shuffle"] = m_head_shuf["bce"] - inter_metrics["bce"]

        # Condition 4: Both shuffle
        _, logits_both_shuf = evaluate_model(
            model, test_loader, device, age_override=shuffled_flat, gate_age_override=shuffled_flat
        )
        m_both_shuf = classification_metrics(y_test[:, :8], logits_both_shuf[:, :8])
        res["inter_bce_both_shuffle"] = m_both_shuf["bce"]
        res["delta_bce_both_shuffle"] = m_both_shuf["bce"] - inter_metrics["bce"]

        # Condition 5: beta = 0 ablation
        _, logits_b0 = evaluate_model(model, test_loader, device, beta_zero=True)
        m_b0 = classification_metrics(y_test[:, :8], logits_b0[:, :8])
        res["inter_bce_beta0"] = m_b0["bce"]
        res["delta_bce_beta0"] = m_b0["bce"] - inter_metrics["bce"]

    return model, res


def run_all_comparisons():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Starting Architecture Comparisons (Variants A, B, C, D on S0-S3)...")
    print(f"Execution Device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")

    out_csv = REPO_ROOT / "artifacts/dtr_architecture_audit/architecture_comparison.csv"
    summary_rows = []

    total_runs = len(SCENARIOS) * len(VARIANTS)
    run_idx = 0

    for sc_name, sc_info in SCENARIOS.items():
        sc_dir = sc_info["dir"]
        print(f"\n========================================================")
        print(f" Scenario: {sc_name} (beta_true = {sc_info['beta_true']})")
        print(f" Path: {sc_dir}")
        print(f"========================================================")

        train_loader, val_loader, test_loader, vocab, info = make_dtr_loaders(
            sc_dir, batch_size=64, target_idx=None
        )

        for variant in VARIANTS:
            run_idx += 1
            print(f"\n--- [{run_idx}/{total_runs}] Running {variant} on {sc_name} ---")

            # 1. Temporal Only Arm (beta=0 frozen)
            model_to, res_to = train_single_arm(
                scenario_name=sc_name,
                scenario_info=sc_info,
                variant=variant,
                age_temporal=False,
                train_loader=train_loader,
                val_loader=val_loader,
                test_loader=test_loader,
                info=info,
                device=device,
                max_epochs=20,
                patience=5,
            )

            # 2. Age-Temporal Arm (beta trainable, init 0)
            model_at, res_at = train_single_arm(
                scenario_name=sc_name,
                scenario_info=sc_info,
                variant=variant,
                age_temporal=True,
                train_loader=train_loader,
                val_loader=val_loader,
                test_loader=test_loader,
                info=info,
                device=device,
                max_epochs=20,
                patience=5,
            )

            # Matched Deltas (TO - AT for BCE: positive means age-temporal wins)
            delta_bce_inter = res_to["inter_bce"] - res_at["inter_bce"]
            delta_auroc_inter = res_at["inter_auroc"] - res_to["inter_auroc"]
            delta_auprc_inter = res_at["inter_auprc"] - res_to["inter_auprc"]

            delta_bce_all = res_to["all_bce"] - res_at["all_bce"]
            delta_auroc_all = res_at["all_auroc"] - res_to["all_auroc"]
            delta_auprc_all = res_at["all_auprc"] - res_to["all_auprc"]

            row = {
                "scenario": sc_name,
                "variant": variant,
                "beta_true": sc_info["beta_true"],
                "theta0_true": sc_info["theta0_true"],
                # Temporal Only
                "to_inter_bce": round(res_to["inter_bce"], 4),
                "to_inter_auroc": round(res_to["inter_auroc"], 4),
                "to_inter_auprc": round(res_to["inter_auprc"], 4),
                "to_all_bce": round(res_to["all_bce"], 4),
                "to_all_auroc": round(res_to["all_auroc"], 4),
                "to_all_auprc": round(res_to["all_auprc"], 4),
                # Age Temporal
                "at_inter_bce": round(res_at["inter_bce"], 4),
                "at_inter_auroc": round(res_at["inter_auroc"], 4),
                "at_inter_auprc": round(res_at["inter_auprc"], 4),
                "at_all_bce": round(res_at["all_bce"], 4),
                "at_all_auroc": round(res_at["all_auroc"], 4),
                "at_all_auprc": round(res_at["all_auprc"], 4),
                # Parameters & Recovery
                "learned_beta": round(res_at["learned_beta"], 4),
                "learned_theta0": round(res_at["learned_theta0"], 4),
                "surface_rmse": round(res_at.get("surface_rmse", float("nan")), 4),
                # Matched Gains (AT vs TO)
                "gain_inter_bce": round(delta_bce_inter, 4),
                "gain_inter_auroc": round(delta_auroc_inter, 4),
                "gain_inter_auprc": round(delta_auprc_inter, 4),
                "gain_all_bce": round(delta_bce_all, 4),
                "gain_all_auroc": round(delta_auroc_all, 4),
                "gain_all_auprc": round(delta_auprc_all, 4),
                # 4-Condition Shuffle on AT Interaction
                "delta_bce_gate_shuffle": round(res_at.get("delta_bce_gate_shuffle", float("nan")), 5),
                "delta_bce_head_shuffle": round(res_at.get("delta_bce_head_shuffle", float("nan")), 5),
                "delta_bce_both_shuffle": round(res_at.get("delta_bce_both_shuffle", float("nan")), 5),
                "delta_bce_beta0": round(res_at.get("delta_bce_beta0", float("nan")), 5),
            }

            summary_rows.append(row)
            df = pd.DataFrame(summary_rows)
            df.to_csv(out_csv, index=False)

            print(f"\nCompleted {variant} on {sc_name}:")
            print(f"  Interaction Targets (0-7): TO AUROC={row['to_inter_auroc']:.4f} -> AT AUROC={row['at_inter_auroc']:.4f} (Δ={row['gain_inter_auroc']:+.4f})")
            print(f"  All 32 Targets:           TO AUROC={row['to_all_auroc']:.4f} -> AT AUROC={row['at_all_auroc']:.4f} (Δ={row['gain_all_auroc']:+.4f})")
            print(f"  Learned beta: {row['learned_beta']:+.4f} (True: {row['beta_true']:+.4f}) | Surface RMSE: {row['surface_rmse']:.4f}")
            print(f"  Gate Shuffle ΔBCE: {row['delta_bce_gate_shuffle']:+.5f} | Head Shuffle ΔBCE: {row['delta_bce_head_shuffle']:+.5f} | Beta0 ΔBCE: {row['delta_bce_beta0']:+.5f}")
            print(f"Progress saved to {out_csv}\n", flush=True)

    print(f"\n========================================================")
    print(f"All 16 comparisons complete! Final results saved to:")
    print(f"  {out_csv}")
    print(f"========================================================")


if __name__ == "__main__":
    run_all_comparisons()
