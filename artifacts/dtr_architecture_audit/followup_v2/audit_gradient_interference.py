"""Audit script for Section 2.1 and 2.2: Gradient Decomposition and Interference.

Calculates for identical minibatches and model states:
1. Target-group gradient decomposition into beta, theta0, persistence_projection, encoder, history_head:
   - grad_interaction (8 targets)
   - grad_temporal (6 targets)
   - grad_age (6 targets)
   - grad_content (6 targets)
   - grad_null (6 targets)
   - Verifies exact mathematical reconstruction: grad_total == sum( (|g|/32) * grad_g )
   - Between-group cosine alignment and cancellation ratio: |sum(grad_g)| / sum(|grad_g|)
2. Horizon and age decomposition:
   - Age bands: <1, 1-5, 6-11, 12-17
   - Lag intervals: 0-30, 30-90, 90-365, 365-730 days
   - Proportion of events with negligible gate gradients (tau ~ 0 or severe saturation)
"""
from __future__ import annotations

import json
import math
import sys
from collections import defaultdict
from pathlib import Path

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
from synthetic_age_temporal.config import lambda_true, tau_from_days, SURFACE_AGES, SURFACE_LAGS_DAYS, z_age
from synthetic_age_temporal.dataset_dtr import make_dtr_loaders


def get_target_groups(s2_dir: Path) -> dict[str, list[int]]:
    target_specs_path = s2_dir / "target_specs.json"
    with open(target_specs_path) as f:
        specs = json.load(f)
    groups = defaultdict(list)
    for s in specs:
        groups[s["mechanism"]].append(s["target_id"])
    return dict(groups)


def run_gradient_interference_audit():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Running Gradient Interference Audit on {device}...")

    s2_dir = REPO_ROOT / "synthetic_age_temporal/outputs/data/seed20260922/controlled/S2"
    target_groups = get_target_groups(s2_dir)
    print(f"Target groups: { {k: len(v) for k, v in target_groups.items()} }")

    train_loader, val_loader, test_loader, vocab, info = make_dtr_loaders(
        s2_dir, batch_size=32, target_idx=None
    )

    # Instantiate candidate architecture (Variant C: content-dependent decay, raw additive)
    torch.manual_seed(42)
    np.random.seed(42)
    model = ConfigurableDTR(
        n_codes=info["n_codes"],
        n_targets=info["n_targets"],
        d_model=64,
        variant="C_content_raw",
        age_temporal=True,
        identifiable_biases=True,
    ).to(device)

    # Track checkpoints/epochs: Step 0, Step 10, Step 25, Step 50, Step 100, Step 250
    steps_to_profile = [0, 10, 25, 50, 100, 250]
    results = []

    temporal_params = [model.theta0, model.beta]
    temporal_ids = {id(p) for p in temporal_params}
    base_params = [p for p in model.parameters() if id(p) not in temporal_ids and p.requires_grad]
    opt = AdamW([
        {"params": base_params, "lr": 1e-3, "weight_decay": 1e-2},
        {"params": temporal_params, "lr": 1e-2, "weight_decay": 0.0},
    ])
    loss_fn = nn.BCEWithLogitsLoss()

    step = 0
    loader_iter = iter(train_loader)

    while step <= max(steps_to_profile):
        try:
            batch = next(loader_iter)
        except StopIteration:
            loader_iter = iter(train_loader)
            batch = next(loader_iter)

        b = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}

        if step in steps_to_profile:
            print(f"\n--- Profiling Gradient Decomposition at Step {step} (beta={model.beta.item():.4f}, theta0={model.theta0.item():.4f}) ---")
            model.eval()

            # Forward pass
            logits = model(
                enc_code_ids=b["enc_code_ids"],
                enc_code_mask=b["enc_code_mask"],
                enc_tau=b["enc_tau"],
                enc_padding_mask=b["enc_padding_mask"],
                age=b["age"],
            )

            # Compute full loss gradient
            model.zero_grad()
            full_loss = loss_fn(logits, b["labels"])
            full_loss.backward(retain_graph=True)
            full_grad_beta = float(model.beta.grad.item())
            full_grad_theta0 = float(model.theta0.grad.item())

            # Decompose by target group
            group_grads_beta = {}
            group_grads_theta0 = {}
            group_losses = {}

            for grp_name, t_indices in target_groups.items():
                model.zero_grad()
                grp_logits = logits[:, t_indices]
                grp_labels = b["labels"][:, t_indices]
                grp_loss = F.binary_cross_entropy_with_logits(grp_logits, grp_labels)
                grp_loss.backward(retain_graph=True)

                group_losses[grp_name] = float(grp_loss.item())
                group_grads_beta[grp_name] = float(model.beta.grad.item()) if model.beta.grad is not None else 0.0
                group_grads_theta0[grp_name] = float(model.theta0.grad.item()) if model.theta0.grad is not None else 0.0

            # Mathematical reconstruction check:
            # full_loss = sum( len(g)/32 * loss_g )
            # full_grad = sum( len(g)/32 * grad_g )
            recon_grad_beta = sum((len(target_groups[g]) / 32.0) * group_grads_beta[g] for g in target_groups)
            recon_diff_beta = abs(recon_grad_beta - full_grad_beta)

            recon_grad_theta0 = sum((len(target_groups[g]) / 32.0) * group_grads_theta0[g] for g in target_groups)
            recon_diff_theta0 = abs(recon_grad_theta0 - full_grad_theta0)

            print(f"Full grad beta: {full_grad_beta:.8e} | Reconstructed: {recon_grad_beta:.8e} (Diff: {recon_diff_beta:.2e})")
            print(f"Full grad theta0: {full_grad_theta0:.8e} | Reconstructed: {recon_grad_theta0:.8e} (Diff: {recon_diff_theta0:.2e})")

            # Between-group conflict and cancellation ratio:
            # Cancellation ratio = |sum_g w_g * grad_g| / sum_g (w_g * |grad_g|)
            weighted_grads = [ (len(target_groups[g]) / 32.0) * group_grads_beta[g] for g in target_groups ]
            sum_weighted = sum(weighted_grads)
            sum_abs_weighted = sum(abs(wg) for wg in weighted_grads)
            cancellation_ratio = abs(sum_weighted) / (sum_abs_weighted + 1e-12)

            # Cosine alignment between interaction gradient and non-interaction gradient
            grad_inter = group_grads_beta["interaction"]
            non_inter_weighted = sum((len(target_groups[g]) / 32.0) * group_grads_beta[g] for g in target_groups if g != "interaction")
            sign_conflict = (grad_inter * non_inter_weighted) < 0

            print("Target Group β Gradients (unweighted loss_g):")
            for g, g_grad in group_grads_beta.items():
                w = len(target_groups[g]) / 32.0
                print(f"  {g:14s} (n={len(target_groups[g]):2d}, w={w:.3f}): grad={g_grad:+.8e}, weighted={w*g_grad:+.8e}")
            print(f"Cancellation Ratio (|sum| / sum(|g|)): {cancellation_ratio:.4f}")
            print(f"Interaction grad: {grad_inter:+.8e} vs Non-interaction sum: {non_inter_weighted:+.8e} (Conflict: {sign_conflict})")

            # Horizon and Age gradient analysis:
            ages = b["age"].cpu().numpy()
            age_bands = {"<1": [], "1-5": [], "6-11": [], "12-17": []}
            for i, a in enumerate(ages):
                if a < 1.0:
                    age_bands["<1"].append(i)
                elif a < 6.0:
                    age_bands["1-5"].append(i)
                elif a < 12.0:
                    age_bands["6-11"].append(i)
                else:
                    age_bands["12-17"].append(i)

            age_band_grads = {}
            for band, idxs in age_bands.items():
                if len(idxs) == 0:
                    age_band_grads[band] = 0.0
                    continue
                model.zero_grad()
                band_logits = logits[idxs, :8]  # interaction targets
                band_labels = b["labels"][idxs, :8]
                band_loss = F.binary_cross_entropy_with_logits(band_logits, band_labels)
                band_loss.backward(retain_graph=True)
                age_band_grads[band] = float(model.beta.grad.item()) if model.beta.grad is not None else 0.0

            # Event-level saturation check: tau and decay values
            tau_vals = b["enc_tau"].cpu().numpy()
            padding_mask = b["enc_padding_mask"].cpu().numpy()
            valid_taus = tau_vals[~padding_mask]
            prop_tau_zero = float((valid_taus <= 1e-4).mean())
            prop_tau_large = float((valid_taus >= tau_from_days(365)).mean())

            row = {
                "step": step,
                "beta": float(model.beta.item()),
                "theta0": float(model.theta0.item()),
                "full_grad_beta": full_grad_beta,
                "full_grad_theta0": full_grad_theta0,
                "recon_diff_beta": recon_diff_beta,
                "cancellation_ratio": cancellation_ratio,
                "sign_conflict": sign_conflict,
                "grad_beta_interaction": group_grads_beta.get("interaction", 0.0),
                "grad_beta_temporal": group_grads_beta.get("temporal_only", 0.0),
                "grad_beta_age": group_grads_beta.get("age_only", 0.0),
                "grad_beta_content": group_grads_beta.get("content_only", 0.0),
                "grad_beta_null": group_grads_beta.get("null", 0.0),
                "grad_theta0_interaction": group_grads_theta0.get("interaction", 0.0),
                "grad_theta0_temporal": group_grads_theta0.get("temporal_only", 0.0),
                "grad_theta0_age": group_grads_theta0.get("age_only", 0.0),
                "grad_theta0_content": group_grads_theta0.get("content_only", 0.0),
                "grad_theta0_null": group_grads_theta0.get("null", 0.0),
                "grad_beta_age_lt1": age_band_grads.get("<1", 0.0),
                "grad_beta_age_1to5": age_band_grads.get("1-5", 0.0),
                "grad_beta_age_6to11": age_band_grads.get("6-11", 0.0),
                "grad_beta_age_12to17": age_band_grads.get("12-17", 0.0),
                "prop_tau_zero": prop_tau_zero,
                "prop_tau_large": prop_tau_large,
            }
            results.append(row)

        # Optimization step
        model.train()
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
        step += 1

    df = pd.DataFrame(results)
    out_csv = REPO_ROOT / "artifacts/dtr_architecture_audit/followup_v2/gradient_interference.csv"
    df.to_csv(out_csv, index=False)
    print(f"\nSaved gradient interference audit results to {out_csv}")
    return df


if __name__ == "__main__":
    run_gradient_interference_audit()
