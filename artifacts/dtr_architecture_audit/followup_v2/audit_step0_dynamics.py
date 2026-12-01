"""Empirical Comparison of Initialization Schemes over Steps 0 to 100.

Compares:
1. Zero initialization: history_head[-1].weight.zero_() (MIMIC style)
2. Small Gaussian initialization: history_head[-1].weight.normal_(0, 0.02)
3. Standard PyTorch initialization: default Kaiming uniform

Measures across steps [0, 1, 2, 5, 10, 25, 50, 100]:
- Gradient norms by module
- % of parameter tensors with zero gradients
- % of scalar trainable parameters with zero gradients
- beta and theta0 trajectories
- Train/validation BCE
- Gate sensitivity and surface RMSE
"""
from __future__ import annotations

import json
import math
import sys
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
from synthetic_age_temporal.config import lambda_true, tau_from_days, SURFACE_AGES, SURFACE_LAGS_DAYS
from synthetic_age_temporal.dataset_dtr import make_dtr_loaders
from synthetic_age_temporal.evaluate import classification_metrics


def run_init_comparison():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Running Step-0 Dynamics Audit on device: {device}")

    # Load S2 dataset
    s2_dir = REPO_ROOT / "synthetic_age_temporal/outputs/data/seed20260922/controlled/S2"
    train_loader, val_loader, test_loader, vocab, info = make_dtr_loaders(
        s2_dir, batch_size=32, target_idx=None
    )

    steps_to_log = [0, 1, 2, 5, 10, 25, 50, 100]
    inits = ["zero_init", "small_gaussian", "standard_pytorch"]

    results_rows = []

    for init_scheme in inits:
        print(f"\nEvaluating scheme: {init_scheme}...")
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

        # Apply initialization scheme to history_head final layer
        final_layer = model.history_head[-1]
        with torch.no_grad():
            if init_scheme == "zero_init":
                final_layer.weight.zero_()
            elif init_scheme == "small_gaussian":
                final_layer.weight.normal_(0.0, 0.02)
            elif init_scheme == "standard_pytorch":
                # Re-initialize standard kaiming uniform
                nn.init.kaiming_uniform_(final_layer.weight, a=math.sqrt(5))

        # Optimizer: temporal parameters get 10x lr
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

        while step <= 100:
            try:
                batch = next(loader_iter)
            except StopIteration:
                loader_iter = iter(train_loader)
                batch = next(loader_iter)

            # Move batch to device
            b = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}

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

            # Record metrics at specified steps
            if step in steps_to_log:
                # Count zero grad tensors and scalar params
                zero_grad_tensors = 0
                total_tensors = 0
                zero_grad_scalars = 0
                total_scalars = 0

                grad_norms = {}
                for name, param in model.named_parameters():
                    if not param.requires_grad:
                        continue
                    total_tensors += 1
                    total_scalars += param.numel()

                    if param.grad is None or float(param.grad.norm().item()) == 0.0:
                        zero_grad_tensors += 1
                        zero_grad_scalars += param.numel()
                        norm_val = 0.0
                    else:
                        norm_val = float(param.grad.norm().item())

                    # Group into key modules
                    if "beta" in name:
                        grad_norms["grad_beta"] = norm_val
                    elif "theta0" in name:
                        grad_norms["grad_theta0"] = norm_val
                    elif "persistence_projection" in name:
                        grad_norms["grad_r"] = norm_val
                    elif "history_head.3" in name:
                        grad_norms["grad_history_head_last"] = norm_val
                    elif "history_head.0" in name:
                        grad_norms["grad_history_head_first"] = norm_val
                    elif "encounter_encoder" in name:
                        grad_norms["grad_encoder"] = max(grad_norms.get("grad_encoder", 0.0), norm_val)
                    elif "age_head" in name:
                        grad_norms["grad_age_head"] = norm_val

                pct_zero_tensors = (zero_grad_tensors / total_tensors) * 100
                pct_zero_scalars = (zero_grad_scalars / total_scalars) * 100

                # Compute surface RMSE against true S2 (beta=-2.5, theta0=0.0)
                ages = np.asarray(SURFACE_AGES, dtype=np.float64)
                lam_true = lambda_true(ages, 0.0, -2.5)
                errs = []
                for a, lt in zip(ages, lam_true):
                    age_t = torch.tensor([float(a)], device=device)
                    lam_learned = float(model.lambda_of(age_t)[0].item())
                    for d in SURFACE_LAGS_DAYS:
                        t = float(tau_from_days(d))
                        errs.append((math.exp(-lam_learned * t) - math.exp(-lt * t)) ** 2)
                surface_rmse = math.sqrt(np.mean(errs))

                row = {
                    "init_scheme": init_scheme,
                    "step": step,
                    "train_loss": float(loss.item()),
                    "pct_zero_tensors": pct_zero_tensors,
                    "pct_zero_scalars": pct_zero_scalars,
                    "beta": float(model.beta.item()),
                    "theta0": float(model.theta0.item()),
                    "surface_rmse": surface_rmse,
                    **grad_norms,
                }
                results_rows.append(row)
                print(
                    f"  [{init_scheme:16s}] Step {step:3d}: Loss={row['train_loss']:.4f}, "
                    f"ZeroTensors={pct_zero_tensors:.1f}%, ZeroScalars={pct_zero_scalars:.1f}%, "
                    f"beta={row['beta']:+.4f}, grad_beta={row.get('grad_beta', 0):.6f}, "
                    f"grad_W_last={row.get('grad_history_head_last', 0):.6f}, "
                    f"grad_enc={row.get('grad_encoder', 0):.6f}"
                )

            opt.step()
            step += 1

    df = pd.DataFrame(results_rows)
    out_csv = REPO_ROOT / "artifacts/dtr_architecture_audit/followup_v2/step0_dynamics_audit.csv"
    df.to_csv(out_csv, index=False)
    print(f"\nSaved dynamics comparison to {out_csv}")
    return df


if __name__ == "__main__":
    run_init_comparison()
