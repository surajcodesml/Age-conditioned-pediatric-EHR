"""Audit of initial gradient flow across optimizer steps for DTR architectures.

Compares:
1. Standard Initialization (Synthetic DTR)
2. Zero-initialized History Output Head (MIMIC/NCH Adapter)

Measures and logs:
- beta, theta0 gradients
- persistence projection gradients
- content query and key gradients
- encounter encoder gradient norms
- history head gradient norms
- % zero gradients across components
- gate activations and saturation distributions

Outputs to:
  - artifacts/dtr_architecture_audit/component_diagnostics.csv
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from artifacts.dtr_architecture_audit.unified_dtr import ConfigurableDTR


def run_gradient_audit():
    torch.manual_seed(42)
    device = torch.device("cpu")
    n_codes = 100
    n_targets = 32
    d_model = 64
    B, M, C = 16, 12, 8

    # Create dummy batches
    batches = []
    for _ in range(10):
        c = torch.randint(1, n_codes, (B, M, C), device=device)
        m = torch.ones(B, M, C, dtype=torch.bool, device=device)
        tau = torch.rand(B, M, device=device) * 3.5
        pad = torch.zeros(B, M, dtype=torch.bool, device=device)
        pad[:, -2:] = True
        age = torch.rand(B, device=device) * 18.0
        y = torch.randint(0, 2, (B, n_targets), dtype=torch.float32, device=device)
        batches.append({"codes": c, "mask": m, "tau": tau, "pad": pad, "age": age, "y": y})

    configs = [
        ("Synthetic_Standard_Init", False),
        ("MIMIC_Zero_Head_Init", True),
    ]

    records = []

    for name, zero_head in configs:
        model = ConfigurableDTR(
            n_codes=n_codes,
            n_targets=n_targets,
            d_model=d_model,
            variant="C_content_raw",
            age_temporal=True,
            identifiable_biases=True,
        ).to(device)

        if zero_head:
            # Replicate MIMIC adapter init: zero out the last history linear
            nn.init.zeros_(model.history_head[-1].weight)
            nn.init.zeros_(model.age_head.weight)
            nn.init.zeros_(model.bias)

        optimizer = AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)

        print(f"\nAuditing gradient flow for: {name}")

        for step in range(6):
            model.train()
            optimizer.zero_grad()
            b = batches[step]

            parts = model(
                enc_code_ids=b["codes"],
                enc_code_mask=b["mask"],
                enc_tau=b["tau"],
                enc_padding_mask=b["pad"],
                age=b["age"],
                return_parts=True,
            )
            logits = parts["logits"]
            loss = F.binary_cross_entropy_with_logits(logits, b["y"])
            loss.backward()

            # Measure gradients
            grad_beta = float(model.beta.grad.item()) if model.beta.grad is not None else 0.0
            grad_theta0 = float(model.theta0.grad.item()) if model.theta0.grad is not None else 0.0
            grad_r_norm = float(model.persistence_projection.weight.grad.norm().item()) if (model.persistence_projection is not None and model.persistence_projection.weight.grad is not None) else 0.0
            grad_q_norm = float(model.content_query.grad.norm().item()) if model.content_query.grad is not None else 0.0
            grad_k_norm = float(model.content_key.weight.grad.norm().item()) if model.content_key.weight.grad is not None else 0.0

            enc_params = list(model.encounter_encoder.parameters())
            enc_grads = [p.grad for p in enc_params if p.grad is not None]
            enc_grad_norm = float(torch.norm(torch.stack([g.norm() for g in enc_grads])).item()) if enc_grads else 0.0

            hist_params = list(model.history_head.parameters())
            hist_grads = [p.grad for p in hist_params if p.grad is not None]
            hist_grad_norm = float(torch.norm(torch.stack([g.norm() for g in hist_grads])).item()) if hist_grads else 0.0

            # Count zero gradients
            total_params = 0
            zero_grad_params = 0
            for p in model.parameters():
                if p.requires_grad:
                    total_params += p.numel()
                    if p.grad is None or (p.grad.abs() == 0).all():
                        zero_grad_params += p.numel()
            pct_zero = (zero_grad_params / total_params) * 100.0

            # Gate diagnostics
            g = parts["g"].detach().cpu().numpy()
            lam = parts["lambda"].detach().cpu().numpy()
            g_valid = g[~b["pad"].cpu().numpy()]
            lam_valid = lam[~b["pad"].cpu().numpy()]

            g_med = float(np.median(g_valid))
            g_min = float(np.min(g_valid))
            g_max = float(np.max(g_valid))
            pct_g_sat_0 = float(np.mean(g_valid < 0.01) * 100.0)
            pct_g_sat_1 = float(np.mean(g_valid > 0.99) * 100.0)

            rec = {
                "initialization": name,
                "step": step,
                "loss": float(loss.item()),
                "grad_beta": grad_beta,
                "grad_theta0": grad_theta0,
                "grad_persistence_norm": grad_r_norm,
                "grad_query_norm": grad_q_norm,
                "grad_key_norm": grad_k_norm,
                "grad_encoder_norm": enc_grad_norm,
                "grad_history_head_norm": hist_grad_norm,
                "pct_zero_grad_params": pct_zero,
                "gate_median": g_med,
                "gate_min": g_min,
                "gate_max": g_max,
                "pct_gate_sat_zero": pct_g_sat_0,
                "pct_gate_sat_one": pct_g_sat_1,
                "lambda_median": float(np.median(lam_valid)),
            }
            records.append(rec)
            print(f"  Step {step}: Loss={rec['loss']:.4f} | grad_beta={grad_beta:+.6f} | grad_theta0={grad_theta0:+.6f} | "
                  f"enc_norm={enc_grad_norm:.6f} | %zero_params={pct_zero:.1f}%")

            optimizer.step()

    # Save to CSV
    csv_path = REPO_ROOT / "artifacts/dtr_architecture_audit/component_diagnostics.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)

    print(f"\nSaved component diagnostics to {csv_path}")
    return records


if __name__ == "__main__":
    run_gradient_audit()
