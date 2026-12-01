"""Audit script for Section 1: Verification of C04, Step-0 gradients, and Ground-Truth Calibration.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "synthetic_age_temporal"))

from synthetic_age_temporal.config import (
    AGE_CENTER,
    AGE_SCALE,
    SURFACE_AGES,
    SURFACE_LAGS_DAYS,
    lambda_true,
    relevance,
    tau_from_days,
)


def audit_step0_gradients_math():
    print("=" * 70)
    print("1. Step-0 Gradient Mathematics for y = Wh + b under W = 0")
    print("=" * 70)

    torch.manual_seed(42)
    B, d, T = 4, 8, 3

    h = torch.randn(B, d, requires_grad=True)
    W = torch.zeros(T, d, requires_grad=True)  # Zero initialization
    b = torch.zeros(T, requires_grad=True)
    y_true = torch.randint(0, 2, (B, T)).float()

    # Forward: y = h @ W.T + b
    y = F.linear(h, W, b)
    loss = F.binary_cross_entropy_with_logits(y, y_true)
    loss.backward()

    print(f"y shape: {y.shape}")
    print(f"h.grad norm (dL/dh entering upstream backbone/encoder): {h.grad.norm().item():.8f}")
    print(f"W.grad norm (dL/dW entering weight matrix W itself):     {W.grad.norm().item():.8f}")
    print(f"b.grad norm (dL/db entering bias vector b itself):       {b.grad.norm().item():.8f}")

    # Finite difference check for dL/dW
    eps = 1e-5
    numerical_grad_W = torch.zeros_like(W)
    for i in range(T):
        for j in range(d):
            W_pos = W.clone().detach()
            W_pos[i, j] += eps
            y_pos = F.linear(h.detach(), W_pos, b.detach())
            l_pos = F.binary_cross_entropy_with_logits(y_pos, y_true)

            W_neg = W.clone().detach()
            W_neg[i, j] -= eps
            y_neg = F.linear(h.detach(), W_neg, b.detach())
            l_neg = F.binary_cross_entropy_with_logits(y_neg, y_true)

            numerical_grad_W[i, j] = (l_pos - l_neg) / (2 * eps)

    diff = (numerical_grad_W - W.grad).abs().max().item()
    print(f"Finite difference check vs autograd for W: max diff = {diff:.8e}")
    print("\nConclusion:")
    print("  The claim in audit_report.md that W.grad == 0 at Step 0 is MATHEMATICALLY FALSE.")
    print("  When W=0, dL/dh == 0 (upstream backbone frozen), but dL/dW = (dL/dy)^T @ h != 0.")
    print("  W receives a non-zero update on Step 0, unfreezing h on Step 1!")


def audit_ground_truth_calibration():
    print("\n" + "=" * 70)
    print("2. Ground-Truth S2 Lambda & Retention Calibration")
    print("=" * 70)

    print("S2 Generator Specification:")
    print("  AGE_CENTER = 9.0, AGE_SCALE = 9.0")
    print("  theta0_true = 0.0, beta_true = -2.5")
    print("  Formula: lambda(a) = softplus(0.0 - 2.5 * (a - 9.0) / 9.0)")

    ages = [0.0, 1.0, 2.0, 5.0, 9.0, 10.0, 14.0, 18.0]
    print("\nExact Calculated Lambda Values:")
    print(f"{'Age':>5s} | {'z(age)':>7s} | {'Softplus Arg':>12s} | {'Exact lambda':>12s} | {'config.py lambda_true':>22s}")
    print("-" * 70)
    calib = {}
    for a in ages:
        z = (a - 9.0) / 9.0
        arg = -2.5 * z
        exact_lam = math.log1p(math.exp(arg))
        cfg_lam = float(lambda_true(a, 0.0, -2.5))
        calib[str(a)] = exact_lam
        print(f"{a:5.1f} | {z:7.4f} | {arg:12.4f} | {exact_lam:12.6f} | {cfg_lam:22.6f}")

    print("\nExact Retention R(a, tau) = exp(-lambda(a) * tau) for S2:")
    lags_days = [7.0, 30.0, 90.0, 180.0, 365.0, 730.0]
    taus = [float(tau_from_days(d)) for d in lags_days]
    print(f"{'Lag (Days)':>10s} | {'tau':>7s} | " + " | ".join([f"Age {int(a):02d}" for a in [1, 5, 9, 14, 18]]))
    print("-" * 70)
    for d, t in zip(lags_days, taus):
        row = [f"{d:10.0f} | {t:7.4f}"]
        for a in [1.0, 5.0, 9.0, 14.0, 18.0]:
            lam = float(lambda_true(a, 0.0, -2.5))
            r = math.exp(-lam * t)
            row.append(f"{r:6.4f}")
        print(" | ".join(row))


def audit_c04_c05_c06_artifacts():
    print("\n" + "=" * 70)
    print("3. Audit Artifacts for C04, C05, C06 in artifacts/dtr_atomic_followup")
    print("=" * 70)

    for exp in ["C04_no_content_persistence", "C05_shared_beta_mixture", "C06_component_beta_mixture"]:
        p = REPO_ROOT / f"artifacts/dtr_atomic_followup/{exp}/s2/age_temporal/seed_0"
        m_file = p / "mechanism_metrics.json"
        if m_file.exists():
            data = json.loads(m_file.read_text())
            print(f"\n{exp} (S2 seed 0):")
            print(f"  architecture:   {data.get('architecture')}")
            print(f"  beta:           {data.get('beta')}")
            print(f"  theta:          {data.get('theta')}")
            print(f"  gate_corr:      {data.get('gate_signal_correlation')}")
            print(f"  surface_rmse:   {data.get('surface_rmse')}")


if __name__ == "__main__":
    audit_step0_gradients_math()
    audit_ground_truth_calibration()
    audit_c04_c05_c06_artifacts()
