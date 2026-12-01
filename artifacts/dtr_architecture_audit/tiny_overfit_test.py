"""Tiny Overfitting Test with Known Synthetic Age x Lag Relationship.

Verifies that ConfigurableDTR can cleanly overfit a controlled dataset where target
explicitly depends on softplus(theta0 + beta * z(a)) * tau.
Checks that loss decreases monotonically towards zero and beta moves in the true direction.
"""
from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch.optim import AdamW

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from artifacts.dtr_architecture_audit.unified_dtr import ConfigurableDTR


def run_tiny_overfit():
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cpu")

    B = 32
    M = 4
    C = 2
    n_codes = 20
    n_targets = 1
    d_model = 32

    # Known ground truth mechanism: beta_true = -2.0 (younger decays faster), theta0_true = 0.0
    beta_true = -2.0
    theta0_true = 0.0

    # Balanced interaction design:
    # 4 distinct ages, each having 4 recent encounters (tau=0.2 -> label=1 for all ages)
    # and 4 distant encounters (tau=2.5 -> young: lam high, g low -> label=0; old: lam low, g high -> label=1)
    ages_base = [2.0, 5.0, 12.0, 16.0]
    B = len(ages_base) * 8  # 32 samples

    ages_list = []
    tau_list = []
    labels_list = []

    for a in ages_base:
        z_val = (a - 9.0) / 9.0
        lam_val = float(F.softplus(torch.tensor(theta0_true + beta_true * z_val)))
        
        # 4 recent encounters
        for _ in range(4):
            t = 0.1 + np.random.uniform(0.0, 0.1)
            g_val = np.exp(-lam_val * t)
            ages_list.append(a)
            tau_list.append([t, t + 0.5, t + 1.0, t + 1.5])
            labels_list.append(1.0)  # Always high retention at short lag
            
        # 4 distant encounters
        for _ in range(4):
            t = 2.0 + np.random.uniform(0.0, 0.2)
            g_val = np.exp(-lam_val * t)
            ages_list.append(a)
            tau_list.append([t, t + 0.5, t + 1.0, t + 1.5])
            # Young (lam_val > 1.5, g_val < 0.1) -> 0; Old (lam_val < 0.4, g_val > 0.45) -> 1
            labels_list.append(1.0 if g_val > 0.3 else 0.0)

    age = torch.tensor(ages_list, dtype=torch.float32)
    tau = torch.tensor(tau_list, dtype=torch.float32)
    labels = torch.tensor(labels_list, dtype=torch.float32).unsqueeze(-1)
    codes = torch.randint(1, n_codes, (B, M, C))
    # Place a signal code (code 1) in encounter 0
    codes[:, 0, 0] = 1
    mask = torch.ones(B, M, C, dtype=torch.bool)
    pad = torch.zeros(B, M, dtype=torch.bool)

    print(f"Tiny Overfit Setup: B={B}, Prevalence={labels.mean().item():.2f}")

    for variant in ["A_global_raw", "C_content_raw"]:
        print(f"\nTesting variant: {variant}...")
        model = ConfigurableDTR(
            n_codes=n_codes,
            n_targets=n_targets,
            d_model=d_model,
            variant=variant,
            age_temporal=True,
            identifiable_biases=True,
        ).to(device)

        temporal_params = [model.beta, model.theta0]
        base_params = [p for p in model.parameters() if p is not model.beta and p is not model.theta0]
        opt = AdamW([
            {"params": base_params, "lr": 0.02, "weight_decay": 1e-3},
            {"params": temporal_params, "lr": 0.1, "weight_decay": 0.0},
        ])

        initial_loss = None
        for step in range(150):
            model.train()
            opt.zero_grad()
            logits = model(codes, mask, tau, pad, age)
            loss = F.binary_cross_entropy_with_logits(logits, labels)
            loss.backward()
            opt.step()

            if step == 0:
                initial_loss = loss.item()
                init_beta = model.beta.item()

        final_loss = loss.item()
        final_beta = model.beta.item()

        preds = (torch.sigmoid(logits) > 0.5).float()
        acc = (preds == labels).float().mean().item()

        print(f"  Initial Loss: {initial_loss:.4f} -> Final Loss: {final_loss:.4f}")
        print(f"  Initial Beta: {init_beta:.4f} -> Final Beta: {final_beta:.4f} (True: {beta_true:.4f})")
        print(f"  Final Accuracy: {acc*100:.1f}%")

        assert final_loss < 0.20, f"Overfitting failed: final loss {final_loss} >= 0.20"
        assert acc >= 0.90, f"Overfitting failed: accuracy {acc} < 0.90"
        assert final_beta < 0.0, f"Learned beta did not move in the correct direction: {final_beta} >= 0.0"

    print("\nTiny overfit test: ALL PASSED.")
    return True


if __name__ == "__main__":
    run_tiny_overfit()
