"""Scratch diagnosis script for Gate V invariant tests."""
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from baselines.dtr_c.model import DTRCModel
from scripts.gen10.profile_refit import (
    CachedWindows64,
    refit_head_parameters_lbfgs,
    run_profile_refit_multistart,
    run_bidirectional_profile_sweep,
)

def run_clean_toy(beta_star=-2.5, n_samples=5000, seed=42):
    rng = torch.Generator().manual_seed(seed)
    d = 16
    m = 5
    v = torch.randn(n_samples, m, d, generator=rng)
    u = torch.zeros(n_samples, m)
    offset = torch.zeros(n_samples, m)
    lags = torch.linspace(0.0, 365.0, m).unsqueeze(0).repeat(n_samples, 1)
    tau = torch.log1p(lags / 7.0)
    hist_mask = torch.ones(n_samples, m, dtype=torch.bool)
    ages = torch.rand(n_samples, generator=rng) * 17.0 + 0.5
    z = (ages - 9.0) / 9.0

    lam = F.softplus(0.0 + beta_star * z.unsqueeze(1))
    w = torch.exp(-lam * tau)
    h = (w.unsqueeze(-1) * v).sum(dim=1)

    # True linear head
    w_true = torch.randn(d, 1, generator=rng) * 0.5
    b_true = -0.2
    logits = h @ w_true + b_true
    probs = torch.sigmoid(logits)
    labels = (torch.rand(probs.shape, generator=rng) < probs).float()

    cache = CachedWindows64(v, u, offset, tau, hist_mask, z, labels, lags)

    # Model
    model = DTRCModel(n_codes=50, n_targets=1, d_model=d, arm="age_temporal", encoder_type="attention_pooling")
    
    # Let's inspect refit with multi-start
    res = run_profile_refit_multistart(model, cache, beta_starts=(-3.5, -2.5, -1.5, 0.0, 1.5, 2.5, 3.5), max_iter=200)
    print(f"Toy N={n_samples} True beta={beta_star:+.2f} -> Recovered={res['learned_beta']:+.4f} (Error={abs(res['learned_beta'] - beta_star):.4f})")
    return res

if __name__ == "__main__":
    run_clean_toy(-2.5, 5000, 42)
    run_clean_toy(+2.5, 5000, 42)
