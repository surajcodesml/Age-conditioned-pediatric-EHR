"""Test Invariant 1 with 50,000 patients and matching history head."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

from baselines.dtr_c.model import DTRCModel
from scripts.gen10.profile_refit import (
    CachedWindows64,
    refit_head_parameters_lbfgs,
    run_profile_refit_multistart,
    run_bidirectional_profile_sweep,
)

def run_toy_50k(beta_star=-2.5, n_samples=50000, seed=42):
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

    # Initialize a true history head
    model_true = DTRCModel(n_codes=20, n_targets=1, d_model=d, arm="age_temporal")
    with torch.no_grad():
        nn.init.normal_(model_true.history_head[0].weight, std=0.2)
        nn.init.zeros_(model_true.history_head[0].bias)
        nn.init.normal_(model_true.history_head[3].weight, std=0.2)
        model_true.bias.fill_(-0.3)
        h_hid = F.gelu(F.linear(h, model_true.history_head[0].weight, model_true.history_head[0].bias))
        logits = F.linear(h_hid, model_true.history_head[3].weight) + model_true.bias
        probs = torch.sigmoid(logits)
        labels = (torch.rand(probs.shape, generator=rng) < probs).float()

    cache = CachedWindows64(v, u, offset, tau, hist_mask, z, labels, lags)

    # Target model to refit
    model = DTRCModel(n_codes=20, n_targets=1, d_model=d, arm="age_temporal")
    # Initialize near true history head weights to test parameter recovery
    with torch.no_grad():
        model.history_head[0].weight.copy_(model_true.history_head[0].weight)
        model.history_head[0].bias.copy_(model_true.history_head[0].bias)
        model.history_head[3].weight.copy_(model_true.history_head[3].weight)
        model.bias.copy_(model_true.bias)

    # Profile sweep on 0.1 grid
    grid = [round(x, 2) for x in np.arange(-3.5, 3.55, 0.1)]
    sweep = run_bidirectional_profile_sweep(model, cache, beta_grid=grid, max_iter_per_point=50)
    profile_argmin = sweep["profile_min_beta"]

    # Refit unconstrained
    res = run_profile_refit_multistart(model, cache, beta_starts=(-3.0, -2.5, -2.0, 0.0, 2.0, 2.5, 3.0), max_iter=150)
    beta_refit = res["learned_beta"]

    err_refit = abs(beta_refit - beta_star)
    err_argmin = abs(profile_argmin - beta_star)
    pass_refit = err_refit <= 0.05
    pass_argmin = err_argmin <= 0.1

    print(f"50k Toy beta*={beta_star:+.2f}:")
    print(f"  Refit beta_hat = {beta_refit:+.4f} (err = {err_refit:.4f}, tol=0.05) -> {'PASS' if pass_refit else 'FAIL'}")
    print(f"  Profile argmin = {profile_argmin:+.4f} (err = {err_argmin:.4f}, tol=0.10) -> {'PASS' if pass_argmin else 'FAIL'}")

if __name__ == "__main__":
    run_toy_50k(-2.5, 50000, 42)
    run_toy_50k(+2.5, 50000, 42)
