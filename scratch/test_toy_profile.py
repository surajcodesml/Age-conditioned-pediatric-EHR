"""Examine profile loss curve on the toy data."""
import torch
import torch.nn.functional as F
import numpy as np
from baselines.dtr_c.model import DTRCModel
from scripts.gen10.profile_refit import CachedWindows64, refit_head_parameters_lbfgs

def test_profile_curve():
    rng = torch.Generator().manual_seed(42)
    d = 16
    m = 5
    n_samples = 5000
    beta_star = -2.5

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

    w_true = torch.randn(d, 1, generator=rng) * 0.5
    b_true = -0.2
    logits = h @ w_true + b_true
    probs = torch.sigmoid(logits)
    labels = (torch.rand(probs.shape, generator=rng) < probs).float()

    cache = CachedWindows64(v, u, offset, tau, hist_mask, z, labels, lags)

    model = DTRCModel(n_codes=50, n_targets=1, d_model=d, arm="age_temporal")

    for b in [-3.5, -3.0, -2.7, -2.5, -2.3, -2.0, -1.5, -1.0, 0.0, 1.0]:
        res = refit_head_parameters_lbfgs(model, cache, beta_fixed=b, max_iter=100)
        print(f"Beta = {b:+.2f} -> Loss = {res['final_train_bce']:.6f}")

if __name__ == "__main__":
    test_profile_curve()
