"""Test toy recovery with 1-layer linear head and N=50k."""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

def run_linear_toy(beta_star=-2.5, n_samples=50000, seed=42):
    rng = torch.Generator().manual_seed(seed)
    d = 16
    m = 5
    v = torch.randn(n_samples, m, d, generator=rng, dtype=torch.float64)
    tau = torch.log1p(torch.linspace(0.0, 365.0, m, dtype=torch.float64).unsqueeze(0).repeat(n_samples, 1) / 7.0)
    ages = torch.rand(n_samples, generator=rng, dtype=torch.float64) * 17.0 + 0.5
    z = (ages - 9.0) / 9.0

    lam = F.softplus(0.0 + beta_star * z.unsqueeze(1))
    w = torch.exp(-lam * tau)
    h = (w.unsqueeze(-1) * v).sum(dim=1)

    w_true = torch.randn(d, 1, generator=rng, dtype=torch.float64) * 0.5
    b_true = -0.3
    logits = h @ w_true + b_true
    probs = torch.sigmoid(logits)
    labels = (torch.rand(probs.shape, generator=rng, dtype=torch.float64) < probs).float()

    # Learnable parameters: beta, theta0, w, b
    beta = nn.Parameter(torch.tensor([0.0], dtype=torch.float64))
    theta0 = nn.Parameter(torch.tensor([0.0], dtype=torch.float64))
    w_head = nn.Parameter(torch.randn(d, 1, generator=rng, dtype=torch.float64) * 0.1)
    b_out = nn.Parameter(torch.tensor([0.0], dtype=torch.float64))

    optimizer = torch.optim.LBFGS(
        [beta, theta0, w_head, b_out],
        lr=1.0,
        max_iter=200,
        line_search_fn="strong_wolfe",
        tolerance_grad=1e-9,
        tolerance_change=1e-12,
    )

    def forward_loss(b_val=None):
        b_eff = beta if b_val is None else torch.tensor([b_val], dtype=torch.float64)
        lam_pred = F.softplus(theta0 + b_eff * z.unsqueeze(1))
        w_pred = torch.exp(-lam_pred * tau)
        h_pred = (w_pred.unsqueeze(-1) * v).sum(dim=1)
        lgt = h_pred @ w_head + b_out
        return F.binary_cross_entropy_with_logits(lgt, labels)

    def closure():
        optimizer.zero_grad()
        loss = forward_loss()
        loss.backward()
        return loss

    optimizer.step(closure)
    refit_beta = float(beta.item())

    # Profile sweep over [-3.5, 3.5] step 0.1
    grid = [round(float(x), 2) for x in np.arange(-3.5, 3.55, 0.1)]
    profile_losses = []
    for b_grid in grid:
        # Optimize theta0, w_head, b_out for fixed b_grid
        sub_opt = torch.optim.LBFGS([theta0, w_head, b_out], lr=1.0, max_iter=50, line_search_fn="strong_wolfe")
        def sub_closure():
            sub_opt.zero_grad()
            l = forward_loss(b_grid)
            l.backward()
            return l
        sub_opt.step(sub_closure)
        with torch.no_grad():
            profile_losses.append(float(forward_loss(b_grid).item()))

    min_idx = int(np.argmin(profile_losses))
    profile_argmin = grid[min_idx]

    err_refit = abs(refit_beta - beta_star)
    err_argmin = abs(profile_argmin - beta_star)
    print(f"Linear Toy beta*={beta_star:+.2f}:")
    print(f"  Refit beta_hat = {refit_beta:+.4f} (err = {err_refit:.4f}, tol<=0.05) -> {'PASS' if err_refit <= 0.05 else 'FAIL'}")
    print(f"  Profile argmin = {profile_argmin:+.4f} (err = {err_argmin:.4f}, tol<=0.10) -> {'PASS' if err_argmin <= 0.10 else 'FAIL'}")

if __name__ == "__main__":
    run_linear_toy(-2.5, 50000, 42)
    run_linear_toy(+2.5, 50000, 42)
