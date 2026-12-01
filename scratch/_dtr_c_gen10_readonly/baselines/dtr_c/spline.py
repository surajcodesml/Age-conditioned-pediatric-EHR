"""Natural cubic spline basis in PyTorch for age-conditioned temporal gating."""
from __future__ import annotations

import torch
import torch.nn as nn


class NaturalCubicSplineBasis(nn.Module):
    """Natural cubic spline basis centered so basis(z=0) = 0.
    
    Uses the Hastings-Tibshirani natural cubic spline parameterization with K knots:
      d_k(z) = [(z - xi_k)_+^3 - (z - xi_K)_+^3] / (xi_K - xi_k)
      basis_0(z) = z
      basis_k(z) = d_k(z) - d_{K-1}(z) - [d_k(0) - d_{K-1}(0)] for k = 1 .. K-2
    """

    def __init__(self, knots: torch.Tensor | list[float] | int = 4) -> None:
        super().__init__()
        if isinstance(knots, int):
            # Default quantiles for z in [-1, 1]
            knots_t = torch.linspace(-0.75, 0.75, steps=knots, dtype=torch.float32)
        elif isinstance(knots, (list, tuple)):
            knots_t = torch.tensor(knots, dtype=torch.float32)
        else:
            knots_t = knots.clone().float()

        assert knots_t.dim() == 1 and len(knots_t) >= 3, "At least 3 knots required"
        knots_sorted, _ = torch.sort(knots_t)
        self.register_buffer("knots", knots_sorted)
        self.n_basis = len(knots_sorted) - 1  # 1 linear + (K - 2) nonlinear

        # Precompute offset at z = 0 so basis(z=0) == 0
        z_zero = torch.zeros(1, dtype=torch.float32)
        with torch.no_grad():
            raw_zero = self._raw_basis(z_zero)
            self.register_buffer("offset_zero", raw_zero)

    def _d_k(self, z: torch.Tensor, k: int) -> torch.Tensor:
        xi_k = self.knots[k]
        xi_K = self.knots[-1]
        term1 = torch.relu(z - xi_k).pow(3)
        term2 = torch.relu(z - xi_K).pow(3)
        return (term1 - term2) / (xi_K - xi_k + 1e-8)

    def _raw_basis(self, z: torch.Tensor) -> torch.Tensor:
        # z: [..., 1] or [...]
        orig_shape = z.shape
        z_flat = z.view(-1)
        K = len(self.knots)

        cols = [z_flat]  # basis 0: linear z
        d_K_minus_1 = self._d_k(z_flat, K - 2)
        for k in range(K - 2):
            d_k = self._d_k(z_flat, k)
            cols.append(d_k - d_K_minus_1)

        basis_mat = torch.stack(cols, dim=-1)  # [N, n_basis]
        return basis_mat.view(*orig_shape, self.n_basis)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """Evaluate centered basis at z. Output shape: [..., n_basis]."""
        raw = self._raw_basis(z)
        centered = raw - self.offset_zero.view(*((1,) * z.dim()), self.n_basis)
        return centered

    def second_difference_penalty(self, beta: torch.Tensor) -> torch.Tensor:
        """Compute smoothness penalty sum((Delta^2 beta)^2)."""
        if beta.numel() < 3:
            return torch.zeros(1, device=beta.device, dtype=beta.dtype).squeeze()
        diff2 = beta[2:] - 2.0 * beta[1:-1] + beta[:-2]
        return (diff2 ** 2).sum()
