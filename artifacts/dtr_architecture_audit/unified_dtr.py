"""Configurable Developmental Temporal Retrieval (DTR) for Architecture Audit.

Implements the four audited variants within a single unified, identifiable architecture:
  Variant A: Global lambda(a), raw additive aggregation
  Variant B: Global lambda(a), weighted mean + log mass aggregation
  Variant C: Content-dependent persistence lambda_m(a), raw additive aggregation
  Variant D: Content-dependent persistence lambda_m(a), weighted mean + log mass aggregation

Identifiability fixes:
  1. Exactly ONE persistence baseline intercept: theta0.
     In content-dependent variants, persistence_projection has bias=False:
       theta_m = theta0 + r^T v_m
  2. Exactly ONE output bias vector: self.bias.
     history_head[-1] and age_head have bias=False:
       logit = f_history(h) + f_age(z) + b

Discrepancy fixes:
  - Global variants (A, B) correctly include beta * z(a) in lambda(a) when age_temporal=True.
  - Decoupled gate_age enables isolated 4-condition age-shuffle interventions.
"""
from __future__ import annotations

import math
from typing import Any, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

from synthetic_age_temporal.config import AGE_CENTER, AGE_SCALE

CONTENT_SCORE_EXP_CLAMP = 20.0


def z_of_age(age: torch.Tensor) -> torch.Tensor:
    return (age - AGE_CENTER) / AGE_SCALE


class EncounterEncoder(nn.Module):
    """f_enc(C_m): DeepSets mean-pool over codes -> MLP. No age/tau."""

    def __init__(self, n_codes: int, d_model: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.code_emb = nn.Embedding(n_codes, d_model, padding_idx=0)
        self.enc_mlp = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )

    def forward(self, enc_code_ids: torch.Tensor, enc_code_mask: torch.Tensor) -> torch.Tensor:
        e = self.code_emb(enc_code_ids)
        mask = enc_code_mask.to(e.dtype).unsqueeze(-1)
        summed = (e * mask).sum(dim=2)
        denom = mask.sum(dim=2).clamp(min=1.0)
        return self.enc_mlp(summed / denom)


class ConfigurableDTR(nn.Module):
    """Unified Configurable DTR architecture with identifiable parameters."""

    def __init__(
        self,
        n_codes: int,
        n_targets: int,
        d_model: int = 64,
        *,
        variant: Literal["A_global_raw", "B_global_mass", "C_content_raw", "D_content_mass"] = "A_global_raw",
        age_temporal: bool = True,
        dropout: float = 0.0,
        max_codes_per_encounter: int = 32,
        identifiable_biases: bool = True,
    ) -> None:
        super().__init__()
        self.variant = variant
        self.age_temporal = bool(age_temporal)
        self.d_model = d_model
        self.n_targets = n_targets
        self.max_codes_per_encounter = max_codes_per_encounter
        self.identifiable_biases = identifiable_biases

        # Variant breakdown
        # A: global decay, raw additive
        # B: global decay, weighted mean + log mass
        # C: content persistence, raw additive
        # D: content persistence, weighted mean + log mass
        self.content_persistence = variant in ("C_content_raw", "D_content_mass")
        self.aggregation = "weighted_mean_plus_log_mass" if variant in ("B_global_mass", "D_content_mass") else "raw_additive"

        # Encounter encoder f_enc(C_m): content only
        self.encounter_encoder = EncounterEncoder(n_codes, d_model, dropout=dropout)

        # Content relevance: u_m = (q . k_m) / sqrt(d)
        self.content_query = nn.Parameter(torch.randn(d_model) * 0.02)
        self.content_key = nn.Linear(d_model, d_model, bias=False)

        # Content-dependent persistence projection: r^T v_m
        # Identifiable: bias=False when identifiable_biases is True (theta0 is sole intercept)
        if self.content_persistence:
            self.persistence_projection = nn.Linear(d_model, 1, bias=not identifiable_biases)
            nn.init.zeros_(self.persistence_projection.weight)
            if self.persistence_projection.bias is not None:
                nn.init.zeros_(self.persistence_projection.bias)
        else:
            self.persistence_projection = None

        # Baseline decay intercept theta0 and developmental interaction slope beta
        self.theta0 = nn.Parameter(torch.zeros(1))
        self.beta = nn.Parameter(torch.zeros(1))
        if not self.age_temporal:
            self.beta.requires_grad_(False)

        # Structurally additive prediction heads
        hist_in = d_model + (1 if self.aggregation == "weighted_mean_plus_log_mass" else 0)
        head_bias = not identifiable_biases
        self.history_head = nn.Sequential(
            nn.Linear(hist_in, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, n_targets, bias=head_bias),
        )
        self.age_head = nn.Linear(1, n_targets, bias=head_bias)
        self.bias = nn.Parameter(torch.zeros(n_targets))

        self._cache: dict[str, torch.Tensor] | None = None

    def z_of(self, age: torch.Tensor) -> torch.Tensor:
        return z_of_age(age)

    def persistence_offset(self, v: torch.Tensor) -> torch.Tensor:
        if not self.content_persistence or self.persistence_projection is None:
            return torch.zeros(v.shape[:-1], device=v.device, dtype=v.dtype)
        return self.persistence_projection(v).squeeze(-1)

    def lambda_of(
        self,
        age: torch.Tensor,
        persistence_offset: torch.Tensor | None = None,
        theta_override: torch.Tensor | None = None,
        beta_override: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute lambda = softplus(theta + beta * z(a))."""
        z = self.z_of(age)
        th0 = self.theta0 if theta_override is None else theta_override
        b = self.beta if beta_override is None else beta_override

        if persistence_offset is not None and self.content_persistence:
            th = th0 + persistence_offset
        else:
            th = th0

        if th.dim() > z.dim():
            z = z.view(z.shape + (1,) * (th.dim() - z.dim()))

        if self.age_temporal and (beta_override is None or beta_override != 0):
            return F.softplus(th + b * z)
        return F.softplus(th).expand_as(z) if th.shape != z.shape else F.softplus(th)

    def forward(
        self,
        enc_code_ids: torch.Tensor,
        enc_code_mask: torch.Tensor,
        enc_tau: torch.Tensor,
        enc_padding_mask: torch.Tensor,
        age: torch.Tensor,
        gate_age: torch.Tensor | None = None,
        return_parts: bool = False,
        beta_zero: bool = False,
        **kwargs: Any,
    ) -> torch.Tensor | dict[str, torch.Tensor]:
        # 1. Content representation
        v = self.encounter_encoder(enc_code_ids, enc_code_mask)  # [B, M, d]
        hist = ~enc_padding_mask  # [B, M]
        hist_f = hist.to(v.dtype)

        # 2. Content relevance
        k = self.content_key(v)
        scale = math.sqrt(k.size(-1))
        u = torch.einsum("bmd,d->bm", k, self.content_query) / scale
        u = u.masked_fill(~hist, 0.0)

        # 3. Temporal decay
        z_age = self.z_of(age)
        z_gate = z_age if gate_age is None else self.z_of(gate_age)
        z_col = z_gate.unsqueeze(-1)  # [B, 1]

        if self.content_persistence and self.persistence_projection is not None:
            offset = self.persistence_projection(v).squeeze(-1) * hist_f  # [B, M]
            theta_m = self.theta0 + offset
        else:
            offset = torch.zeros_like(hist_f)
            theta_m = self.theta0.expand_as(offset)

        if self.age_temporal and not beta_zero:
            s_m = theta_m + self.beta * z_col
        else:
            s_m = theta_m

        lam = F.softplus(s_m)
        lam = lam * hist_f + (1.0 - hist_f) * 1.0  # Safe pads

        # 4. Temporal gate and weights
        g = torch.exp(-lam * enc_tau) * hist_f
        u_clamped = u.clamp(max=CONTENT_SCORE_EXP_CLAMP)
        w = torch.exp(u_clamped) * g * hist_f

        # 5. History aggregation
        weighted = (w.unsqueeze(-1) * v).sum(dim=1)  # [B, d]
        M = w.sum(dim=1, keepdim=True)  # [B, 1]

        if self.aggregation == "raw_additive":
            h_hist = weighted
        else:
            h_bar = weighted / (M + 1e-6)
            log_mass = torch.log1p(M)
            h_hist = torch.cat([h_bar, log_mass], dim=-1)

        # 6. Structurally additive prediction heads
        history_logit = self.history_head(h_hist)
        age_logit = self.age_head(z_age.unsqueeze(-1))
        total_logit = history_logit + age_logit + self.bias

        if return_parts:
            return {
                "logits": total_logit,
                "history_logit": history_logit,
                "age_logit": age_logit,
                "bias": self.bias,
                "v": v,
                "u": u,
                "theta_m": theta_m,
                "offset": offset,
                "lambda": lam,
                "g": g,
                "w": w,
                "M": M,
                "h": h_hist,
            }
        return total_logit


def convert_legacy_checkpoint(
    legacy_sd: dict[str, torch.Tensor],
    target_model: ConfigurableDTR,
) -> dict[str, torch.Tensor]:
    """Mathematically equivalent conversion from legacy checkpoint to ConfigurableDTR."""
    new_sd = target_model.state_dict()

    # Direct copies
    for key in ["encounter_encoder.code_emb.weight",
                "encounter_encoder.enc_mlp.0.weight", "encounter_encoder.enc_mlp.0.bias",
                "encounter_encoder.enc_mlp.3.weight", "encounter_encoder.enc_mlp.3.bias",
                "content_query", "content_key.weight",
                "history_head.0.weight", "history_head.0.bias"]:
        if key in legacy_sd:
            new_sd[key] = legacy_sd[key].clone()

    # Persistence projection & theta0
    if target_model.content_persistence and "persistence_projection.weight" in legacy_sd:
        new_sd["persistence_projection.weight"] = legacy_sd["persistence_projection.weight"].clone()
        legacy_b_r = legacy_sd.get("persistence_projection.bias", torch.zeros(1))
        legacy_theta0 = legacy_sd.get("theta0", torch.zeros(1))
        # Fold redundant b_r into theta0
        new_sd["theta0"] = legacy_theta0 + legacy_b_r
    else:
        new_sd["theta0"] = legacy_sd.get("theta0", torch.zeros(1)).clone()

    # Beta
    new_sd["beta"] = legacy_sd.get("beta", torch.zeros(1)).clone()

    # History head & Age head weights
    if "history_head.2.weight" in legacy_sd:
        new_sd["history_head.3.weight" if len(target_model.history_head) > 3 else "history_head.2.weight"] = legacy_sd["history_head.2.weight"].clone()
    new_sd["age_head.weight"] = legacy_sd["age_head.weight"].clone()

    # Biases folding: b_total = b_h2 + b_a + b
    legacy_bh2 = legacy_sd.get("history_head.2.bias", torch.zeros(target_model.n_targets))
    legacy_ba = legacy_sd.get("age_head.bias", torch.zeros(target_model.n_targets))
    legacy_b = legacy_sd.get("bias", torch.zeros(target_model.n_targets))
    new_sd["bias"] = legacy_bh2 + legacy_ba + legacy_b

    return new_sd
