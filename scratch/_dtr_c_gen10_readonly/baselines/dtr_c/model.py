"""DTR-C: Content-Dependent Temporal Decay with Raw Additive Aggregation.

Verified, identifiable production implementation of Developmental Temporal Retrieval (Variant C)
with Generation 9 modular architecture extensions:
  A0: Centered persistence offset (none | running_mean | layernorm)
  A1: Per-group age coefficients with partial pooling (global | per_group, kappa penalty)
  A2: Group-wise / label-wise queries (shared | per_group)
  A3a: Log link (softplus | exp)
  A3b: Spline age basis (linear | spline, nu smoothness penalty)
  A4: Age-at-event conditioning (prediction | event | both)
  A5: Retention floor (off | content)
  A6: Paper-spec aggregation (raw_sum | mass_aware)
  A7: Residual on strong backbone
"""
from __future__ import annotations

import math
from typing import Any, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

from baselines.dtr_c.spline import NaturalCubicSplineBasis

AGE_CENTER = 9.0
AGE_SCALE = 9.0
CONTENT_SCORE_EXP_CLAMP = 20.0
DAYS_PER_YEAR = 365.25


def z_of_age(age: torch.Tensor) -> torch.Tensor:
    """Pediatric age normalization z(a) = (a - 9) / 9."""
    return (age - AGE_CENTER) / AGE_SCALE


class DeepSetsEncoder(nn.Module):
    """Encounter content encoder: DeepSets mean-pool over clinical codes -> MLP."""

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
        if hasattr(self, "code_emb_table"):
            ids = enc_code_ids.clamp(0, getattr(self, "n_emb_codes", self.code_emb_table.shape[0]) - 1)
            e = self.code_proj(self.code_emb_table[ids])
        else:
            e = self.code_emb(enc_code_ids)
        mask = enc_code_mask.to(e.dtype).unsqueeze(-1)
        summed = (e * mask).sum(dim=2)
        denom = mask.sum(dim=2).clamp(min=1.0)
        return self.enc_mlp(summed / denom)


class AttentionPoolingEncoder(nn.Module):
    """Encounter content encoder: Learnable attention pooling over codes -> MLP (E01)."""

    def __init__(
        self,
        n_codes: int,
        d_model: int,
        dropout: float = 0.0,
        attn_hidden_dim: int | None = None,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.code_emb = nn.Embedding(n_codes, d_model, padding_idx=0)
        h_dim = attn_hidden_dim or d_model
        self.attn_net = nn.Sequential(
            nn.Linear(d_model, h_dim),
            nn.Tanh(),
            nn.Dropout(dropout),
            nn.Linear(h_dim, 1, bias=False),
        )
        self.enc_mlp = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )

    def forward(self, enc_code_ids: torch.Tensor, enc_code_mask: torch.Tensor) -> torch.Tensor:
        if hasattr(self, "code_emb_table"):
            ids = enc_code_ids.clamp(0, getattr(self, "n_emb_codes", self.code_emb_table.shape[0]) - 1)
            e = self.code_proj(self.code_emb_table[ids])
        else:
            e = self.code_emb(enc_code_ids)
        scores = self.attn_net(e).squeeze(-1)  # [B, M, K]
        scores = scores.masked_fill(~enc_code_mask, -1e9)
        attn_weights = F.softmax(scores, dim=-1)  # [B, M, K]

        has_any_code = enc_code_mask.any(dim=-1, keepdim=True)  # [B, M, 1]
        attn_weights = attn_weights * has_any_code.to(attn_weights.dtype)

        pooled = (attn_weights.unsqueeze(-1) * e).sum(dim=2)  # [B, M, d]
        return self.enc_mlp(pooled)


class IntraEncounterTransformerEncoder(nn.Module):
    """Encounter content encoder: Intra-encounter Transformer over codes -> pooling -> MLP (E02)."""

    def __init__(
        self,
        n_codes: int,
        d_model: int,
        n_layers: int = 1,
        n_heads: int = 4,
        d_ff: int | None = None,
        dropout: float = 0.0,
        pooling: Literal["mean", "attention"] = "mean",
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.pooling = pooling
        self.code_emb = nn.Embedding(n_codes, d_model, padding_idx=0)

        ff_dim = d_ff or (d_model * 2)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=ff_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)

        if pooling == "attention":
            self.attn_net = nn.Sequential(
                nn.Linear(d_model, d_model),
                nn.Tanh(),
                nn.Dropout(dropout),
                nn.Linear(d_model, 1, bias=False),
            )
        else:
            self.attn_net = None

        self.enc_mlp = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )

    def forward(self, enc_code_ids: torch.Tensor, enc_code_mask: torch.Tensor) -> torch.Tensor:
        B, M, K = enc_code_ids.shape
        if hasattr(self, "code_emb_table"):
            ids = enc_code_ids.clamp(0, getattr(self, "n_emb_codes", self.code_emb_table.shape[0]) - 1)
            e = self.code_proj(self.code_emb_table[ids])
        else:
            e = self.code_emb(enc_code_ids)
        BM = B * M
        e_flat = e.view(BM, K, self.d_model)
        mask_flat = enc_code_mask.view(BM, K)
        pad_mask_flat = ~mask_flat

        all_pad = pad_mask_flat.all(dim=1)
        safe_pad_mask = pad_mask_flat.clone()
        safe_pad_mask[all_pad, 0] = False

        trans_out = self.transformer(e_flat, src_key_padding_mask=safe_pad_mask)

        if self.pooling == "attention" and self.attn_net is not None:
            scores = self.attn_net(trans_out).squeeze(-1)
            scores = scores.masked_fill(~mask_flat, -1e9)
            attn_weights = F.softmax(scores, dim=-1)
            has_any = mask_flat.any(dim=-1, keepdim=True)
            attn_weights = attn_weights * has_any.to(attn_weights.dtype)
            pooled = (attn_weights.unsqueeze(-1) * trans_out).sum(dim=1)
        else:
            mask_f = mask_flat.unsqueeze(-1).to(trans_out.dtype)
            summed = (trans_out * mask_f).sum(dim=1)
            denom = mask_f.sum(dim=1).clamp(min=1.0)
            pooled = summed / denom

        pooled = pooled.masked_fill(all_pad.unsqueeze(-1), 0.0)
        v = pooled.view(B, M, self.d_model)
        return self.enc_mlp(v)


class DTRCModel(nn.Module):
    """Production Variant C implementation with Generation 9 architectural modularity."""

    def __init__(
        self,
        n_codes: int,
        n_targets: int,
        d_model: int = 64,
        *,
        arm: Literal[
            "age_temporal",
            "temporal_only",
            "age_only",
            "no_explicit_age",
            "global_decay",
            "uniform_relevance",
        ] = "age_temporal",
        encoder_type: Literal["deepsets", "attention_pooling", "transformer"] = "deepsets",
        encoder_kwargs: dict[str, Any] | None = None,
        dropout: float = 0.0,
        prevalence_prior: torch.Tensor | None = None,
        # Generation 9 Architectural Factors
        persistence_centering: Literal["none", "running_mean", "layernorm"] = "none",
        beta_mode: Literal["global", "per_group"] = "global",
        theta0_mode: Literal["global", "per_group"] = "global",
        n_groups: int = 32,
        beta_pool_penalty: float = 0.0,
        query_mode: Literal["shared", "per_group"] = "shared",
        history_head: Literal["mlp", "additive", "additive_ctx"] = "mlp",
        lambda_link: Literal["softplus", "exp", "log_centered"] = "softplus",
        age_mean: float = 9.0,
        age_std: float = 9.0,
        theta0_init: float | None = None,
        age_basis: Literal["linear", "spline"] = "linear",
        spline_knots: int | list[float] = 4,
        spline_smoothness: float = 0.0,
        age_conditioning: Literal["prediction", "event", "both"] = "prediction",
        retention_floor: Literal["off", "content"] = "off",
        aggregation: Literal["raw_sum", "mass_aware"] = "raw_sum",
        backbone_dim: int = 0,
    ) -> None:
        super().__init__()
        self.arm = arm
        self.n_codes = n_codes
        self.n_targets = n_targets
        self.d_model = d_model
        self.encoder_type = encoder_type
        self.encoder_kwargs = encoder_kwargs or {}
        self.dropout = dropout

        # Gen 9 & Phase 0b configurations
        self.persistence_centering = persistence_centering
        self.beta_mode = beta_mode
        self.theta0_mode = theta0_mode
        self.n_groups = n_groups
        self.beta_pool_penalty = beta_pool_penalty
        self.query_mode = query_mode
        self.history_head_type = history_head
        self.lambda_link = lambda_link
        self.register_buffer("age_mean", torch.tensor(float(age_mean), dtype=torch.float32))
        self.register_buffer("age_std", torch.tensor(float(age_std), dtype=torch.float32))
        self.age_basis = age_basis
        self.spline_smoothness = spline_smoothness
        self.age_conditioning = age_conditioning
        self.retention_floor = retention_floor
        self.aggregation = aggregation
        self.backbone_dim = backbone_dim

        # Arm flags
        self.use_age_temporal = arm in ("age_temporal", "global_decay")
        self.use_temporal = arm in ("age_temporal", "temporal_only", "global_decay", "uniform_relevance")
        self.use_content_persistence = arm not in ("global_decay", "age_only", "no_explicit_age")
        self.use_content_relevance = arm != "uniform_relevance"
        self.use_age_head = arm != "no_explicit_age"

        # 1. Content representation v_m
        if encoder_type == "deepsets":
            self.encounter_encoder = DeepSetsEncoder(n_codes, d_model, dropout=dropout)
        elif encoder_type == "attention_pooling":
            self.encounter_encoder = AttentionPoolingEncoder(
                n_codes, d_model, dropout=dropout, **self.encoder_kwargs,
            )
        elif encoder_type == "transformer":
            self.encounter_encoder = IntraEncounterTransformerEncoder(
                n_codes, d_model, dropout=dropout, **self.encoder_kwargs,
            )
        else:
            raise ValueError(f"Unknown encoder_type: {encoder_type}")

        # 2. Content relevance u_m = (q^T k_m) / sqrt(d)
        if self.use_content_relevance:
            if query_mode == "shared":
                self.content_query = nn.Parameter(torch.randn(d_model) * 0.02)
            else:
                self.content_query = nn.Parameter(torch.randn(n_groups, d_model) * 0.02)
            self.content_key = nn.Linear(d_model, d_model, bias=False)
        else:
            self.content_query = None
            self.content_key = None

        # 3. Content persistence offset: r^T v_m (Identifiable: bias=False)
        if self.use_content_persistence:
            self.persistence_projection = nn.Linear(d_model, 1, bias=False)
            nn.init.zeros_(self.persistence_projection.weight)
        else:
            self.persistence_projection = None

        # A0 Centering module / buffer
        if persistence_centering == "running_mean":
            self.register_buffer("v_mean", torch.zeros(d_model))
        elif persistence_centering == "layernorm":
            self.persistence_norm = nn.LayerNorm(d_model, elementwise_affine=False)

        # 4. Decay parameters: theta0 and beta
        # Initialize theta0 according to link function (R0 starts at softplus(0) = log(2))
        if theta0_init is not None:
            init_th0 = float(theta0_init)
        elif lambda_link in ("exp",):
            init_th0 = math.log(math.log(2.0))
        else:
            init_th0 = 0.0
        self.theta0 = nn.Parameter(torch.full((1,), init_th0, dtype=torch.float32))
        if theta0_mode == "per_group":
            self.delta_theta0 = nn.Parameter(torch.zeros(n_groups))

        # Base beta
        self.beta = nn.Parameter(torch.zeros(1))
        if beta_mode == "per_group":
            self.delta_beta = nn.Parameter(torch.zeros(n_groups))

        # Spline basis
        if age_basis == "spline":
            self.spline_basis = NaturalCubicSplineBasis(knots=spline_knots)
            self.beta_spline = nn.Parameter(torch.zeros(self.spline_basis.n_basis))

        # Event age conditioning
        if age_conditioning in ("event", "both"):
            self.beta_event = nn.Parameter(torch.zeros(1))

        if not self.use_age_temporal:
            self.beta.requires_grad_(False)
            if hasattr(self, "delta_beta"):
                self.delta_beta.requires_grad_(False)
            if hasattr(self, "beta_spline"):
                self.beta_spline.requires_grad_(False)
            if hasattr(self, "beta_event"):
                self.beta_event.requires_grad_(False)

        # A5 Retention floor
        if retention_floor == "content":
            self.floor_projection = nn.Linear(d_model, 1)
            nn.init.zeros_(self.floor_projection.weight)
            nn.init.constant_(self.floor_projection.bias, -6.0)

        # 5. Prediction heads: f_history(h), f_age(z), and output bias b
        d_hist_in = (d_model + 1) if aggregation == "mass_aware" else d_model
        if self.history_head_type == "mlp":
            self.history_head = nn.Sequential(
                nn.Linear(d_hist_in, d_model),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_model, n_targets, bias=False),
            )
            nn.init.zeros_(self.history_head[-1].weight)
            self.ctx_head = None
        elif self.history_head_type in ("additive", "additive_ctx"):
            self.history_head = nn.Linear(d_hist_in, n_targets, bias=False)
            nn.init.zeros_(self.history_head.weight)
            if self.history_head_type == "additive_ctx":
                self.ctx_head = nn.Linear(d_model, n_targets, bias=False)
                nn.init.zeros_(self.ctx_head.weight)
            else:
                self.ctx_head = None
        else:
            raise ValueError(f"Unknown history_head type: {self.history_head_type}")

        if self.use_age_head:
            self.age_head = nn.Linear(1, n_targets, bias=False)
            nn.init.zeros_(self.age_head.weight)
        else:
            self.age_head = None

        # A7 Backbone projection
        if backbone_dim > 0:
            self.backbone_head = nn.Linear(backbone_dim, n_targets, bias=False)
            nn.init.zeros_(self.backbone_head.weight)
        else:
            self.backbone_head = None

        self.bias = nn.Parameter(torch.zeros(n_targets))
        if prevalence_prior is not None:
            p = prevalence_prior.clamp(min=1e-4, max=1.0 - 1e-4)
            self.bias.data.copy_(torch.log(p / (1.0 - p)))

    def _load_from_state_dict(
        self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
    ):
        for key in ("age_mean", "age_std"):
            full_key = prefix + key
            if full_key not in state_dict and hasattr(self, key):
                state_dict[full_key] = getattr(self, key)
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )

    def z_of(self, age: torch.Tensor) -> torch.Tensor:
        return z_of_age(age)

    def z_decay_of(self, age: torch.Tensor) -> torch.Tensor:
        """Normalized age for temporal decay rate.

        For 'log_centered': uses training-set standardized age (age - age_mean) / age_std.
        For others: uses standard pediatric normalization z(a) = (a - 9) / 9.
        """
        if self.lambda_link == "log_centered":
            return (age - self.age_mean) / self.age_std.clamp(min=1e-6)
        return self.z_of(age)

    def get_temporal_params(self) -> list[nn.Parameter]:
        """Return all age-temporal parameters for E1 zero-weight-decay optimizer grouping."""
        temporal = [self.theta0]
        if hasattr(self, "delta_theta0"):
            temporal.append(self.delta_theta0)
        if self.beta.requires_grad:
            temporal.append(self.beta)
        if hasattr(self, "delta_beta") and self.delta_beta.requires_grad:
            temporal.append(self.delta_beta)
        if hasattr(self, "beta_spline") and self.beta_spline.requires_grad:
            temporal.append(self.beta_spline)
        if hasattr(self, "beta_event") and self.beta_event.requires_grad:
            temporal.append(self.beta_event)
        return temporal

    def get_base_params(self) -> list[nn.Parameter]:
        """Return all non-temporal trainable parameters."""
        temp_ids = {id(p) for p in self.get_temporal_params()}
        return [p for p in self.parameters() if id(p) not in temp_ids and p.requires_grad]

    def get_regularization_loss(self) -> torch.Tensor:
        """Compute pooling and smoothness penalties (A1 kappa penalty and A3b nu penalty)."""
        loss = torch.zeros(1, device=self.bias.device, dtype=self.bias.dtype).squeeze()
        if self.beta_mode == "per_group" and self.beta_pool_penalty > 0.0 and hasattr(self, "delta_beta"):
            loss = loss + self.beta_pool_penalty * (self.delta_beta ** 2).sum()
        if self.age_basis == "spline" and self.spline_smoothness > 0.0 and hasattr(self, "beta_spline"):
            loss = loss + self.spline_smoothness * self.spline_basis.second_difference_penalty(self.beta_spline)
        return loss

    def _link(self, s: torch.Tensor) -> torch.Tensor:
        if self.lambda_link in ("exp", "log_centered"):
            return torch.exp(torch.clamp(s, min=-20.0, max=20.0))
        return F.softplus(s)

    def lambda_of(
        self,
        age: torch.Tensor,
        v_enc: torch.Tensor | None = None,
        theta_override: torch.Tensor | None = None,
        beta_override: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute lambda(a) for evaluation and diagnostics."""
        z = self.z_decay_of(age)
        th0 = self.theta0 if theta_override is None else theta_override
        b = self.beta if beta_override is None else beta_override

        if v_enc is not None and self.use_content_persistence and self.persistence_projection is not None:
            if self.persistence_centering == "running_mean" and hasattr(self, "v_mean"):
                v_eff = v_enc - self.v_mean
            elif self.persistence_centering == "layernorm" and hasattr(self, "persistence_norm"):
                v_eff = self.persistence_norm(v_enc)
            else:
                v_eff = v_enc
            r_offset = self.persistence_projection(v_eff).squeeze(-1)
            th = th0 + r_offset
        else:
            th = th0

        if th.dim() > z.dim():
            z = z.view(z.shape + (1,) * (th.dim() - z.dim()))

        if self.use_age_temporal and (beta_override is None or beta_override != 0):
            if self.age_basis == "spline" and hasattr(self, "spline_basis"):
                basis = self.spline_basis(z)
                age_term = (basis * self.beta_spline).sum(dim=-1)
                return self._link(th + age_term)
            return self._link(th + b * z)
        return self._link(th).expand_as(z) if th.shape != z.shape else self._link(th)

    def lambda_of_encounters(
        self,
        age: torch.Tensor,
        v_enc: torch.Tensor,
        tau: torch.Tensor | None = None,
        group_idx: int | None = None,
    ) -> torch.Tensor:
        """Vectorized encounter-level decay rates lambda_m(a)."""
        z_pred = self.z_decay_of(age)
        if self.persistence_centering == "running_mean" and hasattr(self, "v_mean"):
            v_eff = v_enc - self.v_mean
        elif self.persistence_centering == "layernorm" and hasattr(self, "persistence_norm"):
            v_eff = self.persistence_norm(v_enc)
        else:
            v_eff = v_enc

        offset = self.persistence_projection(v_eff).squeeze(-1) if self.persistence_projection is not None else 0.0

        if self.theta0_mode == "per_group" and group_idx is not None and hasattr(self, "delta_theta0"):
            th = self.theta0 + self.delta_theta0[group_idx] + offset
        else:
            th = self.theta0 + offset

        if self.use_age_temporal:
            if self.age_conditioning == "event" and tau is not None:
                lag_days = 7.0 * (torch.exp(tau) - 1.0)
                age_event = torch.clamp(age - lag_days / DAYS_PER_YEAR, min=0.0)
                z_event = self.z_of(age_event)
                age_term = self.beta_event * z_event
            elif self.age_conditioning == "both" and tau is not None:
                lag_days = 7.0 * (torch.exp(tau) - 1.0)
                age_event = torch.clamp(age - lag_days / DAYS_PER_YEAR, min=0.0)
                z_event = self.z_of(age_event)
                b_val = (self.beta + self.delta_beta[group_idx]) if (self.beta_mode == "per_group" and group_idx is not None) else self.beta
                age_term = b_val * z_pred + self.beta_event * z_event
            elif self.age_basis == "spline" and hasattr(self, "spline_basis"):
                basis = self.spline_basis(z_pred)
                age_term = (basis * self.beta_spline).sum(dim=-1)
            else:
                b_val = (self.beta + self.delta_beta[group_idx]) if (self.beta_mode == "per_group" and group_idx is not None) else self.beta
                age_term = b_val * z_pred
            s = th + age_term
        else:
            s = th
        return self._link(s)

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
        enc_lag_days: torch.Tensor | None = None,
        backbone_repr: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> torch.Tensor | dict[str, torch.Tensor]:
        B = enc_code_ids.size(0)
        hist_mask = ~enc_padding_mask  # [B, M]
        hist_f = hist_mask.to(torch.float32)

        # 1. Encounter representations v_m: [B, M, d]
        v = self.encounter_encoder(enc_code_ids, enc_code_mask)

        # 2. Content relevance u_m
        is_per_group = (self.query_mode == "per_group" or self.beta_mode == "per_group")
        if self.use_content_relevance and self.content_key is not None:
            k = self.content_key(v)  # [B, M, d]
            scale = math.sqrt(self.d_model)
            if self.query_mode == "shared":
                u = torch.einsum("bmd,d->bm", k, self.content_query) / scale
                u = u.clamp(max=CONTENT_SCORE_EXP_CLAMP)
                u = u.masked_fill(~hist_mask, 0.0)
            else:
                # Per-group query: [G, d]
                u = torch.einsum("bmd,gd->bmg", k, self.content_query) / scale
                u = u.clamp(max=CONTENT_SCORE_EXP_CLAMP)
                u = u.masked_fill((~hist_mask).unsqueeze(-1), 0.0)
        else:
            u = torch.zeros(B, enc_code_ids.size(1), self.n_groups, device=v.device) if is_per_group else torch.zeros_like(hist_f)

        # 3. Persistence offset r^T v_m with optional centering
        if self.use_temporal and self.use_content_persistence and self.persistence_projection is not None:
            if self.persistence_centering == "running_mean":
                if self.training and hist_mask.any():
                    valid_v = v[hist_mask]
                    if valid_v.numel() > 0:
                        batch_mean = valid_v.mean(dim=0).detach()
                        self.v_mean.mul_(0.99).add_(batch_mean * 0.01)
                v_eff = v - self.v_mean.view(1, 1, -1)
            elif self.persistence_centering == "layernorm":
                v_eff = self.persistence_norm(v)
            else:
                v_eff = v
            offset = self.persistence_projection(v_eff).squeeze(-1) * hist_f  # [B, M]
        else:
            offset = torch.zeros_like(hist_f)

        # 4. Temporal decay lambda_m and gate g_m
        z_age = self.z_of(age)
        a_ref = gate_age if gate_age is not None else age
        z_gate = self.z_decay_of(a_ref)

        if self.use_temporal:
            # Base theta
            if self.theta0_mode == "per_group":
                theta_m = self.theta0 + self.delta_theta0.view(1, 1, self.n_groups) + offset.unsqueeze(-1)
            else:
                theta_m = (self.theta0 + offset).unsqueeze(-1) if is_per_group else (self.theta0 + offset)

            # Age term in gate
            if self.use_age_temporal and not beta_zero:
                # Age-at-event calculation if needed
                if self.age_conditioning in ("event", "both"):
                    if enc_lag_days is not None:
                        lags = enc_lag_days
                    else:
                        lags = 7.0 * (torch.exp(enc_tau) - 1.0)
                    a_ref = gate_age if gate_age is not None else age
                    a_event = torch.clamp(a_ref.unsqueeze(1) - lags / DAYS_PER_YEAR, min=0.0)
                    z_event = self.z_of(a_event)

                if self.age_basis == "spline":
                    basis_z = self.spline_basis(z_gate)  # [B, n_basis]
                    age_term = (basis_z * self.beta_spline).sum(dim=-1, keepdim=True)  # [B, 1]
                    if is_per_group:
                        age_term = age_term.unsqueeze(-1)
                elif self.age_conditioning == "event":
                    age_term = self.beta_event * z_event  # [B, M]
                    if is_per_group:
                        age_term = age_term.unsqueeze(-1)
                elif self.age_conditioning == "both":
                    if self.beta_mode == "per_group":
                        beta_eff = self.beta + self.delta_beta  # [G]
                        age_term = (beta_eff.view(1, 1, self.n_groups) * z_gate.view(B, 1, 1)
                                    + self.beta_event * z_event.unsqueeze(-1))
                    else:
                        age_term = (self.beta * z_gate).unsqueeze(1) + self.beta_event * z_event
                        if is_per_group:
                            age_term = age_term.unsqueeze(-1)
                else:
                    # Standard prediction age
                    if self.beta_mode == "per_group":
                        beta_eff = self.beta + self.delta_beta  # [G]
                        age_term = beta_eff.view(1, 1, self.n_groups) * z_gate.view(B, 1, 1)  # [B, 1, G]
                    else:
                        age_term = (self.beta * z_gate).unsqueeze(-1)  # [B, 1]
                        if is_per_group:
                            age_term = age_term.unsqueeze(-1)

                s_m = theta_m + age_term
            else:
                s_m = theta_m

            lam = self._link(s_m)
            hist_exp = hist_f.unsqueeze(-1) if is_per_group else hist_f
            tau_exp = enc_tau.unsqueeze(-1) if is_per_group else enc_tau
            lam_safe = lam * hist_exp + (1.0 - hist_exp) * 1.0

            raw_exp = torch.exp(-lam_safe * tau_exp)
            if self.retention_floor == "content":
                rho = torch.sigmoid(self.floor_projection(v)).squeeze(-1)  # [B, M]
                if is_per_group:
                    rho = rho.unsqueeze(-1)
                g = (rho + (1.0 - rho) * raw_exp) * hist_exp
            else:
                g = raw_exp * hist_exp
        else:
            lam = torch.ones_like(u)
            g = hist_f.unsqueeze(-1) if is_per_group else hist_f

        # 5. History weighting and aggregation
        if is_per_group:
            # u: [B, M, G] or [B, M] broadcasted; g: [B, M, G]
            u_g = u if u.dim() == 3 else u.unsqueeze(-1)
            g_g = g if g.dim() == 3 else g.unsqueeze(-1)
            w = torch.exp(u_g) * g_g * hist_f.unsqueeze(-1)  # [B, M, G]
            # h: [B, G, d]
            h = torch.einsum("bmg,bmd->bgd", w, v)
        else:
            w = torch.exp(u) * g * hist_f  # [B, M]
            if self.aggregation == "mass_aware":
                sum_w = w.sum(dim=1, keepdim=True)  # [B, 1]
                h_mean = (w.unsqueeze(-1) * v).sum(dim=1) / (sum_w + 1e-6)  # [B, d]
                m_w = torch.log1p(sum_w)  # [B, 1]
                h = torch.cat([h_mean, m_w], dim=-1)  # [B, d+1]
            else:
                h = (w.unsqueeze(-1) * v).sum(dim=1)  # [B, d]

        # 6. Structurally additive prediction
        if is_per_group:
            if self.history_head_type == "mlp":
                h_hidden = self.history_head[0](h)  # [B, G, d]
                h_hidden = self.history_head[1](h_hidden)  # GELU
                h_hidden = self.history_head[2](h_hidden)  # Dropout
                w_out = self.history_head[3].weight  # [n_targets, d]
                history_logit = (h_hidden * w_out.unsqueeze(0)).sum(dim=-1)  # [B, n_targets]
            else:
                w_out = self.history_head.weight  # [n_targets, d]
                history_logit = (h * w_out.unsqueeze(0)).sum(dim=-1)
        else:
            history_logit = self.history_head(h)

        if self.history_head_type == "additive_ctx" and self.ctx_head is not None:
            sum_v = (v * hist_f.unsqueeze(-1)).sum(dim=1)  # [B, d]
            denom_v = hist_f.sum(dim=1, keepdim=True).clamp(min=1.0)  # [B, 1]
            mean_v = sum_v / denom_v  # [B, d]
            has_enc = (hist_f.sum(dim=1, keepdim=True) > 0).to(v.dtype)
            mean_v = mean_v * has_enc
            ctx_logit = self.ctx_head(mean_v)
            history_logit = history_logit + ctx_logit
        else:
            ctx_logit = None

        if self.use_age_head and self.age_head is not None:
            age_logit = self.age_head(z_age.unsqueeze(-1))
        else:
            age_logit = torch.zeros_like(history_logit)

        total_logit = history_logit + age_logit + self.bias

        if self.backbone_head is not None and backbone_repr is not None:
            total_logit = total_logit + self.backbone_head(backbone_repr)

        if return_parts:
            parts = {
                "logits": total_logit,
                "history_logit": history_logit,
                "age_logit": age_logit,
                "bias": self.bias,
                "v": v,
                "u": u,
                "offset": offset,
                "lambda": lam,
                "g": g,
                "w": w,
                "h": h,
            }
            if ctx_logit is not None:
                parts["ctx_logit"] = ctx_logit
            return parts
        return total_logit
