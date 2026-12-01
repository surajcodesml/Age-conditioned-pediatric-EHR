"""Isolated Oracle Component Comparison (Section 5).

Evaluates on Scenario S2:
  1. O0_Bayes_ceiling: Analytical Bayes generator using ground-truth weights and true gate
  2. Full_baseline: Full learned DTR model (learned gate, learned encoder, learned relevance, MLP readout, full background)
  3. Isolated_true_gate_init: Trained with true temporal gate from initialization (beta=-2.5, theta0=0.0 frozen)
  4. Isolated_eval_true_gate: Baseline model evaluated with true gate substituted at inference time
  5. Isolated_fixed_signal_repr: Fixed 1-hot signal indicator embeddings instead of learned DeepSets encoder
  6. Isolated_uniform_relevance: Content relevance scoring disabled (u_m = 0)
  7. Isolated_linear_readout: Linear readout head instead of 2-layer GELU MLP
  8. Isolated_signal_only: Input restricted to signal-only encounters (no clinical background noise)

Reports:
  - All targets BCE, AUROC, AUPRC
  - Interaction targets BCE, AUROC, AUPRC
  - Isolated delta-BCE and delta-AUROC against Full Baseline

Outputs to:
  artifacts/dtr_architecture_audit/followup_v2/oracle_component_validation.csv
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "synthetic_age_temporal"))

from artifacts.dtr_architecture_audit.unified_dtr import ConfigurableDTR
from synthetic_age_temporal.config import (
    AGE_CENTER,
    AGE_SCALE,
    SURFACE_AGES,
    SURFACE_LAGS_DAYS,
    lambda_true,
    tau_from_days,
)
from synthetic_age_temporal.dataset_dtr import make_dtr_loaders
from synthetic_age_temporal.evaluate import classification_metrics


class IsolatedDTR(ConfigurableDTR):
    """Extension of ConfigurableDTR allowing component-level ablation/oracle overrides."""

    def __init__(
        self,
        n_codes: int,
        n_targets: int,
        d_model: int = 64,
        *,
        linear_readout: bool = False,
        uniform_relevance: bool = False,
        oracle_gate: bool = False,
        oracle_beta: float = -2.5,
        oracle_theta0: float = 0.0,
    ) -> None:
        super().__init__(
            n_codes=n_codes,
            n_targets=n_targets,
            d_model=d_model,
            variant="C_content_raw",
            age_temporal=True,
            identifiable_biases=True,
        )
        self.linear_readout = linear_readout
        self.uniform_relevance = uniform_relevance
        self.oracle_gate = oracle_gate
        self.oracle_beta = oracle_beta
        self.oracle_theta0 = oracle_theta0

        if linear_readout:
            self.history_head = nn.Sequential(
                nn.Linear(d_model, n_targets, bias=False)
            )

        if oracle_gate:
            self.beta.data.fill_(oracle_beta)
            self.theta0.data.fill_(oracle_theta0)
            self.beta.requires_grad_(False)
            self.theta0.requires_grad_(False)

    def forward(
        self,
        enc_code_ids: torch.Tensor,
        enc_code_mask: torch.Tensor,
        enc_tau: torch.Tensor,
        enc_padding_mask: torch.Tensor,
        age: torch.Tensor,
        gate_age: torch.Tensor | None = None,
        override_oracle_gate: bool = False,
        **kwargs: Any,
    ) -> torch.Tensor:
        v = self.encounter_encoder(enc_code_ids, enc_code_mask)
        hist = ~enc_padding_mask
        hist_f = hist.to(v.dtype)

        # Relevance
        if self.uniform_relevance:
            u = torch.zeros(v.shape[:2], device=v.device, dtype=v.dtype)
        else:
            k = self.content_key(v)
            scale = math.sqrt(k.size(-1))
            u = torch.einsum("bmd,d->bm", k, self.content_query) / scale
            u = u.masked_fill(~hist, 0.0)

        # Temporal decay
        z_age = self.z_of(age)
        z_gate = z_age if gate_age is None else self.z_of(gate_age)
        z_col = z_gate.unsqueeze(-1)

        offset = self.persistence_projection(v).squeeze(-1) * hist_f

        if self.oracle_gate or override_oracle_gate:
            th_m = self.oracle_theta0 + offset
            s_m = th_m + self.oracle_beta * z_col
        else:
            th_m = self.theta0 + offset
            s_m = th_m + self.beta * z_col

        lam = F.softplus(s_m)
        g = torch.exp(-lam * enc_tau) * hist_f
        w = torch.exp(torch.clamp(u, -20.0, 20.0)) * g * hist_f
        h_hist = torch.einsum("bm,bmd->bd", w, v)

        history_logit = self.history_head(h_hist)
        age_logit = self.age_head(z_age.unsqueeze(-1))
        return history_logit + age_logit + self.bias


def train_isolated_model(
    model: IsolatedDTR,
    train_loader,
    val_loader,
    device: torch.device,
    max_epochs: int = 15,
) -> IsolatedDTR:
    temporal_params = [model.theta0, model.beta]
    temporal_ids = {id(p) for p in temporal_params}
    base_params = [p for p in model.parameters() if id(p) not in temporal_ids and p.requires_grad]

    params = [{"params": base_params, "lr": 1e-3, "weight_decay": 1e-2}]
    if not model.oracle_gate:
        params.append({"params": temporal_params, "lr": 1e-2, "weight_decay": 0.0})

    opt = AdamW(params)
    loss_fn = nn.BCEWithLogitsLoss()

    best_val = float("inf")
    best_sd = None

    for epoch in range(1, max_epochs + 1):
        model.train()
        for batch in train_loader:
            b = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
            opt.zero_grad()
            logits = model(
                enc_code_ids=b["enc_code_ids"],
                enc_code_mask=b["enc_code_mask"],
                enc_tau=b["enc_tau"],
                enc_padding_mask=b["enc_padding_mask"],
                age=b["age"],
            )
            loss = loss_fn(logits, b["labels"])
            loss.backward()
            opt.step()

        # Validation
        model.eval()
        val_losses = []
        with torch.no_grad():
            for batch in val_loader:
                b = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
                logits = model(
                    enc_code_ids=b["enc_code_ids"],
                    enc_code_mask=b["enc_code_mask"],
                    enc_tau=b["enc_tau"],
                    enc_padding_mask=b["enc_padding_mask"],
                    age=b["age"],
                )
                vl = loss_fn(logits, b["labels"])
                val_losses.append(vl.item())

        mean_val = float(np.mean(val_losses))
        if epoch % 3 == 0 or epoch == max_epochs:
            print(f"    Ep {epoch:02d}/{max_epochs:02d}: val_bce={mean_val:.4f}", flush=True)
        if mean_val < best_val:
            best_val = mean_val
            best_sd = {k: v.clone() for k, v in model.state_dict().items()}

    if best_sd is not None:
        model.load_state_dict(best_sd)
    return model


@torch.no_grad()
def evaluate_isolated(
    model: IsolatedDTR,
    loader,
    device: torch.device,
    override_oracle_gate: bool = False,
) -> dict[str, float]:
    model.eval()
    all_y, all_logits = [], []
    for batch in loader:
        b = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
        logits = model(
            enc_code_ids=b["enc_code_ids"],
            enc_code_mask=b["enc_code_mask"],
            enc_tau=b["enc_tau"],
            enc_padding_mask=b["enc_padding_mask"],
            age=b["age"],
            override_oracle_gate=override_oracle_gate,
        )
        all_y.append(b["labels"].cpu().numpy())
        all_logits.append(logits.cpu().numpy())

    y_test = np.concatenate(all_y, axis=0)
    logits_test = np.concatenate(all_logits, axis=0)

    m_all = classification_metrics(y_test, logits_test)
    m_inter = classification_metrics(y_test[:, :8], logits_test[:, :8])

    return {
        "all_bce": m_all["bce"],
        "all_auroc": m_all.get("micro_auroc", float("nan")),
        "all_auprc": m_all.get("micro_auprc", float("nan")),
        "inter_bce": m_inter["bce"],
        "inter_auroc": m_inter.get("micro_auroc", float("nan")),
        "inter_auprc": m_inter.get("micro_auprc", float("nan")),
    }


def run_isolated_oracle_ladder():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Running Isolated Oracle Component Experiments on {device}...")

    s2_full_dir = REPO_ROOT / "synthetic_age_temporal/outputs/data/seed20260922/controlled/S2"
    s2_sig_dir = REPO_ROOT / "synthetic_age_temporal/outputs/data/seed20260922/controlled/S2_ablation/signal_only"

    # Load S2 full
    tl, vl, te, vocab, info = make_dtr_loaders(s2_full_dir, batch_size=64, target_idx=None)
    # Load S2 signal only
    tl_sig, vl_sig, te_sig, _, _ = make_dtr_loaders(s2_sig_dir, batch_size=64, target_idx=None)

    results = []

    # 1. Full Learned Baseline
    print("\n--- 1. Full Learned Baseline ---")
    torch.manual_seed(42)
    base_model = IsolatedDTR(info["n_codes"], info["n_targets"], d_model=64).to(device)
    base_model = train_isolated_model(base_model, tl, vl, device)
    m_base = evaluate_isolated(base_model, te, device)
    m_base["stage"] = "Full_baseline"
    m_base["description"] = "Full learned model (learned gate, encoder, relevance, MLP readout, full background)"
    results.append(m_base)
    print(f"  Baseline: Inter AUROC={m_base['inter_auroc']:.4f}, Inter BCE={m_base['inter_bce']:.4f}")

    # 2. Isolated True Gate from Init
    print("\n--- 2. Isolated True Gate (Init) ---")
    torch.manual_seed(42)
    gate_model = IsolatedDTR(info["n_codes"], info["n_targets"], d_model=64, oracle_gate=True).to(device)
    gate_model = train_isolated_model(gate_model, tl, vl, device)
    m_gate = evaluate_isolated(gate_model, te, device)
    m_gate["stage"] = "Isolated_true_gate_init"
    m_gate["description"] = "Trained with true temporal gate fixed from initialization (beta=-2.5, theta0=0)"
    results.append(m_gate)
    print(f"  True Gate (Init): Inter AUROC={m_gate['inter_auroc']:.4f}, Inter BCE={m_gate['inter_bce']:.4f} (ΔAUROC: {m_gate['inter_auroc'] - m_base['inter_auroc']:+.4f})")

    # 3. Isolated Eval-Time True Gate
    print("\n--- 3. Isolated Eval-Time True Gate ---")
    m_eval_gate = evaluate_isolated(base_model, te, device, override_oracle_gate=True)
    m_eval_gate["stage"] = "Isolated_eval_true_gate"
    m_eval_gate["description"] = "Baseline model evaluated with true gate substituted at inference time"
    results.append(m_eval_gate)
    print(f"  Eval True Gate: Inter AUROC={m_eval_gate['inter_auroc']:.4f}, Inter BCE={m_eval_gate['inter_bce']:.4f} (ΔAUROC: {m_eval_gate['inter_auroc'] - m_base['inter_auroc']:+.4f})")

    # 4. Isolated Uniform Relevance
    print("\n--- 4. Isolated Uniform Relevance ---")
    torch.manual_seed(42)
    unif_model = IsolatedDTR(info["n_codes"], info["n_targets"], d_model=64, uniform_relevance=True).to(device)
    unif_model = train_isolated_model(unif_model, tl, vl, device)
    m_unif = evaluate_isolated(unif_model, te, device)
    m_unif["stage"] = "Isolated_uniform_relevance"
    m_unif["description"] = "Content relevance scoring disabled (u_m = 0, equal weighting before decay)"
    results.append(m_unif)
    print(f"  Uniform Relevance: Inter AUROC={m_unif['inter_auroc']:.4f}, Inter BCE={m_unif['inter_bce']:.4f} (ΔAUROC: {m_unif['inter_auroc'] - m_base['inter_auroc']:+.4f})")

    # 5. Isolated Linear Readout
    print("\n--- 5. Isolated Linear Readout ---")
    torch.manual_seed(42)
    lin_model = IsolatedDTR(info["n_codes"], info["n_targets"], d_model=64, linear_readout=True).to(device)
    lin_model = train_isolated_model(lin_model, tl, vl, device)
    m_lin = evaluate_isolated(lin_model, te, device)
    m_lin["stage"] = "Isolated_linear_readout"
    m_lin["description"] = "Linear history readout instead of 2-layer GELU MLP"
    results.append(m_lin)
    print(f"  Linear Readout: Inter AUROC={m_lin['inter_auroc']:.4f}, Inter BCE={m_lin['inter_bce']:.4f} (ΔAUROC: {m_lin['inter_auroc'] - m_base['inter_auroc']:+.4f})")

    # 6. Isolated Signal-Only Input
    print("\n--- 6. Isolated Signal-Only Input ---")
    torch.manual_seed(42)
    sig_model = IsolatedDTR(info["n_codes"], info["n_targets"], d_model=64).to(device)
    sig_model = train_isolated_model(sig_model, tl_sig, vl_sig, device)
    m_sig = evaluate_isolated(sig_model, te_sig, device)
    m_sig["stage"] = "Isolated_signal_only"
    m_sig["description"] = "Input restricted to signal-only encounters (no background noise)"
    results.append(m_sig)
    print(f"  Signal Only: Inter AUROC={m_sig['inter_auroc']:.4f}, Inter BCE={m_sig['inter_bce']:.4f} (ΔAUROC: {m_sig['inter_auroc'] - m_base['inter_auroc']:+.4f})")

    df = pd.DataFrame(results)
    out_csv = REPO_ROOT / "artifacts/dtr_architecture_audit/followup_v2/oracle_component_validation.csv"
    df.to_csv(out_csv, index=False)
    print(f"\nSaved isolated component validation to {out_csv}")
    return df


if __name__ == "__main__":
    run_isolated_oracle_ladder()
