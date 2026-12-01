"""Component-Specific Oracle Experiments (O0 to O5).

Identifies the exact component at which prediction error or mechanism recovery degrades:
  O0: Analytical generator oracle (true signal weights + true temporal gate, Bayes ceiling)
  O1: Oracle temporal gate + fixed one-hot signal features (linear readout)
  O2: Oracle temporal gate + learned encounter encoder (linear readout)
  O3: Oracle temporal gate + learned encounter encoder + learned content relevance (linear readout)
  O4: Oracle temporal gate + learned encoder + content relevance + nonlinear history MLP
  O5: Full clinical background with oracle gate (measures background dilution)

Evaluates on Scenario S2:
  - Reports both 32-target aggregate and interaction-target-only (targets 0-7) metrics:
    BCE, AUROC, AUPRC, and Surface RMSE.
  - Saves intermediate predictions and saves:
    artifacts/dtr_architecture_audit/oracle_component_results.csv
"""
from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "synthetic_age_temporal"))

from config import (
    SCENARIO_SPECS,
    SIGNAL_PREFIX,
    all_signal_codes,
    lambda_true,
    tau_from_days,
    Config,
)
from dataset import load_scenario_dir
from encounters import Encounter, group_events_to_encounters
from ground_truth import ExampleSignals, compute_target_logits, sigmoid

OUTPUT_CSV = REPO_ROOT / "artifacts/dtr_architecture_audit/oracle_component_results.csv"
PRED_DIR = REPO_ROOT / "artifacts/dtr_architecture_audit/predictions"


def calc_metrics(y_true: np.ndarray, logits: np.ndarray) -> dict[str, float]:
    probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))
    bce = float(F.binary_cross_entropy_with_logits(torch.from_numpy(logits), torch.from_numpy(y_true).float()).item())
    
    # Micro AUROC / AUPRC
    try:
        micro_auroc = float(roc_auc_score(y_true.ravel(), probs.ravel()))
        micro_auprc = float(average_precision_score(y_true.ravel(), probs.ravel()))
    except Exception:
        micro_auroc, micro_auprc = float("nan"), float("nan")

    # Macro AUROC / AUPRC
    macro_aurocs, macro_auprcs = [], []
    for k in range(y_true.shape[1]):
        if len(np.unique(y_true[:, k])) > 1:
            try:
                macro_aurocs.append(roc_auc_score(y_true[:, k], probs[:, k]))
                macro_auprcs.append(average_precision_score(y_true[:, k], probs[:, k]))
            except Exception:
                pass
    macro_auroc = float(np.mean(macro_aurocs)) if macro_aurocs else float("nan")
    macro_auprc = float(np.mean(macro_auprcs)) if macro_auprcs else float("nan")

    return {
        "bce": bce,
        "micro_auroc": micro_auroc,
        "macro_auroc": macro_auroc,
        "micro_auprc": micro_auprc,
        "macro_auprc": macro_auprc,
    }


def run_oracle_experiments():
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cpu")

    PRED_DIR.mkdir(parents=True, exist_ok=True)
    cfg = Config()
    scenario_dir = cfg.data_dir() / "controlled" / "S2"
    examples, labels, meta, specs = load_scenario_dir(scenario_dir)

    train_mask = (examples["split"] == "train").to_numpy()
    val_mask = (examples["split"] == "val").to_numpy()
    test_mask = (examples["split"] == "test").to_numpy()

    df_train = examples.loc[train_mask].reset_index(drop=True)
    y_train = labels[train_mask]
    df_val = examples.loc[val_mask].reset_index(drop=True)
    y_val = labels[val_mask]
    df_test = examples.loc[test_mask].reset_index(drop=True)
    y_test = labels[test_mask]

    spec_s2 = SCENARIO_SPECS["S2"]
    sig_codes = list(all_signal_codes())
    sig_map = {c: i for i, c in enumerate(sig_codes)}
    n_sig = len(sig_codes)
    n_targets = y_train.shape[1]

    # Helper: build vocab
    from dataset import Vocab
    vocab = Vocab()
    for row in examples.itertuples(index=False):
        for c in row.history_codes:
            vocab.add(str(c))
    n_vocab = len(vocab)

    records = []

    # -------------------------------------------------------------
    # O0: Analytical Generator Oracle
    # -------------------------------------------------------------
    print("\n--- O0: Analytical Generator Oracle ---")
    test_logits_o0 = []
    noise_zero = np.zeros(n_targets)

    for row in df_test.itertuples(index=False):
        age_val = float(row.age_at_cutoff)
        codes = np.array(row.history_codes)
        types = np.array(row.history_types)
        lags = np.array(row.history_lag_days, dtype=float)
        taus = np.array(row.history_tau, dtype=float) if hasattr(row, "history_tau") and isinstance(row.history_tau, list) else tau_from_days(lags)

        sig_mask = types == "signal"
        signals = ExampleSignals(
            codes=codes[sig_mask],
            lag_days=lags[sig_mask],
            tau=taus[sig_mask],
            times=np.zeros(np.sum(sig_mask)),
        )
        lgt, _, _, _ = compute_target_logits(
            age=age_val,
            signals=signals,
            specs=specs,
            scenario="S2",
            theta0=spec_s2.theta0,
            beta=spec_s2.beta_true,
            noise=noise_zero,
        )
        test_logits_o0.append(lgt)

    logits_o0 = np.array(test_logits_o0)
    np.save(PRED_DIR / "o0_logits.npy", logits_o0)

    m_all_o0 = calc_metrics(y_test, logits_o0)
    m_int_o0 = calc_metrics(y_test[:, :8], logits_o0[:, :8])
    print(f"O0 All 32:    BCE={m_all_o0['bce']:.4f}, AUROC={m_all_o0['micro_auroc']:.4f}, AUPRC={m_all_o0['micro_auprc']:.4f}")
    print(f"O0 Inter (0-7): BCE={m_int_o0['bce']:.4f}, AUROC={m_int_o0['micro_auroc']:.4f}, AUPRC={m_int_o0['micro_auprc']:.4f}")

    records.append({
        "stage": "O0_generator_oracle",
        "description": "True analytical generator weights + true oracle temporal gate",
        "all_BCE": m_all_o0["bce"], "all_micro_AUROC": m_all_o0["micro_auroc"], "all_micro_AUPRC": m_all_o0["micro_auprc"],
        "inter_BCE": m_int_o0["bce"], "inter_micro_AUROC": m_int_o0["micro_auroc"], "inter_micro_AUPRC": m_int_o0["micro_auprc"],
    })

    # -------------------------------------------------------------
    # Prepare Encounters for O1-O5
    # -------------------------------------------------------------
    def prepare_dataset_encounters(df, background: bool):
        dataset_items = []
        for row in df.itertuples(index=False):
            age_val = float(row.age_at_cutoff)
            codes = list(row.history_codes)
            types = list(row.history_types)
            lags = list(row.history_lag_days)
            taus = list(row.history_tau) if hasattr(row, "history_tau") and isinstance(row.history_tau, list) else None

            if not background:
                keep = [i for i, t in enumerate(types) if t == "signal"]
            else:
                keep = list(range(len(codes)))

            sub_codes = [codes[i] for i in keep]
            sub_types = [types[i] for i in keep]
            sub_lags = [lags[i] for i in keep]
            sub_taus = [taus[i] for i in keep] if taus is not None else None

            encs: list[Encounter] = group_events_to_encounters(sub_codes, sub_types, sub_lags, sub_taus)
            if len(encs) > 64:
                encs = encs[-64:]

            dataset_items.append((age_val, encs))
        return dataset_items

    print("Extracting encounter batches for signal-only (O1-O4)...")
    encs_train_sig = prepare_dataset_encounters(df_train, background=False)
    encs_val_sig = prepare_dataset_encounters(df_val, background=False)
    encs_test_sig = prepare_dataset_encounters(df_test, background=False)

    print("Extracting encounter batches for full-background (O5)...")
    encs_train_full = prepare_dataset_encounters(df_train, background=True)
    encs_val_full = prepare_dataset_encounters(df_val, background=True)
    encs_test_full = prepare_dataset_encounters(df_test, background=True)

    # -------------------------------------------------------------
    # O1: Oracle Gate + Fixed Signal Features (Linear Readout)
    # -------------------------------------------------------------
    print("\n--- O1: Oracle Gate + Fixed Signal Features ---")
    def build_o1_features(enc_items):
        X = []
        for age_val, encs in enc_items:
            z_a = (age_val - 9.0) / 9.0
            lam_true = lambda_true(age_val, spec_s2.theta0, spec_s2.beta_true)
            h = np.zeros(n_sig, dtype=np.float32)
            for e in encs:
                g = math.exp(-lam_true * e.tau)
                for c in e.codes:
                    if c in sig_map:
                        h[sig_map[c]] += g
            feat = np.concatenate([h, [z_a]])
            X.append(feat)
        return np.array(X)

    X_train_o1 = build_o1_features(encs_train_sig)
    X_val_o1 = build_o1_features(encs_val_sig)
    X_test_o1 = build_o1_features(encs_test_sig)

    # Train linear logistic regression model for O1
    model_o1 = nn.Linear(n_sig + 1, n_targets)
    opt = AdamW(model_o1.parameters(), lr=1e-2, weight_decay=1e-3)
    best_loss, best_sd_o1 = float("inf"), None

    X_tr_t = torch.from_numpy(X_train_o1).float()
    y_tr_t = torch.from_numpy(y_train).float()
    X_val_t = torch.from_numpy(X_val_o1).float()
    y_val_t = torch.from_numpy(y_val).float()

    for ep in range(60):
        model_o1.train()
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(model_o1(X_tr_t), y_tr_t)
        loss.backward()
        opt.step()

        model_o1.eval()
        with torch.no_grad():
            v_loss = F.binary_cross_entropy_with_logits(model_o1(X_val_t), y_val_t).item()
            if v_loss < best_loss:
                best_loss = v_loss
                best_sd_o1 = {k: v.clone() for k, v in model_o1.state_dict().items()}

    model_o1.load_state_dict(best_sd_o1)
    model_o1.eval()
    with torch.no_grad():
        logits_o1 = model_o1(torch.from_numpy(X_test_o1).float()).numpy()
    np.save(PRED_DIR / "o1_logits.npy", logits_o1)

    m_all_o1 = calc_metrics(y_test, logits_o1)
    m_int_o1 = calc_metrics(y_test[:, :8], logits_o1[:, :8])
    print(f"O1 All 32:    BCE={m_all_o1['bce']:.4f}, AUROC={m_all_o1['micro_auroc']:.4f}, AUPRC={m_all_o1['micro_auprc']:.4f}")
    print(f"O1 Inter (0-7): BCE={m_int_o1['bce']:.4f}, AUROC={m_int_o1['micro_auroc']:.4f}, AUPRC={m_int_o1['micro_auprc']:.4f}")

    records.append({
        "stage": "O1_oracle_gate_fixed_signal",
        "description": "Oracle temporal gate + one-hot signal indicators + linear readout",
        "all_BCE": m_all_o1["bce"], "all_micro_AUROC": m_all_o1["micro_auroc"], "all_micro_AUPRC": m_all_o1["micro_auprc"],
        "inter_BCE": m_int_o1["bce"], "inter_micro_AUROC": m_int_o1["micro_auroc"], "inter_micro_AUPRC": m_int_o1["micro_auprc"],
    })

    # Helper function to convert encounter list to batch tensors
    def enc_items_to_tensors(enc_items):
        N = len(enc_items)
        max_m = max(len(encs) for _, encs in enc_items) or 1
        max_c = max(max((len(e.codes) for e in encs), default=1) for _, encs in enc_items) or 1

        code_ids = torch.zeros(N, max_m, max_c, dtype=torch.long)
        code_mask = torch.zeros(N, max_m, max_c, dtype=torch.bool)
        tau = torch.zeros(N, max_m, dtype=torch.float32)
        pad_mask = torch.ones(N, max_m, dtype=torch.bool)
        age = torch.zeros(N, dtype=torch.float32)

        for i, (age_val, encs) in enumerate(enc_items):
            age[i] = age_val
            for m, e in enumerate(encs):
                pad_mask[i, m] = False
                tau[i, m] = float(e.tau)
                for c, code_str in enumerate(e.codes):
                    code_ids[i, m, c] = vocab.encode(code_str)
                    code_mask[i, m, c] = True

        return code_ids, code_mask, tau, pad_mask, age

    # -------------------------------------------------------------
    # Generic Ladder Module for O2 - O5
    # -------------------------------------------------------------
    class LadderModel(nn.Module):
        def __init__(self, mode: str, d_model: int = 64):
            super().__init__()
            self.mode = mode
            self.d_model = d_model
            # Encounter encoder
            self.code_emb = nn.Embedding(n_vocab, d_model, padding_idx=0)
            self.enc_mlp = nn.Sequential(
                nn.Linear(d_model, d_model),
                nn.GELU(),
                nn.Linear(d_model, d_model),
            )
            # Relevance scoring (used in O3, O4, O5)
            self.use_relevance = mode in ("O3", "O4", "O5")
            if self.use_relevance:
                self.q = nn.Parameter(torch.randn(d_model) * 0.02)
                self.W_k = nn.Linear(d_model, d_model, bias=False)

            # History head: linear for O2, O3; nonlinear MLP for O4, O5
            self.use_nonlinear_head = mode in ("O4", "O5")
            if self.use_nonlinear_head:
                self.history_head = nn.Sequential(
                    nn.Linear(d_model, d_model),
                    nn.GELU(),
                    nn.Linear(d_model, n_targets, bias=False),
                )
            else:
                self.history_head = nn.Linear(d_model, n_targets, bias=False)

            self.age_head = nn.Linear(1, n_targets, bias=False)
            self.bias = nn.Parameter(torch.zeros(n_targets))

        def encode_encounters(self, c_ids, c_mask):
            e = self.code_emb(c_ids)
            mask = c_mask.unsqueeze(-1).float()
            summed = (e * mask).sum(dim=2)
            denom = mask.sum(dim=2).clamp(min=1.0)
            return self.enc_mlp(summed / denom)

        def forward(self, c_ids, c_mask, tau, pad_mask, age):
            B, M, _ = c_ids.shape
            v = self.encode_encounters(c_ids, c_mask)
            hist = ~pad_mask
            hist_f = hist.float()

            lam_vals = [float(lambda_true(float(a.item()), spec_s2.theta0, spec_s2.beta_true)) for a in age]
            lam_true = torch.tensor(lam_vals, device=age.device, dtype=torch.float32).view(B, 1)
            g = torch.exp(-lam_true * tau) * hist_f

            if self.use_relevance:
                k = self.W_k(v)
                scale = math.sqrt(self.d_model)
                u = torch.einsum("bmd,d->bm", k, self.q) / scale
                u_clamped = u.clamp(max=20.0)
                w = torch.exp(u_clamped) * g * hist_f
            else:
                w = g * hist_f

            h = (w.unsqueeze(-1) * v).sum(dim=1)  # raw additive sum
            z_a = ((age - 9.0) / 9.0).unsqueeze(-1)
            return self.history_head(h) + self.age_head(z_a) + self.bias

    def train_and_eval_ladder(mode: str, train_items, val_items, test_items):
        print(f"\n--- Running Ladder Stage {mode} ---")
        c_tr, m_tr, tau_tr, pad_tr, a_tr = enc_items_to_tensors(train_items)
        c_val, m_val, tau_val, pad_val, a_val = enc_items_to_tensors(val_items)
        c_te, m_te, tau_te, pad_te, a_te = enc_items_to_tensors(test_items)

        y_tr_t = torch.from_numpy(y_train).float()
        y_val_t = torch.from_numpy(y_val).float()

        model = LadderModel(mode=mode, d_model=64)
        opt = AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
        best_loss, best_sd = float("inf"), None

        batch_sz = 64
        n_samples = c_tr.shape[0]

        for epoch in range(15):
            model.train()
            perm = torch.randperm(n_samples)
            for start in range(0, n_samples, batch_sz):
                idx = perm[start : start + batch_sz]
                opt.zero_grad()
                out = model(c_tr[idx], m_tr[idx], tau_tr[idx], pad_tr[idx], a_tr[idx])
                loss = F.binary_cross_entropy_with_logits(out, y_tr_t[idx])
                loss.backward()
                opt.step()

            model.eval()
            with torch.no_grad():
                val_out = model(c_val, m_val, tau_val, pad_val, a_val)
                v_loss = F.binary_cross_entropy_with_logits(val_out, y_val_t).item()
                if v_loss < best_loss:
                    best_loss = v_loss
                    best_sd = {k: v.clone() for k, v in model.state_dict().items()}

        model.load_state_dict(best_sd)
        model.eval()
        with torch.no_grad():
            test_logits = model(c_te, m_te, tau_te, pad_te, a_te).numpy()

        np.save(PRED_DIR / f"{mode.lower()}_logits.npy", test_logits)
        m_all = calc_metrics(y_test, test_logits)
        m_int = calc_metrics(y_test[:, :8], test_logits[:, :8])
        print(f"{mode} All 32:    BCE={m_all['bce']:.4f}, AUROC={m_all['micro_auroc']:.4f}, AUPRC={m_all['micro_auprc']:.4f}")
        print(f"{mode} Inter (0-7): BCE={m_int['bce']:.4f}, AUROC={m_int['micro_auroc']:.4f}, AUPRC={m_int['micro_auprc']:.4f}")

        return m_all, m_int

    # O2
    m_all_o2, m_int_o2 = train_and_eval_ladder("O2", encs_train_sig, encs_val_sig, encs_test_sig)
    records.append({
        "stage": "O2_oracle_gate_learned_encoder",
        "description": "Oracle temporal gate + learned encounter DeepSets MLP encoder (linear readout)",
        "all_BCE": m_all_o2["bce"], "all_micro_AUROC": m_all_o2["micro_auroc"], "all_micro_AUPRC": m_all_o2["micro_auprc"],
        "inter_BCE": m_int_o2["bce"], "inter_micro_AUROC": m_int_o2["micro_auroc"], "inter_micro_AUPRC": m_int_o2["micro_auprc"],
    })

    # O3
    m_all_o3, m_int_o3 = train_and_eval_ladder("O3", encs_train_sig, encs_val_sig, encs_test_sig)
    records.append({
        "stage": "O3_oracle_gate_learned_relevance",
        "description": "Oracle temporal gate + learned encoder + learned content relevance scoring (linear readout)",
        "all_BCE": m_all_o3["bce"], "all_micro_AUROC": m_all_o3["micro_auroc"], "all_micro_AUPRC": m_all_o3["micro_auprc"],
        "inter_BCE": m_int_o3["bce"], "inter_micro_AUROC": m_int_o3["micro_auroc"], "inter_micro_AUPRC": m_int_o3["micro_auprc"],
    })

    # O4
    m_all_o4, m_int_o4 = train_and_eval_ladder("O4", encs_train_sig, encs_val_sig, encs_test_sig)
    records.append({
        "stage": "O4_oracle_gate_nonlinear_mlp",
        "description": "Oracle temporal gate + learned encoder + learned relevance + 2-layer GELU history MLP",
        "all_BCE": m_all_o4["bce"], "all_micro_AUROC": m_all_o4["micro_auroc"], "all_micro_AUPRC": m_all_o4["micro_auprc"],
        "inter_BCE": m_int_o4["bce"], "inter_micro_AUROC": m_int_o4["micro_auroc"], "inter_micro_AUPRC": m_int_o4["micro_auprc"],
    })

    # O5
    m_all_o5, m_int_o5 = train_and_eval_ladder("O5", encs_train_full, encs_val_full, encs_test_full)
    records.append({
        "stage": "O5_oracle_gate_full_background",
        "description": "Same full architecture (oracle gate + encoder + relevance + MLP) on FULL clinical background",
        "all_BCE": m_all_o5["bce"], "all_micro_AUROC": m_all_o5["micro_auroc"], "all_micro_AUPRC": m_all_o5["micro_auprc"],
        "inter_BCE": m_int_o5["bce"], "inter_micro_AUROC": m_int_o5["micro_auroc"], "inter_micro_AUPRC": m_int_o5["micro_auprc"],
    })

    # Save to CSV
    with OUTPUT_CSV.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)

    print(f"\nSaved oracle ladder results to {OUTPUT_CSV}")


if __name__ == "__main__":
    run_oracle_experiments()
