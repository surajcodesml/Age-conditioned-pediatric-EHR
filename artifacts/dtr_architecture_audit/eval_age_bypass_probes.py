"""Experiment 4.1: Developmental-Age Decoding Probes.

Trains linear probes on frozen representations from patient-disjoint train/test splits to predict age:
  Probe feature sets:
    - Feature A: Individual encounter representations (mean v_m)
    - Feature B: Aggregated clinical-content representation (sum exp(u_m) v_m without age gate)
    - Feature C: Content relevance scores u_m & persistence offsets r^T v_m
    - Feature D: Encounter count / history length M alone

  History conditions:
    1. Signal-only synthetic histories
    2. Background-only clinical histories
    3. Full signal + clinical background histories

Metrics:
  - Age MAE (years)
  - Age R^2
  - Age-band 4-class accuracy (<1, 1-5, 6-11, 12-17)

Saves results to:
  - artifacts/dtr_architecture_audit/age_bypass_results.csv
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "synthetic_age_temporal"))

from config import DEFAULT_RESULTS_DIR, Config
from dataset import load_scenario_dir
from encounters import Encounter, group_events_to_encounters
from artifacts.dtr_architecture_audit.unified_dtr import ConfigurableDTR, convert_legacy_checkpoint

OUTPUT_CSV = REPO_ROOT / "artifacts/dtr_architecture_audit/age_bypass_results.csv"

AGE_BANDS = [(0.0, 1.0), (1.0, 6.0), (6.0, 12.0), (12.0, 18.01)]


def get_age_band(age: float) -> int:
    for idx, (lo, hi) in enumerate(AGE_BANDS):
        if lo <= age < hi:
            return idx
    return len(AGE_BANDS) - 1


def extract_patient_features(
    examples: pd.DataFrame,
    vocab,
    model: ConfigurableDTR,
    history_mode: str,  # "signal_only", "background_only", "full"
    device: torch.device,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    model.eval()
    feat_A = []  # mean v_m
    feat_B = []  # un-aged aggregated content h_content
    feat_C = []  # summary of u and r^T v
    feat_D = []  # encounter count
    target_ages = []

    with torch.no_grad():
        for row in examples.itertuples(index=False):
            age_val = float(getattr(row, "age_at_cutoff", getattr(row, "age_years", getattr(row, "age", 9.0))))
            codes = list(row.history_codes)
            types = list(row.history_types)
            lags = list(row.history_lag_days)
            taus = list(row.history_tau) if hasattr(row, "history_tau") and isinstance(row.history_tau, list) else None

            # Filter according to history_mode
            if history_mode == "signal_only":
                keep = [i for i, t in enumerate(types) if t == "signal"]
            elif history_mode == "background_only":
                keep = [i for i, t in enumerate(types) if t != "signal"]
            else:
                keep = list(range(len(codes)))

            if not keep:
                # Fallback zero features
                feat_A.append(np.zeros(model.d_model))
                feat_B.append(np.zeros(model.d_model))
                feat_C.append(np.zeros(6))
                feat_D.append(np.array([0.0]))
                target_ages.append(age_val)
                continue

            sub_codes = [codes[i] for i in keep]
            sub_types = [types[i] for i in keep]
            sub_lags = [lags[i] for i in keep]
            sub_taus = [taus[i] for i in keep] if taus is not None else None

            encs: list[Encounter] = group_events_to_encounters(sub_codes, sub_types, sub_lags, sub_taus)
            if len(encs) > 64:
                encs = encs[-64:]

            M = len(encs)
            C_max = max(len(e.codes) for e in encs)
            enc_code_ids = torch.zeros(1, M, C_max, dtype=torch.long)
            enc_code_mask = torch.zeros(1, M, C_max, dtype=torch.bool)
            enc_tau = torch.zeros(1, M, dtype=torch.float32)
            enc_pad = torch.zeros(1, M, dtype=torch.bool)

            for m_idx, e in enumerate(encs):
                for c_idx, code_str in enumerate(e.codes):
                    enc_code_ids[0, m_idx, c_idx] = vocab.encode(code_str)
                    enc_code_mask[0, m_idx, c_idx] = True
                enc_tau[0, m_idx] = float(e.tau)

            enc_code_ids = enc_code_ids.to(device)
            enc_code_mask = enc_code_mask.to(device)
            dummy_age = torch.tensor([9.0], device=device)  # FIXED constant age so explicit age cannot leak!

            parts = model(
                enc_code_ids=enc_code_ids,
                enc_code_mask=enc_code_mask,
                enc_tau=enc_tau,
                enc_padding_mask=enc_pad,
                age=dummy_age,
                return_parts=True,
            )
            v = parts["v"].squeeze(0).cpu().numpy()  # [M, d]
            u = parts["u"].squeeze(0).cpu().numpy()  # [M]
            offset = parts["offset"].squeeze(0).cpu().numpy()  # [M]

            # Feature A: mean encounter representation
            mean_v = np.mean(v, axis=0)

            # Feature B: un-aged content aggregation (weights exp(u) without temporal gate g)
            u_clamped = np.minimum(u, 20.0)
            w_content = np.exp(u_clamped)[:, None]
            h_content = np.sum(w_content * v, axis=0) / (np.sum(w_content) + 1e-6)

            # Feature C: statistics of u and persistence offset
            stat_c = np.array([
                np.mean(u), np.std(u), np.max(u),
                np.mean(offset), np.std(offset), np.max(offset),
            ])

            # Feature D: history length
            stat_d = np.array([float(M)])

            feat_A.append(mean_v)
            feat_B.append(h_content)
            feat_C.append(stat_c)
            feat_D.append(stat_d)
            target_ages.append(age_val)

    features = {
        "A_mean_enc": np.array(feat_A),
        "B_content_agg": np.array(feat_B),
        "C_relevance_persist": np.array(feat_C),
        "D_history_length": np.array(feat_D),
    }
    return features, np.array(target_ages)


def run_age_bypass_experiment():
    device = torch.device("cpu")
    print("Loading scenario S2 dataset...")
    cfg = Config()
    scenario_dir = cfg.data_dir() / "controlled" / "S2"
    examples, labels, meta, specs = load_scenario_dir(scenario_dir)

    train_mask = examples["split"] == "train"
    test_mask = examples["split"] == "test"
    df_train = examples[train_mask].reset_index(drop=True)
    df_test = examples[test_mask].reset_index(drop=True)

    print(f"Cohort sizes: Train={len(df_train)}, Test={len(df_test)}")

    # Load Vocab
    from dataset import Vocab
    vocab = Vocab()
    for row in examples.itertuples(index=False):
        for c in row.history_codes:
            vocab.add(str(c))

    # Load trained model to get frozen representations
    ckpt_path = REPO_ROOT / "artifacts/dtr_atomic_followup/C00_current_dtr/s2/age_temporal/seed_0/checkpoint_best.pt"
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    legacy_sd = {k.replace("base.", ""): v for k, v in ckpt["state_dict"].items()}

    model = ConfigurableDTR(
        n_codes=len(vocab),
        n_targets=32,
        d_model=64,
        variant="C_content_raw",
        age_temporal=True,
        identifiable_biases=True,
    )
    converted_sd = convert_legacy_checkpoint(legacy_sd, model)
    model.load_state_dict(converted_sd)
    model.eval()

    modes = ["signal_only", "background_only", "full"]
    results_rows = []

    for mode in modes:
        print(f"\nExtracting features for history mode: {mode}...")
        train_feats, y_train = extract_patient_features(df_train, vocab, model, mode, device)
        test_feats, y_test = extract_patient_features(df_test, vocab, model, mode, device)

        y_test_bands = np.array([get_age_band(a) for a in y_test])

        for feat_name in ["A_mean_enc", "B_content_agg", "C_relevance_persist", "D_history_length"]:
            X_tr = train_feats[feat_name]
            X_te = test_feats[feat_name]

            # Fit linear Ridge probe
            probe = Ridge(alpha=1.0)
            probe.fit(X_tr, y_train)
            preds = probe.predict(X_te)

            mae = float(mean_absolute_error(y_test, preds))
            r2 = float(r2_score(y_test, preds))

            pred_bands = np.array([get_age_band(p) for p in preds])
            band_acc = float(np.mean(pred_bands == y_test_bands))

            row = {
                "history_condition": mode,
                "probe_feature": feat_name,
                "age_MAE_years": mae,
                "age_R2": r2,
                "age_band_accuracy": band_acc,
            }
            results_rows.append(row)
            print(f"  [{mode:15s} | {feat_name:20s}] -> MAE: {mae:.2f} yrs | R^2: {r2:.4f} | Band Acc: {band_acc*100:.1f}%")

    with OUTPUT_CSV.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results_rows[0].keys()))
        writer.writeheader()
        writer.writerows(results_rows)

    print(f"\nSaved age bypass probe results to {OUTPUT_CSV}")


if __name__ == "__main__":
    run_age_bypass_experiment()
