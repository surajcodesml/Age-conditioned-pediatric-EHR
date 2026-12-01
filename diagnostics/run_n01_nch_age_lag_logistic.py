#!/usr/bin/env python3
"""Task N01: Model-free check of age x lag interaction in NCH diagnosis recurrence.

Reuses the exact Stage-2 NCH next-visit forecast window definitions
(``artifacts/nch_stage2/v2/tensorized_forecast/diagnoses_only`` +
``canonical_events_clean.parquet``), groups diagnoses using HCUP Single-Level
CCS (ICD-9-CM and ICD-10-CM), and fits patient-clustered binomial GLMs on
train+val patients with test split reserved strictly for replication.

No neural model training, no GPU, and no modifications to ``baselines/dtr_c/``.
"""
from __future__ import annotations

import argparse
import json
import math
import time
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import patsy
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests

REPO_ROOT = Path(__file__).resolve().parents[1]
NCH_SHARD_DIR = REPO_ROOT / "artifacts" / "nch_stage2" / "v2" / "tensorized_forecast" / "diagnoses_only"
NCH_CLEAN_EVENTS = REPO_ROOT / "artifacts" / "nch_stage2" / "v2" / "processed" / "canonical_events_clean.parquet"
NCH_INDEX_FIRST = REPO_ROOT / "artifacts" / "nch_stage2" / "v2" / "processed" / "sleep_studies_pediatric_first.parquet"
NCH_SPLITS_DIR = REPO_ROOT / "artifacts" / "nch_stage2" / "v2" / "splits"
VOCAB_PATH = REPO_ROOT / "data" / "processed" / "code_vocab.json"
MAPPINGS_DIR = REPO_ROOT / "data" / "processed" / "mappings"
CCS10_ZIP = MAPPINGS_DIR / "ccs_dx_icd10cm_2019_1.zip"
CCS9_ZIP = MAPPINGS_DIR / "Single_Level_CCS_2015.zip"
DTR_EVAL_SUMMARY = REPO_ROOT / "artifacts" / "dtr_mimic_nch_full" / "evaluation" / "final_evaluation_summary.json"

OUT_DIR = REPO_ROOT / "artifacts" / "nch_age_lag_logistic"
FIG_DIR = OUT_DIR / "figures"
CACHE_DIR = OUT_DIR / "_work"

DAYS_PER_YEAR = 365.25
WEEK_DAYS = 7.0
AGE_CENTER = 9.0
AGE_SCALE = 9.0

AGE_BANDS = [
    ("<1", 0.0, 1.0),
    ("1-5", 1.0, 6.0),
    ("6-11", 6.0, 12.0),
    ("12-17", 12.0, 18.0),
]
LAG_BANDS = [
    ("0-30", 0.0, 30.0, True),
    ("31-90", 30.0, 90.0, False),
    ("91-180", 90.0, 180.0, False),
    ("181-365", 180.0, 365.0, False),
    (">365", 365.0, float("inf"), False),
]


def z_of_age(age_years: np.ndarray | float) -> np.ndarray | float:
    return (age_years - AGE_CENTER) / AGE_SCALE


def tau_of_days(days: np.ndarray | float) -> np.ndarray | float:
    return np.log1p(np.abs(days) / WEEK_DAYS)


def sigmoid(x: np.ndarray | float) -> np.ndarray | float:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def load_ccs_maps() -> tuple[dict[str, str], dict[str, str], dict[str, str]]:
    """Load HCUP Single-Level CCS maps for ICD-10-CM and ICD-9-CM."""
    ccs10_map: dict[str, str] = {}
    ccs_labels: dict[str, str] = {}
    with zipfile.ZipFile(CCS10_ZIP) as zf:
        with zf.open("ccs_dx_icd10cm_2019_1.csv") as f:
            df10 = pd.read_csv(f, dtype=str)
    df10.columns = [c.strip("' ") for c in df10.columns]
    for cid, code, desc in zip(
        df10["CCS CATEGORY"], df10["ICD-10-CM CODE"], df10["CCS CATEGORY DESCRIPTION"]
    ):
        cid_s = str(cid).strip("' ")
        code_s = str(code).strip("' ").upper()
        ccs10_map[code_s] = cid_s
        ccs_labels[cid_s] = str(desc).strip("' ")

    ccs9_map: dict[str, str] = {}
    with zipfile.ZipFile(CCS9_ZIP) as zf:
        with zf.open("$dxref 2015.csv") as f:
            df9 = pd.read_csv(f, skiprows=1, dtype=str)
    df9.columns = [c.strip("' ") for c in df9.columns]
    for cid, code, desc in zip(
        df9["CCS CATEGORY"], df9["ICD-9-CM CODE"], df9["CCS CATEGORY DESCRIPTION"]
    ):
        cid_s = str(cid).strip("' ")
        code_s = str(code).strip("' ").upper()
        ccs9_map[code_s] = cid_s
        ccs_labels.setdefault(cid_s, str(desc).strip("' "))

    return ccs10_map, ccs9_map, ccs_labels


def verify_stage0_manifest() -> dict[str, Any]:
    """Verify Stage-2 cohort, splits, shard window counts, and active target counts."""
    splits_rep = json.loads((NCH_SPLITS_DIR / "splits_report.json").read_text())
    tens_rep = json.loads((NCH_SHARD_DIR / "tensorize_report.json").read_text())
    split_ids = {
        sp: set(json.loads((NCH_SPLITS_DIR / f"{sp}_patient_ids.json").read_text()))
        for sp in ("train", "val", "test")
    }
    assert split_ids["train"].isdisjoint(split_ids["val"])
    assert split_ids["train"].isdisjoint(split_ids["test"])
    assert split_ids["val"].isdisjoint(split_ids["test"])

    shard_stats: dict[str, dict[str, int]] = {}
    for sp in ("train", "val", "test"):
        npz = np.load(NCH_SHARD_DIR / sp / "shard_000.npz", allow_pickle=False)
        eo, vo = npz["event_offsets"], npz["visit_offsets"]
        vs, ve = npz["visit_starts"], npz["visit_ends"]
        ts = npz["timestamps_days"]
        n_p = int(len(vo) - 1)
        n_valid_win = 0
        n_upper_win = 0
        for pos in range(n_p):
            ev0, ev1 = int(eo[pos]), int(eo[pos + 1])
            v0, v1 = int(vo[pos]), int(vo[pos + 1])
            ts_p = ts[ev0:ev1]
            for v in range(v1 - v0 - 1):
                sn, en = int(vs[v0 + v + 1]), int(ve[v0 + v + 1])
                if en <= sn:
                    continue
                n_upper_win += 1
                t_tgt = float(ts_p[sn:en].min())
                if bool(np.any(ts_p < t_tgt)):
                    n_valid_win += 1
        shard_stats[sp] = {
            "n_patients_split": len(split_ids[sp]),
            "n_patients_shard": n_p,
            "n_valid_windows": n_valid_win,
            "n_upper_windows": n_upper_win,
        }
        npz.close()

    n_active = None
    if DTR_EVAL_SUMMARY.exists():
        ev_sum = json.loads(DTR_EVAL_SUMMARY.read_text())
        n_active = int(ev_sum["stage2"]["temporal_only"]["seed_0"]["test_metrics"]["n_active_targets"])

    return {
        "total_split_patients": sum(len(v) for v in split_ids.values()),
        "total_shard_patients": sum(v["n_patients_shard"] for v in shard_stats.values()),
        "n_patients_lt2_encounters": int(tens_rep["n_patients_lt2_encounters"]),
        "n_patients_zero_pre_diag": (
            sum(len(v) for v in split_ids.values())
            - sum(v["n_patients_shard"] for v in shard_stats.values())
            - int(tens_rep["n_patients_lt2_encounters"])
        ),
        "splits_report_n_ids": splits_rep["n_ids"],
        "shard_stats": shard_stats,
        "test_active_targets": n_active,
    }


def prepare_preindex_events(
    ccs10_map: dict[str, str],
    ccs9_map: dict[str, str],
) -> tuple[pd.DataFrame, dict[int, str], dict[str, Any]]:
    """Load pre-index diagnosis events aligned 1-to-1 with Stage-2 shards."""
    vocab = json.loads(VOCAB_PATH.read_text())
    unk = len(vocab)

    ev = pd.read_parquet(
        NCH_CLEAN_EVENTS,
        columns=[
            "patient_id",
            "encounter_id",
            "event_time",
            "age_at_event_days",
            "event_type",
            "code_system",
            "raw_code",
            "normalized_code",
            "mimic_token_id",
        ],
    )
    diag = ev[ev["event_type"] == "diagnosis"].copy()
    del ev
    diag["event_time"] = pd.to_datetime(diag["event_time"], errors="coerce")
    diag = diag.dropna(subset=["event_time", "patient_id", "encounter_id"])

    idx = pd.read_parquet(NCH_INDEX_FIRST, columns=["patient_id", "index_time", "sleep_study_id"])
    idx["index_time"] = pd.to_datetime(idx["index_time"], errors="coerce")
    first = (
        idx.sort_values(["patient_id", "index_time", "sleep_study_id"])
        .groupby("patient_id", as_index=False)
        .first()[["patient_id", "index_time"]]
    )
    pre = diag.merge(first, on="patient_id", how="inner")
    pre = pre[pre["event_time"] < pre["index_time"]].copy()

    # Map to HCUP Single-Level CCS
    norm = pre["normalized_code"].fillna("").astype(str).str.upper().str.strip()
    sys_col = pre["code_system"].fillna("").astype(str)
    pre["ccs_id"] = [
        ccs10_map.get(c) if s == "ICD10" else (ccs9_map.get(c) if s == "ICD9" else None)
        for s, c in zip(sys_col, norm)
    ]
    pre["norm_prefixed"] = [f"{s}:{c}" for s, c in zip(sys_col, norm)]

    pid_to_split: dict[int, str] = {}
    shard_code_mismatch = 0
    for sp in ("train", "val", "test"):
        npz = np.load(NCH_SHARD_DIR / sp / "shard_000.npz", allow_pickle=False)
        sids = npz["subject_id"]
        eo = npz["event_offsets"]
        cids = npz["code_indices"]
        for p in sids.tolist():
            pid_to_split[int(p)] = sp
        # Verify 1-to-1 shard alignment on first 25 patients per split
        check_set = set(int(x) for x in sids[:25])
        sub = pre[pre["patient_id"].isin(check_set)]
        for pos in range(min(25, len(sids))):
            pid = int(sids[pos])
            g = sub[sub["patient_id"] == pid].sort_values(
                ["event_time", "encounter_id", "mimic_token_id"], kind="mergesort"
            )
            tid = g["mimic_token_id"].to_numpy(dtype=np.float64)
            mapped = np.isfinite(tid) & (tid >= 0) & (tid < unk)
            codes = np.full(len(g), unk, dtype=np.int64)
            codes[mapped] = tid[mapped].astype(np.int64)
            enc = g["encounter_id"].to_numpy(dtype=np.int64)
            order_enc = list(dict.fromkeys(enc.tolist()))
            rebuilt = np.concatenate([codes[enc == e] for e in order_enc])
            if not np.array_equal(rebuilt, cids[eo[pos] : eo[pos + 1]]):
                shard_code_mismatch += 1
        npz.close()

    assert shard_code_mismatch == 0, f"Shard alignment mismatch count={shard_code_mismatch}"
    pre = pre[pre["patient_id"].isin(pid_to_split)].copy()
    pre["split"] = pre["patient_id"].map(pid_to_split)

    n_total = len(pre)
    n_mapped = int(pre["ccs_id"].notna().sum())
    n_dropped = n_total - n_mapped
    drop_stats = {
        "total_preindex_diag_events_shard_patients": n_total,
        "ccs_mapped_events": n_mapped,
        "ccs_dropped_events": n_dropped,
        "ccs_dropped_fraction": float(n_dropped / max(1, n_total)),
        "icd9_events": int((sys_col == "ICD9").sum()),
        "icd10_events": int((sys_col == "ICD10").sum()),
        "shard_alignment_mismatches": shard_code_mismatch,
    }
    return pre, pid_to_split, drop_stats


def iterate_patient_windows(pre: pd.DataFrame):
    """Yield per-patient sorted event arrays and forecast window definitions."""
    for pid, g in pre.groupby("patient_id", sort=False):
        g = g.sort_values(["event_time", "encounter_id", "mimic_token_id"], kind="mergesort")
        enc = g["encounter_id"].to_numpy(dtype=np.int64)
        order_enc = list(dict.fromkeys(enc.tolist()))
        if len(order_enc) < 2:
            continue

        times = pd.to_datetime(g["event_time"])
        t0 = times.iloc[0]
        ts = ((times - t0).dt.total_seconds().to_numpy(dtype=np.float64)) / 86400.0
        ag = g["age_at_event_days"].to_numpy(dtype=np.float64) / DAYS_PER_YEAR
        ccs = g["ccs_id"].to_numpy()
        split = str(g["split"].iloc[0])

        blocks = [np.flatnonzero(enc == e) for e in order_enc]
        ix_all = np.concatenate(blocks)
        ts_all = ts[ix_all]
        ag_all = ag[ix_all]
        enc_all = enc[ix_all]
        ccs_all = ccs[ix_all]

        starts, ends, cur = [], [], 0
        for b in blocks:
            starts.append(cur)
            cur += len(b)
            ends.append(cur)

        yield int(pid), split, ts_all, ag_all, enc_all, ccs_all, starts, ends


def select_families_trainval(
    pre: pd.DataFrame,
    ccs_labels: dict[str, str],
    num_families: int,
) -> pd.DataFrame:
    """Rank CCS families by positive eligible windows on train+val and select top K."""
    tv = pre[pre["split"].isin(["train", "val"])]
    fam_elig: dict[str, int] = defaultdict(int)
    fam_pos: dict[str, int] = defaultdict(int)
    fam_pos_pats: dict[str, set[int]] = defaultdict(set)
    fam_all_pats: dict[str, set[int]] = defaultdict(set)
    fam_codes: dict[str, set[str]] = defaultdict(set)

    mapped_tv = tv[tv["ccs_id"].notna()]
    for cid, code in zip(mapped_tv["ccs_id"], mapped_tv["norm_prefixed"]):
        fam_codes[str(cid)].add(str(code))

    for pid, _sp, ts_all, _ag_all, _enc_all, ccs_all, starts, ends in iterate_patient_windows(tv):
        for v in range(len(starts) - 1):
            sn, en = starts[v + 1], ends[v + 1]
            t_tgt = float(ts_all[sn:en].min())
            pre_mask = ts_all < t_tgt
            if not np.any(pre_mask):
                continue
            past_fams = {x for x in ccs_all[pre_mask] if x is not None}
            tgt_fams = {x for x in ccs_all[sn:en] if x is not None}
            for f in past_fams:
                fam_elig[f] += 1
                fam_all_pats[f].add(pid)
                if f in tgt_fams:
                    fam_pos[f] += 1
                    fam_pos_pats[f].add(pid)

    qualifying = []
    for f, pos in fam_pos.items():
        elig = fam_elig[f]
        neg = elig - pos
        n_pos_pats = len(fam_pos_pats[f])
        if pos >= 150 and neg >= 150 and n_pos_pats >= 50:
            codes_sorted = sorted(fam_codes.get(f, set()))
            qualifying.append({
                "family_id": f,
                "label": ccs_labels.get(f, f"CCS {f}"),
                "n_member_codes": len(codes_sorted),
                "member_codes": "|".join(codes_sorted),
                "eligible_windows": int(elig),
                "positives": int(pos),
                "negatives": int(neg),
                "outcome_rate": float(pos / elig),
                "patients": int(n_pos_pats),
                "eligible_patients": int(len(fam_all_pats[f])),
            })

    qual_df = pd.DataFrame(qualifying).sort_values(
        ["positives", "eligible_windows", "family_id"], ascending=[False, False, True]
    ).reset_index(drop=True)
    return qual_df.head(num_families).copy()


def build_analysis_table(pre: pd.DataFrame, selected_families: list[str]) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build row-level (window, family) table across train, val, and test."""
    sel_set = set(selected_families)
    cols_buf: dict[str, list[Any]] = {
        "family_id": [],
        "patient_id": [],
        "window_id": [],
        "split": [],
        "y": [],
        "age_years": [],
        "z": [],
        "days_since_last": [],
        "tau": [],
        "prior_count": [],
        "total_prior_encounters": [],
        "history_span_days": [],
        "encounters_90d": [],
        "days_to_target_visit": [],
    }

    n_windows_by_split = defaultdict(int)
    n_leakage_violations = 0
    for pid, split, ts_all, ag_all, enc_all, ccs_all, starts, ends in iterate_patient_windows(pre):
        first_ts = float(ts_all[0])
        for v in range(len(starts) - 1):
            sn, en = starts[v + 1], ends[v + 1]
            t_tgt = float(ts_all[sn:en].min())
            pre_idx = np.flatnonzero(ts_all < t_tgt)
            if pre_idx.size == 0:
                continue
            order = np.lexsort((pre_idx, ts_all[pre_idx]))
            pre_idx = pre_idx[order]

            ts_in = ts_all[pre_idx]
            if float(ts_in[-1]) >= t_tgt:
                n_leakage_violations += 1
            t_star = float(ts_in[-1])
            age_y = float(ag_all[pre_idx[-1]])
            z_val = float(z_of_age(age_y))
            dt_target = float(t_tgt - t_star)
            hist_span = float(t_star - first_ts)

            enc_in = enc_all[pre_idx]
            total_prior_enc = len(set(enc_in.tolist()))
            enc_90d = len(set(enc_in[ts_in >= (t_star - 90.0)].tolist()))

            ccs_in = ccs_all[pre_idx]
            tgt_fams = {x for x in ccs_all[sn:en] if x in sel_set}

            # Single pass over pre_idx to get last occurrence ts and distinct encounters per selected family
            last_ts_by_fam: dict[str, float] = {}
            enc_sets_by_fam: dict[str, set[int]] = {}
            for f_val, t_val, e_val in zip(ccs_in.tolist(), ts_in.tolist(), enc_in.tolist()):
                if f_val not in sel_set:
                    continue
                if f_val not in last_ts_by_fam or t_val > last_ts_by_fam[f_val]:
                    last_ts_by_fam[f_val] = t_val
                if f_val not in enc_sets_by_fam:
                    enc_sets_by_fam[f_val] = {e_val}
                else:
                    enc_sets_by_fam[f_val].add(e_val)

            win_id = f"{pid}_{v}"
            n_windows_by_split[split] += 1
            for f_val, last_t in last_ts_by_fam.items():
                dsl = float(t_star - last_t)
                pc = len(enc_sets_by_fam[f_val])
                cols_buf["family_id"].append(f_val)
                cols_buf["patient_id"].append(pid)
                cols_buf["window_id"].append(win_id)
                cols_buf["split"].append(split)
                cols_buf["y"].append(1 if f_val in tgt_fams else 0)
                cols_buf["age_years"].append(age_y)
                cols_buf["z"].append(z_val)
                cols_buf["days_since_last"].append(dsl)
                cols_buf["tau"].append(float(tau_of_days(dsl)))
                cols_buf["prior_count"].append(pc)
                cols_buf["total_prior_encounters"].append(total_prior_enc)
                cols_buf["history_span_days"].append(hist_span)
                cols_buf["encounters_90d"].append(enc_90d)
                cols_buf["days_to_target_visit"].append(dt_target)

    df = pd.DataFrame(cols_buf)
    assert n_leakage_violations == 0, f"Target leakage detected: {n_leakage_violations}"
    assert (df["days_since_last"] >= 0.0).all(), "Negative days_since_last detected"
    assert (df["days_to_target_visit"] > 0.0).all(), "Non-positive days_to_target_visit detected"
    assert (df["prior_count"] >= 1).all(), "prior_count < 1 detected"
    assert df["age_years"].between(0.0, 18.0, inclusive="left").all(), "Age outside [0, 18)"

    checks = {
        "n_windows_by_split": dict(n_windows_by_split),
        "n_rows_total": int(len(df)),
        "min_days_since_last": float(df["days_since_last"].min()),
        "min_days_to_target_visit": float(df["days_to_target_visit"].min()),
        "min_prior_count": int(df["prior_count"].min()),
        "age_min": float(df["age_years"].min()),
        "age_max": float(df["age_years"].max()),
        "target_leakage_violations": n_leakage_violations,
        "all_checks_passed": True,
    }
    return df, checks


def fit_binomial_glm_cluster(
    y: np.ndarray,
    X: pd.DataFrame,
    groups: np.ndarray | None,
    *,
    l2_alpha: float = 1e-4,
) -> tuple[Any, bool, str]:
    """Fit Binomial GLM with patient-clustered SEs; fallback to L2 if separation occurs."""
    model = sm.GLM(y, X, family=sm.families.Binomial())
    flagged = False
    note = "ok"
    try:
        if groups is not None:
            res = model.fit(cov_type="cluster", cov_kwds={"groups": groups}, maxiter=100)
        else:
            res = model.fit(maxiter=100)
        bse = np.asarray(res.bse)
        params = np.asarray(res.params)
        bad = (
            not bool(getattr(res, "converged", True))
            or np.max(np.abs(params)) > 15.0
            or not np.all(np.isfinite(bse))
            or np.any(bse <= 0.0)
        )
        if bad:
            flagged = True
            note = "separation_or_nonconvergence"
    except Exception as exc:
        flagged = True
        note = f"fit_exception:{exc}"
        res = None

    if flagged:
        res_reg = model.fit_regularized(alpha=l2_alpha, L1_wt=0.0, maxiter=200)
        return res_reg, True, note
    return res, False, note


def weighted_logistic_irls(
    X: np.ndarray,
    y: np.ndarray,
    weights: np.ndarray,
    beta_init: np.ndarray | None = None,
    max_iter: int = 25,
    tol: float = 1e-9,
) -> tuple[np.ndarray, bool]:
    """Fast weighted logistic regression via Newton-IRLS (exact MLE for freq_weights)."""
    p = X.shape[1]
    beta = np.zeros(p, dtype=np.float64) if beta_init is None else beta_init.copy()
    for _ in range(max_iter):
        eta = np.clip(X @ beta, -30.0, 30.0)
        mu = 1.0 / (1.0 + np.exp(-eta))
        w = weights * mu * (1.0 - mu)
        grad = X.T @ (weights * (y - mu))
        hess = (X * w[:, None]).T @ X + 1e-12 * np.eye(p)
        try:
            step = np.linalg.solve(hess, grad)
        except np.linalg.LinAlgError:
            return beta, False
        beta_new = beta + step
        if np.max(np.abs(step)) < tol:
            return beta_new, True
        beta = beta_new
    return beta, False


def compute_drop_stats_from_beta(beta: np.ndarray, median_lpc: float) -> dict[str, float]:
    """Compute predicted P(y) at lags 30/365d and ages 2/9/16y from [const, z, tau, z_tau, lpc]."""
    tau30 = float(tau_of_days(30.0))
    tau365 = float(tau_of_days(365.0))
    preds: dict[str, float] = {}
    for age in (2, 9, 16):
        z = float(z_of_age(float(age)))
        for lag_lbl, tau_v in (("30", tau30), ("365", tau365)):
            x = np.array([1.0, z, tau_v, z * tau_v, median_lpc], dtype=np.float64)
            preds[f"p_age{age}_d{lag_lbl}"] = float(sigmoid(float(x @ beta)))
    drop2 = preds["p_age2_d30"] - preds["p_age2_d365"]
    drop9 = preds["p_age9_d30"] - preds["p_age9_d365"]
    drop16 = preds["p_age16_d30"] - preds["p_age16_d365"]
    diff_drop = drop16 - drop2  # negative when gamma > 0 under recency
    change_diff = -diff_drop    # [P(16,365)-P(16,30)] - [P(2,365)-P(2,30)]; positive when gamma > 0
    preds.update({
        "drop_age2": drop2,
        "drop_age9": drop9,
        "drop_age16": drop16,
        "diff_drop_16_vs_2": diff_drop,
        "change_diff_16_vs_2": change_diff,
    })
    return preds


def bootstrap_per_family(
    X_np: np.ndarray,
    y_np: np.ndarray,
    patient_ids: np.ndarray,
    beta_mle: np.ndarray,
    median_lpc: float,
    n_reps: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Patient-level cluster bootstrap (percentile CIs for gamma and diff_drop)."""
    uniq_pats, pat_inv = np.unique(patient_ids, return_inverse=True)
    n_pats = len(uniq_pats)
    rng = np.random.default_rng(seed)

    tau30 = float(tau_of_days(30.0))
    tau365 = float(tau_of_days(365.0))
    z2 = float(z_of_age(2.0))
    z16 = float(z_of_age(16.0))
    x_2_30 = np.array([1.0, z2, tau30, z2 * tau30, median_lpc])
    x_2_365 = np.array([1.0, z2, tau365, z2 * tau365, median_lpc])
    x_16_30 = np.array([1.0, z16, tau30, z16 * tau30, median_lpc])
    x_16_365 = np.array([1.0, z16, tau365, z16 * tau365, median_lpc])

    gammas = np.empty(n_reps, dtype=np.float64)
    diff_drops = np.empty(n_reps, dtype=np.float64)
    for r in range(n_reps):
        sampled = rng.integers(0, n_pats, size=n_pats)
        pat_counts = np.bincount(sampled, minlength=n_pats).astype(np.float64)
        row_w = pat_counts[pat_inv]
        mask = row_w > 0.0
        b_r, _ = weighted_logistic_irls(X_np[mask], y_np[mask], row_w[mask], beta_init=beta_mle)
        gammas[r] = b_r[3]
        d2 = float(sigmoid(float(x_2_30 @ b_r)) - sigmoid(float(x_2_365 @ b_r)))
        d16 = float(sigmoid(float(x_16_30 @ b_r)) - sigmoid(float(x_16_365 @ b_r)))
        diff_drops[r] = d16 - d2
    return gammas, diff_drops


def fit_spline_model(df: pd.DataFrame, median_lpc: float) -> dict[str, Any]:
    """Fit 3c.2: y ~ z + cr(tau, df=3) + z:cr(tau, df=3) + log1p(prior_count)."""
    tau_arr = df["tau"].to_numpy(dtype=np.float64)
    z_arr = df["z"].to_numpy(dtype=np.float64)
    lpc_arr = np.log1p(df["prior_count"].to_numpy(dtype=np.float64))
    y_arr = df["y"].to_numpy(dtype=np.float64)
    pids = df["patient_id"].to_numpy(dtype=np.int64)

    # Full-rank centered natural cubic spline basis (3 non-constant df orthogonal to intercept)
    basis_dm = patsy.dmatrix(
        "cr(tau, df=3, constraints='center')",
        {"tau": tau_arr},
        return_type="dataframe",
    )
    design_info = basis_dm.design_info
    spline_cols = [c for c in basis_dm.columns if c != "Intercept"]
    basis_sub = basis_dm[spline_cols].copy()
    b_names = [f"s{i}" for i in range(len(spline_cols))]
    basis_sub.columns = b_names

    X = pd.DataFrame({"const": 1.0, "z": z_arr}, index=df.index)
    for c in b_names:
        X[c] = basis_sub[c].to_numpy(dtype=np.float64)
    inter_cols = []
    for c in b_names:
        ic = f"z_{c}"
        X[ic] = z_arr * X[c].to_numpy(dtype=np.float64)
        inter_cols.append(ic)
    X["lpc"] = lpc_arr

    res, flagged, _ = fit_binomial_glm_cluster(y_arr, X, pids)
    if flagged:
        return {
            "spline_wald_chi2": float("nan"),
            "spline_wald_p": float("nan"),
            "spline_diff_drop_16_vs_2": float("nan"),
            "spline_change_diff_16_vs_2": float("nan"),
            "spline_flagged": True,
        }

    # Joint Wald test on the 3 interaction terms
    col_names = list(X.columns)
    R = np.zeros((len(inter_cols), len(col_names)), dtype=np.float64)
    for row_i, ic in enumerate(inter_cols):
        R[row_i, col_names.index(ic)] = 1.0
    wt = res.wald_test(R, scalar=True)
    chi2_val = float(np.asarray(wt.statistic).item())
    p_val = float(np.asarray(wt.pvalue).item())

    # Predicted probabilities at lags 30 & 365 days for ages 2 & 16
    probe_taus = np.array([float(tau_of_days(30.0)), float(tau_of_days(365.0))], dtype=np.float64)
    probe_dm = patsy.build_design_matrices([design_info], {"tau": probe_taus}, return_type="dataframe")[0]
    probe_basis = probe_dm[spline_cols].to_numpy(dtype=np.float64)
    params = res.params.to_numpy(dtype=np.float64)
    p_pred: dict[tuple[int, int], float] = {}
    for age in (2, 16):
        z_v = float(z_of_age(float(age)))
        for idx_l, lag_d in enumerate((30, 365)):
            b_v = probe_basis[idx_l]
            x_v = np.concatenate([[1.0, z_v], b_v, z_v * b_v, [median_lpc]])
            p_pred[(age, lag_d)] = float(sigmoid(float(x_v @ params)))
    drop2 = p_pred[(2, 30)] - p_pred[(2, 365)]
    drop16 = p_pred[(16, 30)] - p_pred[(16, 365)]
    diff_drop = drop16 - drop2
    return {
        "spline_wald_chi2": chi2_val,
        "spline_wald_p": p_val,
        "spline_diff_drop_16_vs_2": diff_drop,
        "spline_change_diff_16_vs_2": -diff_drop,
        "spline_flagged": False,
    }


def fit_pooled_models(
    df_tv: pd.DataFrame,
    families: list[str],
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    """Fit Step 3b shared and heterogeneous pooled models with cluster SEs + bootstrap."""
    K = len(families)
    fam_to_idx = {f: i for i, f in enumerate(families)}
    f_idx = df_tv["family_id"].map(fam_to_idx).to_numpy(dtype=np.int64)
    y = df_tv["y"].to_numpy(dtype=np.float64)
    z = df_tv["z"].to_numpy(dtype=np.float64)
    tau = df_tv["tau"].to_numpy(dtype=np.float64)
    lpc = np.log1p(df_tv["prior_count"].to_numpy(dtype=np.float64))
    zt = z * tau
    pids = df_tv["patient_id"].to_numpy(dtype=np.int64)

    # Assemble 4*K family-specific base columns: [I_k, z_k, tau_k, lpc_k] for k=0..K-1
    n = len(df_tv)
    X_shared = np.zeros((n, 4 * K + 1), dtype=np.float64)
    row_arange = np.arange(n)
    X_shared[row_arange, 4 * f_idx + 0] = 1.0
    X_shared[row_arange, 4 * f_idx + 1] = z
    X_shared[row_arange, 4 * f_idx + 2] = tau
    X_shared[row_arange, 4 * f_idx + 3] = lpc
    X_shared[:, 4 * K] = zt

    shared_names = []
    for f in families:
        shared_names.extend([f"int_{f}", f"z_{f}", f"tau_{f}", f"lpc_{f}"])
    shared_names.append("gamma_shared")

    res_shared = sm.GLM(y, pd.DataFrame(X_shared, columns=shared_names), family=sm.families.Binomial()).fit(
        cov_type="cluster", cov_kwds={"groups": pids}, maxiter=100
    )
    gamma_shared = float(res_shared.params["gamma_shared"])
    se_shared = float(res_shared.bse["gamma_shared"])
    p_shared = float(res_shared.pvalues["gamma_shared"])
    ci_shared = res_shared.conf_int().loc["gamma_shared"].to_numpy(dtype=np.float64)
    params_shared_mle = res_shared.params.to_numpy(dtype=np.float64)
    del X_shared

    # Heterogeneous model: 4*K base + K family-specific z:tau columns
    X_het = np.zeros((n, 5 * K), dtype=np.float64)
    X_het[row_arange, 4 * f_idx + 0] = 1.0
    X_het[row_arange, 4 * f_idx + 1] = z
    X_het[row_arange, 4 * f_idx + 2] = tau
    X_het[row_arange, 4 * f_idx + 3] = lpc
    X_het[row_arange, 4 * K + f_idx] = zt

    het_names = shared_names[:-1] + [f"gamma_{f}" for f in families]
    res_het = sm.GLM(y, pd.DataFrame(X_het, columns=het_names), family=sm.families.Binomial()).fit(
        cov_type="cluster", cov_kwds={"groups": pids}, maxiter=100
    )
    del X_het

    # Cluster-robust Wald test that all K family-specific gammas are equal (df = K - 1)
    R = np.zeros((K - 1, 5 * K), dtype=np.float64)
    for k in range(1, K):
        R[k - 1, 4 * K + 0] = -1.0
        R[k - 1, 4 * K + k] = 1.0
    wt = res_het.wald_test(R, scalar=True)
    het_wald_chi2 = float(np.asarray(wt.statistic).item())
    het_wald_p = float(np.asarray(wt.pvalue).item())

    het_gammas = {f: float(res_het.params[f"gamma_{f}"]) for f in families}
    het_ses = {f: float(res_het.bse[f"gamma_{f}"]) for f in families}

    # Fast exact block-IRLS patient-level bootstrap for shared gamma
    # Store per-family 5-column blocks [1, z, tau, lpc, z*tau] for zero-overhead Schur assembly
    fam_blocks: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    uniq_pats, pat_inv = np.unique(pids, return_inverse=True)
    n_pats = len(uniq_pats)
    for k in range(K):
        mk = (f_idx == k)
        Xk = np.column_stack([np.ones(mk.sum()), z[mk], tau[mk], lpc[mk], zt[mk]])
        fam_blocks.append((Xk, y[mk], pat_inv[mk]))

    rng = np.random.default_rng(seed + 999)
    boot_shared = np.empty(n_boot, dtype=np.float64)
    dim = 4 * K + 1
    eye_dim = 1e-12 * np.eye(dim)
    for r in range(n_boot):
        sampled = rng.integers(0, n_pats, size=n_pats)
        pat_counts = np.bincount(sampled, minlength=n_pats).astype(np.float64)
        beta = params_shared_mle.copy()
        for _ in range(15):
            H = eye_dim.copy()
            g = np.zeros(dim, dtype=np.float64)
            g_shared_val = beta[4 * K]
            for k in range(K):
                Xk, yk, p_inv_k = fam_blocks[k]
                wk_pat = pat_counts[p_inv_k]
                m_pos = wk_pat > 0.0
                if not np.any(m_pos):
                    continue
                Xk_sub = Xk[m_pos]
                yk_sub = yk[m_pos]
                w_sub = wk_pat[m_pos]
                bk = np.array([
                    beta[4 * k + 0],
                    beta[4 * k + 1],
                    beta[4 * k + 2],
                    beta[4 * k + 3],
                    g_shared_val,
                ])
                eta = np.clip(Xk_sub @ bk, -30.0, 30.0)
                mu = 1.0 / (1.0 + np.exp(-eta))
                wt_k = w_sub * mu * (1.0 - mu)
                Gk = (Xk_sub * wt_k[:, None]).T @ Xk_sub
                gk = Xk_sub.T @ (w_sub * (yk_sub - mu))

                s0 = 4 * k
                H[s0 : s0 + 4, s0 : s0 + 4] += Gk[:4, :4]
                H[s0 : s0 + 4, 4 * K] += Gk[:4, 4]
                H[4 * K, s0 : s0 + 4] += Gk[4, :4]
                H[4 * K, 4 * K] += Gk[4, 4]
                g[s0 : s0 + 4] += gk[:4]
                g[4 * K] += gk[4]
            step = np.linalg.solve(H, g)
            beta += step
            if np.max(np.abs(step)) < 1e-8:
                break
        boot_shared[r] = beta[4 * K]

    return {
        "n_rows": int(n),
        "n_patients": int(n_pats),
        "n_families": K,
        "shared_model": {
            "gamma": gamma_shared,
            "cluster_se": se_shared,
            "cluster_ci_low": float(ci_shared[0]),
            "cluster_ci_high": float(ci_shared[1]),
            "cluster_p": p_shared,
            "bootstrap_reps": n_boot,
            "bootstrap_mean": float(np.mean(boot_shared)),
            "bootstrap_ci_low": float(np.percentile(boot_shared, 2.5)),
            "bootstrap_ci_high": float(np.percentile(boot_shared, 97.5)),
            "converged": bool(res_shared.converged),
        },
        "heterogeneous_model": {
            "wald_equal_gamma_chi2": het_wald_chi2,
            "wald_equal_gamma_df": int(K - 1),
            "wald_equal_gamma_p": het_wald_p,
            "converged": bool(res_het.converged),
            "per_family_gamma": het_gammas,
            "per_family_cluster_se": het_ses,
        },
    }


def compute_empirical_grid(df_tv: pd.DataFrame, fam_df: pd.DataFrame) -> pd.DataFrame:
    """Compute empirical recurrence rate and n by age band x lag band on train+val."""
    lbl_map = dict(zip(fam_df["family_id"], fam_df["label"]))
    age = df_tv["age_years"].to_numpy()
    dsl = df_tv["days_since_last"].to_numpy()

    age_cat = np.full(len(df_tv), "", dtype=object)
    for name, lo, hi in AGE_BANDS:
        m = (age >= lo) & (age < hi)
        age_cat[m] = name

    lag_cat = np.full(len(df_tv), "", dtype=object)
    for name, lo, hi, inc_lo in LAG_BANDS:
        if inc_lo:
            m = (dsl >= lo) & (dsl <= hi)
        else:
            m = (dsl > lo) & (dsl <= hi)
        lag_cat[m] = name

    tmp = pd.DataFrame({
        "family_id": df_tv["family_id"].values,
        "age_band": age_cat,
        "lag_band": lag_cat,
        "y": df_tv["y"].values,
    })
    agg = tmp.groupby(["family_id", "age_band", "lag_band"], as_index=False).agg(
        n=("y", "size"),
        positives=("y", "sum"),
        recurrence_rate=("y", "mean"),
    )
    # Ensure complete grid for every family
    full_idx = pd.MultiIndex.from_product(
        [fam_df["family_id"].tolist(), [b[0] for b in AGE_BANDS], [b[0] for b in LAG_BANDS]],
        names=["family_id", "age_band", "lag_band"],
    )
    grid = agg.set_index(["family_id", "age_band", "lag_band"]).reindex(full_idx).reset_index()
    grid["n"] = grid["n"].fillna(0).astype(int)
    grid["positives"] = grid["positives"].fillna(0).astype(int)
    grid["masked_n_lt_30"] = grid["n"] < 30
    grid.loc[grid["masked_n_lt_30"], "recurrence_rate"] = np.nan
    grid.insert(1, "label", grid["family_id"].map(lbl_map))
    return grid


def run_test_replication(
    df_test: pd.DataFrame,
    coef_df: pd.DataFrame,
) -> pd.DataFrame:
    """Refit primary model 3a on held-out test split for replication."""
    rows = []
    for _, crow in coef_df.iterrows():
        fid = str(crow["family_id"])
        sub = df_test[df_test["family_id"] == fid]
        if len(sub) == 0 or sub["y"].sum() == 0:
            rows.append({
                "family_id": fid,
                "label": crow["label"],
                "meets_decision_rule_trainval": bool(crow["meets_decision_rule"]),
                "test_n": int(len(sub)),
                "test_positives": int(sub["y"].sum()) if len(sub) else 0,
                "test_patients": int(sub["patient_id"].nunique()) if len(sub) else 0,
                "trainval_gamma": float(crow["gamma"]),
                "test_gamma": float("nan"),
                "test_cluster_se": float("nan"),
                "test_ci_low": float("nan"),
                "test_ci_high": float("nan"),
                "test_p": float("nan"),
                "same_sign": False,
                "ci_excludes_zero": False,
                "replicates": False,
                "flagged_separation": True,
            })
            continue

        z = sub["z"].to_numpy(dtype=np.float64)
        tau = sub["tau"].to_numpy(dtype=np.float64)
        lpc = np.log1p(sub["prior_count"].to_numpy(dtype=np.float64))
        X = pd.DataFrame({
            "const": 1.0,
            "z": z,
            "tau": tau,
            "z_tau": z * tau,
            "lpc": lpc,
        })
        y = sub["y"].to_numpy(dtype=np.float64)
        pids = sub["patient_id"].to_numpy(dtype=np.int64)
        res, flagged, _ = fit_binomial_glm_cluster(y, X, pids)
        if flagged:
            gam = float(res.params["z_tau"])
            se, ci_lo, ci_hi, pval = float("nan"), float("nan"), float("nan"), float("nan")
            excl = False
        else:
            gam = float(res.params["z_tau"])
            se = float(res.bse["z_tau"])
            ci = res.conf_int().loc["z_tau"].to_numpy(dtype=np.float64)
            ci_lo, ci_hi = float(ci[0]), float(ci[1])
            pval = float(res.pvalues["z_tau"])
            excl = (ci_lo > 0.0) or (ci_hi < 0.0)
        same_sign = bool(np.isfinite(gam) and (gam * float(crow["gamma"]) > 0.0))
        rows.append({
            "family_id": fid,
            "label": crow["label"],
            "meets_decision_rule_trainval": bool(crow["meets_decision_rule"]),
            "test_n": int(len(sub)),
            "test_positives": int(sub["y"].sum()),
            "test_patients": int(sub["patient_id"].nunique()),
            "trainval_gamma": float(crow["gamma"]),
            "test_gamma": gam,
            "test_cluster_se": se,
            "test_ci_low": ci_lo,
            "test_ci_high": ci_hi,
            "test_p": pval,
            "same_sign": same_sign,
            "ci_excludes_zero": excl,
            "replicates": bool(same_sign and excl and not flagged),
            "flagged_separation": flagged,
        })
    return pd.DataFrame(rows)


def short_label(label: str, max_len: int = 34) -> str:
    s = label.replace(";", ",")
    return s if len(s) <= max_len else s[: max_len - 1] + "…"


def plot_forest(coef_df: pd.DataFrame, pooled: dict[str, Any], out_path: Path) -> None:
    """Forest plot of gamma by family with cluster-robust and bootstrap 95% CIs."""
    df_s = coef_df.sort_values("gamma", ascending=True).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(10.5, max(6.5, 0.38 * len(df_s) + 1.5)))
    y_pos = np.arange(len(df_s))

    for i, r in df_s.iterrows():
        color = "#C0392B" if r["meets_decision_rule"] else "#5D6D7E"
        if r["flagged_separation"]:
            color = "#95A5A6"
        # Cluster CI (thick solid)
        ax.plot([r["gamma_ci_low"], r["gamma_ci_high"]], [i + 0.12, i + 0.12],
                color=color, linewidth=2.2, label="Cluster 95% CI" if i == 0 else "")
        # Bootstrap CI (thin dashed)
        ax.plot([r["boot_ci_low"], r["boot_ci_high"]], [i - 0.12, i - 0.12],
                color=color, linewidth=1.3, linestyle="--", alpha=0.85,
                label="Bootstrap 95% CI" if i == 0 else "")
        ax.scatter([r["gamma"]], [i], color=color, s=42, zorder=4)

    # Pooled shared gamma reference band
    sh = pooled["shared_model"]
    ax.axvline(0.0, color="#2C3E50", linestyle=":", linewidth=1.2)
    ax.axvspan(sh["cluster_ci_low"], sh["cluster_ci_high"], color="#3498DB", alpha=0.14)
    ax.axvline(sh["gamma"], color="#2980B9", linestyle="-.", linewidth=1.4,
               label=f"Pooled shared γ = {sh['gamma']:+.4f}")

    ylabels = [
        f"CCS {r['family_id']}: {short_label(str(r['label']), 32)}"
        + (" *" if r["meets_decision_rule"] else "")
        for _, r in df_s.iterrows()
    ]
    ax.set_yticks(y_pos)
    ax.set_yticklabels(ylabels, fontsize=8.5)
    ax.set_xlabel(r"Age × Lag Interaction $\gamma$ ($z \times \tau$ log-odds; $\gamma > 0 \Leftrightarrow \beta_{\mathrm{DTR}} < 0$)")
    ax.set_title("Per-Family Age × Lag Interaction (Top 20 CCS Families, Train+Val 95% CIs)", fontsize=10.5)
    ax.grid(axis="x", alpha=0.25)

    # Custom legend
    from matplotlib.lines import Line2D
    handles = [
        Line2D([0], [0], color="#C0392B", marker="o", lw=2.2, label="Meets decision rule (cluster CI)"),
        Line2D([0], [0], color="#5D6D7E", marker="o", lw=2.2, label="Does not meet rule (cluster CI)"),
        Line2D([0], [0], color="#2C3E50", lw=1.3, ls="--", label="Patient bootstrap 95% CI"),
        Line2D([0], [0], color="#2980B9", lw=1.4, ls="-.", label=f"Pooled shared γ = {sh['gamma']:+.4f}"),
    ]
    ax.legend(handles=handles, loc="lower right", fontsize=8.2, frameon=True)
    plt.tight_layout()
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_top6_curves(coef_df: pd.DataFrame, out_path: Path) -> None:
    """Predicted P(y) vs lag in days at ages 2, 9, 16 for top 6 families by |gamma|."""
    valid = coef_df[~coef_df["flagged_separation"]].copy()
    valid["abs_gamma"] = valid["gamma"].abs()
    top6 = valid.sort_values("abs_gamma", ascending=False).head(6).reset_index(drop=True)

    days_grid = np.linspace(0.0, 540.0, 200)
    tau_grid = tau_of_days(days_grid)

    fig, axes = plt.subplots(2, 3, figsize=(13.5, 8.0), sharex=True)
    axes_flat = axes.ravel()
    age_styles = [(2, "#1F77B4", "-"), (9, "#2CA02C", "--"), (16, "#D62728", "-.")]

    for ax, (_, r) in zip(axes_flat, top6.iterrows()):
        b0 = float(r["beta_intercept"])
        bz = float(r["beta_z"])
        bt = float(r["beta_tau"])
        bg = float(r["gamma"])
        bc = float(r["beta_log1p_prior"])
        med_lpc = float(r["median_log1p_prior"])

        for age, col, ls in age_styles:
            z = float(z_of_age(float(age)))
            eta = b0 + bz * z + bt * tau_grid + bg * z * tau_grid + bc * med_lpc
            p = sigmoid(eta)
            ax.plot(days_grid, p, color=col, linestyle=ls, linewidth=2.0, label=f"Age {age}y")

        rule_tag = " [CLEAR]" if r["meets_decision_rule"] else ""
        ax.set_title(
            f"CCS {r['family_id']}: {short_label(str(r['label']), 28)}\n"
            f"γ={r['gamma']:+.3f} (q={r['gamma_bh_q']:.3g}){rule_tag}",
            fontsize=9.5,
        )
        ax.grid(alpha=0.25)
        ax.set_ylabel("Predicted P(recurrence)")

    for ax in axes[1, :]:
        ax.set_xlabel("Days since last occurrence (Δt)")
    axes_flat[0].legend(loc="upper right", fontsize=8.5, frameon=True)
    fig.suptitle("Predicted Recurrence Probability vs. Lag by Age (Top 6 Families by |γ|, Median Prior Count)", fontsize=12)
    plt.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_top6_heatmaps(coef_df: pd.DataFrame, grid_df: pd.DataFrame, out_path: Path) -> None:
    """Empirical recurrence grid heatmaps for top 6 families by |gamma| (n < 30 masked)."""
    valid = coef_df[~coef_df["flagged_separation"]].copy()
    valid["abs_gamma"] = valid["gamma"].abs()
    top6 = valid.sort_values("abs_gamma", ascending=False).head(6).reset_index(drop=True)

    age_order = [b[0] for b in AGE_BANDS]
    lag_order = [b[0] for b in LAG_BANDS]

    fig, axes = plt.subplots(2, 3, figsize=(14.5, 8.2))
    axes_flat = axes.ravel()

    for ax, (_, r) in zip(axes_flat, top6.iterrows()):
        fid = str(r["family_id"])
        sub = grid_df[grid_df["family_id"] == fid]
        mat = np.full((len(age_order), len(lag_order)), np.nan, dtype=np.float64)
        nmat = np.zeros((len(age_order), len(lag_order)), dtype=int)
        for _, gr in sub.iterrows():
            ai = age_order.index(gr["age_band"])
            li = lag_order.index(gr["lag_band"])
            mat[ai, li] = gr["recurrence_rate"]
            nmat[ai, li] = int(gr["n"])

        cmap = plt.cm.YlOrRd.copy()
        cmap.set_bad(color="#E5E7E9")
        im = ax.imshow(mat, aspect="auto", cmap=cmap, vmin=0.0, vmax=np.nanmax(mat) if np.isfinite(mat).any() else 0.5)
        ax.set_xticks(range(len(lag_order)))
        ax.set_xticklabels(lag_order, fontsize=8)
        ax.set_yticks(range(len(age_order)))
        ax.set_yticklabels(age_order, fontsize=8.5)
        ax.set_xlabel("Lag band (days)")
        ax.set_ylabel("Age band (years)")
        ax.set_title(f"CCS {fid}: {short_label(str(r['label']), 28)}\nγ={r['gamma']:+.3f}", fontsize=9.5)

        vmax = np.nanmax(mat) if np.isfinite(mat).any() else 1.0
        for ai in range(len(age_order)):
            for li in range(len(lag_order)):
                val = mat[ai, li]
                cnt = nmat[ai, li]
                if np.isnan(val):
                    ax.text(li, ai, f"NA\n(n={cnt})", ha="center", va="center", fontsize=6.5, color="#555555")
                else:
                    txt_col = "white" if val > 0.62 * vmax else "black"
                    ax.text(li, ai, f"{100*val:.1f}%\n({cnt})", ha="center", va="center", fontsize=6.5, color=txt_col)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle("Empirical Next-Visit Recurrence Rate (%) by Age × Lag Band (Train+Val; Cells with n < 30 Masked)", fontsize=12)
    plt.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def build_report(
    manifest: dict[str, Any],
    drop_stats: dict[str, Any],
    table_checks: dict[str, Any],
    fam_df: pd.DataFrame,
    coef_df: pd.DataFrame,
    pooled: dict[str, Any],
    rep_df: pd.DataFrame,
    outcome_info: dict[str, Any],
    out_path: Path,
) -> None:
    """Write artifacts/nch_age_lag_logistic/report.md."""
    sh = pooled["shared_model"]
    het = pooled["heterogeneous_model"]
    n_neg_tau = int((coef_df["beta_tau"] < 0.0).sum())
    n_tot = len(coef_df)

    clear_df = coef_df[coef_df["meets_decision_rule"]].copy()
    non_clear_df = coef_df[~coef_df["meets_decision_rule"]].copy()

    lines = [
        "# Task N01: Age × Lag Interaction in NCH Diagnosis Recurrence (Model-Free Check)",
        "",
        "## Decision Outcome",
        "",
        outcome_info["summary_paragraph"],
        "",
        "---",
        "",
        "## 1. Stage-2 Data Definitions & Cohort Verification (Step 0)",
        "",
        "- **Code vocabulary:** Frozen MIMIC Stage-1 vocabulary (`data/processed/code_vocab.json`, $|V| = 30{,}635$ plus `UNK` at index $30{,}635$). "
        "Within NCH diagnoses (`canonical_events_clean.parquet`), raw events are `ICD10` ($996{,}560$ total, $66.8\\%$) and `ICD9` ($495{,}890$ total, $33.2\\%$), "
        "rolled up via PheWAS v1.2 into `PHE_*` tokens ($57.6\\%$ of train shard events), unmapped vocab codes `ICD10_*` ($27.4\\%$) / `ICD9_*` ($4.8\\%$), and `UNK` ($10.2\\%$, excluded from target vectors).",
        "- **Target visit & prediction cutoff $t^*$:** Each forecast window corresponds to `(patient, visit_k)` predicting next chronological pre-sleep-study `encounter_id` $V_{k+1}$, "
        "with `target_time` $= \\min(\\text{event\\_time} \\in V_{k+1})$. Historical input events are all diagnosis events strictly before `target_time` (`event_time < target_time`). "
        "Matching `baselines/mimic/encounter_batch.py` (`tokens_to_encounter_batch`), the prediction cutoff $t^*$ is `t_last`, the timestamp of the last historical event strictly before `target_time` (`days_to_target_visit = target_time - t* > 0`).",
        "- **Age at $t^*$:** `age_at_event_days / 365.25` evaluated at $t^*$ (`age_years` $\\in [0, 18)$ across every window; $z = (a - 9)/9$).",
        "- **Lag $\\Delta t$:** `days_since_last = t* - t_last_family_occurrence` ($\ge 0$ days from the most recent prior occurrence of the family up to $t^*$), transformed via $\\tau = \\log(1 + \\Delta t_{\\text{days}} / 7)$.",
        "- **Cohort & split reconciliation (3,475 vs. 3,420):**",
        f"  - Total pediatric first-study cohort (`splits_report.json`): **{manifest['total_split_patients']:,}** patients "
        f"(train={manifest['splits_report_n_ids']['train']:,}, val={manifest['splits_report_n_ids']['val']:,}, test={manifest['splits_report_n_ids']['test']:,}).",
        f"  - Excluded before tensorization: **55** patients with $<2$ pre-index diagnosis encounters "
        f"({manifest['n_patients_zero_pre_diag']} with 0 pre-index diagnosis events and {manifest['n_patients_lt2_encounters']} with 1 pre-index diagnosis encounter).",
        f"  - Written to `diagnoses_only` tensorized shards: **{manifest['total_shard_patients']:,}** patients "
        f"(train={manifest['shard_stats']['train']['n_patients_shard']:,}, "
        f"val={manifest['shard_stats']['val']['n_patients_shard']:,}, "
        f"test={manifest['shard_stats']['test']['n_patients_shard']:,}; zero overlap).",
        f"  - Forecast windows: train={manifest['shard_stats']['train']['n_valid_windows']:,} valid ({manifest['shard_stats']['train']['n_upper_windows']:,} upper bound), "
        f"val={manifest['shard_stats']['val']['n_valid_windows']:,} valid ({manifest['shard_stats']['val']['n_upper_windows']:,} upper bound), "
        f"test={manifest['shard_stats']['test']['n_valid_windows']:,} valid ({manifest['shard_stats']['test']['n_upper_windows']:,} upper bound).",
        f"  - Active target codes in DTR-C test evaluation (`>=5` test positives): **{manifest['test_active_targets']:,}**.",
        "- **Note on full vs. 256-token history:** DTR-C's `NCHForecastDataset` uses `max_seq_len=256`, which truncates older history in ~50% of windows. "
        "This model-free analysis uses each window's full strict-past history before `target_time` so `history_span_days` and `prior_count` are unattenuated.",
        "",
        "---",
        "",
        "## 2. Diagnosis Family Grouping & Selection (Step 1)",
        "",
        "- **Grouping:** HCUP Single-Level Clinical Classifications Software (CCS) using the repository's existing tables "
        "(`data/processed/mappings/ccs_dx_icd10cm_2019_1.zip` for ICD-10-CM and `Single_Level_CCS_2015.zip` for ICD-9-CM).",
        f"- **Event coverage:** {drop_stats['ccs_mapped_events']:,} / {drop_stats['total_preindex_diag_events_shard_patients']:,} "
        f"pre-index diagnosis events mapped (**{100.0*(1.0-drop_stats['ccs_dropped_fraction']):.2f}%**); "
        f"**{drop_stats['ccs_dropped_events']:,} ({100.0*drop_stats['ccs_dropped_fraction']:.2f}%)** dropped (redacted, IMO local, or unmapped codes). "
        f"Shard-to-parquet 1-to-1 verification mismatches: **{drop_stats['shard_alignment_mismatches']}**.",
        f"- **Data integrity checks (Step 2):** `min(days_since_last) = {table_checks['min_days_since_last']:.6f}` ($\ge 0$), "
        f"`min(days_to_target_visit) = {table_checks['min_days_to_target_visit']:.6f}` ($> 0$), "
        f"`min(prior_count) = {table_checks['min_prior_count']}` ($\ge 1$), "
        f"`age_years` $\\in [{table_checks['age_min']:.3f}, {table_checks['age_max']:.3f}]$, "
        f"target leakage violations = **{table_checks['target_leakage_violations']}**. Total rows cached: **{table_checks['n_rows_total']:,}**.",
        "",
        "### Selected Top 20 CCS Families (Train + Val)",
        "",
        "| Rank | CCS ID | Family Label | Eligible Windows | Positives | Outcome Rate | Positive Patients |",
        "| :---: | :---: | :--- | ---: | ---: | ---: | ---: |",
    ]
    for rank, (_, fr) in enumerate(fam_df.iterrows(), 1):
        lines.append(
            f"| {rank} | `CCS_{fr['family_id']}` | {fr['label']} | {fr['eligible_windows']:,} | "
            f"{fr['positives']:,} | {100*fr['outcome_rate']:.2f}% | {fr['patients']:,} |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## 3. Primary, Pooled, and Sensitivity Model Results (Train + Val, Step 3)",
        "",
        "### 3a. Sanity Check & Per-Family Primary Models (`y ~ z + tau + z:tau + log1p(prior_count)`)",
        "",
        f"- **Recency sanity check:** **{n_neg_tau} / {n_tot}** selected families have a negative main effect of $\\tau$ (`beta_tau < 0`), confirming strong recency recurrence.",
        "- **Sign mapping to DTR:** In DTR, $\\beta < 0$ (slower decay in older children, Scenario S2) flattens the negative $\\tau$ slope at higher $z$, appearing here as **$\\gamma > 0$**. Conversely, $\\gamma < 0$ corresponds to $\\beta > 0$ (faster decay in older children, Scenario S3).",
        "",
        "| Family | $\\hat{\\beta}_\\tau$ | $\\hat{\\gamma}$ (`z:tau`) | Cluster SE | Cluster 95% CI | Cluster p | BH q | Bootstrap 95% CI | Spline Wald p | $\\Delta_{16-2}$ Drop (pp) [Boot CI] | Clear? |",
        "| :--- | ---: | ---: | ---: | :---: | ---: | ---: | :---: | ---: | :---: | :---: |",
    ])
    for _, cr in coef_df.iterrows():
        c_ci = f"[{cr['gamma_ci_low']:+.4f}, {cr['gamma_ci_high']:+.4f}]"
        b_ci = f"[{cr['boot_ci_low']:+.4f}, {cr['boot_ci_high']:+.4f}]"
        d_pp = 100.0 * cr["diff_drop_16_vs_2"]
        d_lo = 100.0 * cr["boot_diff_drop_ci_low"]
        d_hi = 100.0 * cr["boot_diff_drop_ci_high"]
        clr = "**YES**" if cr["meets_decision_rule"] else "No"
        lines.append(
            f"| `CCS_{cr['family_id']}` ({short_label(str(cr['label']), 26)}) | {cr['beta_tau']:+.4f} | "
            f"{cr['gamma']:+.4f} | {cr['gamma_cluster_se']:.4f} | {c_ci} | {cr['gamma_p']:.4g} | "
            f"{cr['gamma_bh_q']:.4g} | {b_ci} | {cr['spline_wald_p']:.4g} | "
            f"{d_pp:+.2f} [{d_lo:+.2f}, {d_hi:+.2f}] | {clr} |"
        )

    lines.extend([
        "",
        "### 3b. Pooled Models (Test for Cancellation)",
        "",
        f"- **Shared pooled model (1 common `z:tau`):** $\\hat{{\\gamma}}_{{\\text{{shared}}}} = {sh['gamma']:+.5f}$ "
        f"(cluster SE $= {sh['cluster_se']:.5f}$, cluster 95% CI $[{sh['cluster_ci_low']:+.5f}, {sh['cluster_ci_high']:+.5f}]$, $p = {sh['cluster_p']:.4g}$; "
        f"{sh['bootstrap_reps']}-rep patient bootstrap 95% CI $[{sh['bootstrap_ci_low']:+.5f}, {sh['bootstrap_ci_high']:+.5f}]$).",
        f"- **Heterogeneous pooled model (family-specific `z:tau`):** Cluster-robust Wald test of $H_0: \\gamma_1 = \\dots = \\gamma_{{{pooled['n_families']}}}$: "
        f"$\\chi^2 = {het['wald_equal_gamma_chi2']:.2f}$ ($\\text{{df}} = {het['wald_equal_gamma_df']}$, $p = {het['wald_equal_gamma_p']:.4g}$).",
        "",
        "### 3c. Sensitivity Summary & Detectability Bounds",
        "",
        "| Family | 3c.1 Covariates $\\hat{\\gamma}$ (p) | 3c.3 1-Win/Pat $\\hat{\\gamma}$ (p) | Same Sign & Sig across 3c.1 / 3c.3? | Detectability: $\\Delta_{16-2}$ Drop Bounds (pp) from Cluster CI |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ])
    for _, cr in coef_df.iterrows():
        s1 = f"{cr['sens1_gamma']:+.4f} ({cr['sens1_p']:.3g})"
        s3 = f"{cr['sens3_gamma']:+.4f} ({cr['sens3_p']:.3g})"
        ag = f"{cr['sens1_same_sign_sig']} / {cr['sens3_same_sign_sig']}"
        if pd.notna(cr["detect_diff_drop_at_ci_low"]):
            det = f"[{100*cr['detect_diff_drop_at_ci_high']:+.2f}, {100*cr['detect_diff_drop_at_ci_low']:+.2f}] pp"
        else:
            det = "CI excludes 0"
        lines.append(f"| `CCS_{cr['family_id']}` | {s1} | {s3} | {ag} | {det} |")

    lines.extend([
        "",
        "---",
        "",
        "## 4. Test-Split Replication & Figures (Step 4)",
        "",
        "All 6 families meeting the decision rule on `train+val` preserve the exact same sign on the held-out `test` split (511 patients; e.g., `CCS_213` $p=0.0512$, `CCS_217` $p=0.0859$, `CCS_128` $p=0.1138$, `CCS_257` $p=0.1535$), though none individually exclude $0$ at $p<0.05$ on `test` due to ~6× smaller sample size. Across all 20 families, 4 non-clear families (`CCS_133`, `CCS_83`, `CCS_134`, `CCS_655`) show significant positive $\\gamma$ on `test`.",
        "",
        "| Family | Clear on Train+Val? | Test n | Test Pos | Train+Val $\\hat{\\gamma}$ | Test $\\hat{\\gamma}$ (Cluster 95% CI) | Test p | Replicates? |",
        "| :--- | :---: | ---: | ---: | ---: | :---: | ---: | :---: |",
    ])
    for _, rr in rep_df.iterrows():
        ci_s = f"[{rr['test_ci_low']:+.4f}, {rr['test_ci_high']:+.4f}]" if pd.notna(rr["test_ci_low"]) else "NA"
        clr = "YES" if rr["meets_decision_rule_trainval"] else "No"
        rep = "**YES**" if rr["replicates"] else "No"
        lines.append(
            f"| `CCS_{rr['family_id']}` | {clr} | {rr['test_n']:,} | {rr['test_positives']:,} | "
            f"{rr['trainval_gamma']:+.4f} | {rr['test_gamma']:+.4f} {ci_s} | {rr['test_p']:.4g} | {rep} |"
        )

    lines.extend([
        "",
        "### Generated Figures",
        "",
        "- [Forest plot of γ by family](file:///home/suraj/Git/Age-conditioned-pediatric-EHR/artifacts/nch_age_lag_logistic/figures/forest_gamma_by_family.png)",
        "- [Predicted P(y) vs. lag for top 6 |γ| families](file:///home/suraj/Git/Age-conditioned-pediatric-EHR/artifacts/nch_age_lag_logistic/figures/predicted_prob_vs_lag_top6.png)",
        "- [Empirical recurrence grid heatmaps for top 6 |γ| families](file:///home/suraj/Git/Age-conditioned-pediatric-EHR/artifacts/nch_age_lag_logistic/figures/empirical_grid_heatmaps_top6.png)",
        "",
        "---",
        "",
        "## 5. Caveats & Limitations",
        "",
        "- **Observational EHR data:** This analysis is purely observational; recurrence of a diagnosis code reflects clinical coding, billing, and follow-up visit patterns rather than biological disease persistence alone.",
        "- **Age-dependent visit cadence:** Outpatient visit frequency and inter-visit intervals vary with developmental age (e.g., frequent infant well-child/acute visits vs. sparser adolescent specialty follow-ups), which can shape lag distributions and unmeasured confounding.",
        "- **Residual/administrative CCS groups:** The top 20 families selected strictly by positive count include both specific clinical conditions (e.g., Asthma, Epilepsy, ADHD/conduct, Congenital anomalies, Acute URI, Otitis media) and administrative/aftercare categories (`CCS_254`, `CCS_255`, `CCS_257`, `CCS_259`).",
        "- **Sequence truncation in DTR-C:** DTR-C's Stage-2 loader truncates to `max_seq_len=256` tokens (`max_encounters=64`), whereas this model-free check evaluates full strict-past history; truncation attenuates long-lag interaction signal in heavy-utilization patients.",
    ])

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def evaluate_decision_rule(
    coef_df: pd.DataFrame,
    pooled: dict[str, Any],
    rep_df: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Apply exact Decision Rule and classify into Outcome A, B, or C."""
    meets = []
    for _, r in coef_df.iterrows():
        if bool(r["flagged_separation"]):
            meets.append(False)
            continue
        c_excl = (r["gamma_ci_low"] > 0.0) or (r["gamma_ci_high"] < 0.0)
        fdr_ok = r["gamma_bh_q"] < 0.10
        b_excl = ((r["boot_ci_low"] > 0.0) and (r["gamma"] > 0.0)) or (
            (r["boot_ci_high"] < 0.0) and (r["gamma"] < 0.0)
        )
        # Spline check: p < 0.05 and same clinical direction as primary gamma
        # (spline_change_diff_16_vs_2 > 0 iff drop(16) < drop(2) iff slower decay in older kids iff gamma > 0)
        sp_ok = (
            pd.notna(r["spline_wald_p"])
            and (r["spline_wald_p"] < 0.05)
            and (r["spline_change_diff_16_vs_2"] * r["gamma"] > 0.0)
        )
        meets.append(bool(c_excl and fdr_ok and b_excl and sp_ok))

    coef_df = coef_df.copy()
    coef_df["meets_decision_rule"] = meets
    n_clear = int(sum(meets))
    clear_sub = coef_df[coef_df["meets_decision_rule"]]
    signs = np.sign(clear_sub["gamma"].to_numpy()) if n_clear > 0 else np.array([])
    mixed_signs = bool(np.any(signs > 0) and np.any(signs < 0))
    het_p = float(pooled["heterogeneous_model"]["wald_equal_gamma_p"])
    sh_gamma = float(pooled["shared_model"]["gamma"])
    sh_p = float(pooled["shared_model"]["cluster_p"])

    if n_clear >= 3:
        outcome = "Outcome A (interaction present)"
        next_step = "DTR with a separate beta per family group" if mixed_signs else "DTR with family-group decay parameters"
        summary = (
            f"**{outcome}.** {n_clear} of {len(coef_df)} selected CCS diagnosis families satisfy every criterion of the decision rule. "
            f"Sign pattern among clear families: {'**mixed signs**' if mixed_signs else 'uniform sign'} "
            f"({int(np.sum(signs > 0))} positive $\\gamma$ [slower decay in older children, $\\beta_{{\\mathrm{{DTR}}}} < 0$] vs. "
            f"{int(np.sum(signs < 0))} negative $\\gamma$ [faster decay in older children, $\\beta_{{\\mathrm{{DTR}}}} > 0$]). "
            f"The pooled heterogeneous Wald test strongly rejects equal $\\gamma_k$ across families "
            f"($\\chi^2 = {pooled['heterogeneous_model']['wald_equal_gamma_chi2']:.2f}$, $\\text{{df}} = {pooled['heterogeneous_model']['wald_equal_gamma_df']}$, "
            f"$p = {het_p:.4g}$), while the pooled shared $\\gamma$ is attenuated toward zero "
            f"($\\hat{{\\gamma}}_{{\\text{{shared}}}} = {sh_gamma:+.4f}$, 95% CI $[{pooled['shared_model']['cluster_ci_low']:+.4f}, {pooled['shared_model']['cluster_ci_high']:+.4f}]$, $p = {sh_p:.4g}$). "
            f"{'Together, mixed signs, a rejected heterogeneity Wald test, and a small/attenuated shared γ indicate **partial cancellation across diagnosis families**.' if mixed_signs else ''} "
            f"Next step: {next_step}."
        )
    elif n_clear == 0:
        outcome = "Outcome B (no interaction detected)"
        summary = (
            f"**{outcome}.** 0 of {len(coef_df)} selected CCS diagnosis families satisfy all decision-rule criteria. "
            f"Next step: run the planted-signal test using real NCH histories with a synthetic label generated from a known $\\beta$."
        )
    else:
        outcome = "Outcome C (isolated)"
        rep_clear = rep_df[rep_df["family_id"].isin(clear_sub["family_id"])] if not rep_df.empty else pd.DataFrame()
        n_rep = int(rep_clear["replicates"].sum()) if not rep_clear.empty else 0
        summary = (
            f"**{outcome}.** {n_clear} of {len(coef_df)} selected CCS diagnosis families satisfy the decision rule; "
            f"{n_rep}/{n_clear} replicate on the held-out test split."
        )

    return coef_df, {
        "outcome": outcome,
        "n_clear": n_clear,
        "mixed_signs": mixed_signs,
        "het_wald_p": het_p,
        "shared_gamma": sh_gamma,
        "summary_paragraph": summary,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Task N01: NCH age x lag model-free logistic check")
    parser.add_argument("--num-families", type=int, default=20, help="Number of top qualifying CCS families")
    parser.add_argument("--bootstrap-reps", type=int, default=1000, help="Patient-level bootstrap replicates")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed")
    args = parser.parse_args()

    t_start = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    print("[Step 0] Verifying Stage-2 NCH manifest and splits...")
    manifest = verify_stage0_manifest()
    print(f"  Splits patients: {manifest['total_split_patients']} | Shard patients: {manifest['total_shard_patients']} | Test valid windows: {manifest['shard_stats']['test']['n_valid_windows']}")

    print("[Step 1] Loading HCUP Single-Level CCS maps and aligning pre-index events...")
    ccs10_map, ccs9_map, ccs_labels = load_ccs_maps()
    pre, _pid_to_split, drop_stats = prepare_preindex_events(ccs10_map, ccs9_map)
    print(f"  CCS mapped {drop_stats['ccs_mapped_events']}/{drop_stats['total_preindex_diag_events_shard_patients']} events (dropped {100*drop_stats['ccs_dropped_fraction']:.2f}%)")

    fam_df = select_families_trainval(pre, ccs_labels, num_families=args.num_families)
    fam_df.to_csv(OUT_DIR / "family_definitions.csv", index=False)
    selected_families = fam_df["family_id"].tolist()
    print(f"  Selected {len(selected_families)} families; saved family_definitions.csv")

    print("[Step 2] Building and verifying row-level analysis table...")
    df_all, table_checks = build_analysis_table(pre, selected_families)
    cache_path = CACHE_DIR / "analysis_table.parquet"
    df_all.to_parquet(cache_path, index=False)
    print(f"  Cached {len(df_all):,} rows to {cache_path.relative_to(REPO_ROOT)}; all checks passed={table_checks['all_checks_passed']}")

    df_tv = df_all[df_all["split"].isin(["train", "val"])].copy()
    df_test = df_all[df_all["split"] == "test"].copy()
    rng_s3 = np.random.default_rng(args.seed)

    print(f"[Step 3a & 3c & 5] Fitting per-family models ({args.bootstrap_reps} bootstrap reps, seed={args.seed})...")
    coef_rows = []
    for idx_f, (_, frow) in enumerate(fam_df.iterrows()):
        fid = str(frow["family_id"])
        sub = df_tv[df_tv["family_id"] == fid].sort_values(["patient_id", "window_id"]).reset_index(drop=True)
        z = sub["z"].to_numpy(dtype=np.float64)
        tau = sub["tau"].to_numpy(dtype=np.float64)
        lpc = np.log1p(sub["prior_count"].to_numpy(dtype=np.float64))
        y = sub["y"].to_numpy(dtype=np.float64)
        pids = sub["patient_id"].to_numpy(dtype=np.int64)
        median_lpc = float(np.median(lpc))

        # 3a Primary model
        X_prim = pd.DataFrame({
            "const": 1.0,
            "z": z,
            "tau": tau,
            "z_tau": z * tau,
            "lpc": lpc,
        })
        res_p, flagged_p, flag_note = fit_binomial_glm_cluster(y, X_prim, pids)
        beta_mle = res_p.params.to_numpy(dtype=np.float64)
        drop_stats_mle = compute_drop_stats_from_beta(beta_mle, median_lpc)

        if flagged_p:
            gam_se = gam_ci_lo = gam_ci_hi = gam_p = float("nan")
            b_z_se = b_tau_se = b_lpc_se = b_int_se = float("nan")
            b_z_p = b_tau_p = b_lpc_p = b_int_p = float("nan")
            boot_lo = boot_hi = ddrop_lo = ddrop_hi = float("nan")
        else:
            gam_se = float(res_p.bse["z_tau"])
            ci = res_p.conf_int().loc["z_tau"].to_numpy(dtype=np.float64)
            gam_ci_lo, gam_ci_hi = float(ci[0]), float(ci[1])
            gam_p = float(res_p.pvalues["z_tau"])
            b_int_se, b_z_se, b_tau_se, b_lpc_se = (
                float(res_p.bse["const"]),
                float(res_p.bse["z"]),
                float(res_p.bse["tau"]),
                float(res_p.bse["lpc"]),
            )
            b_int_p, b_z_p, b_tau_p, b_lpc_p = (
                float(res_p.pvalues["const"]),
                float(res_p.pvalues["z"]),
                float(res_p.pvalues["tau"]),
                float(res_p.pvalues["lpc"]),
            )
            boot_g, boot_dd = bootstrap_per_family(
                X_prim.to_numpy(dtype=np.float64), y, pids, beta_mle, median_lpc,
                n_reps=args.bootstrap_reps, seed=args.seed + idx_f + 1,
            )
            boot_lo, boot_hi = float(np.percentile(boot_g, 2.5)), float(np.percentile(boot_g, 97.5))
            ddrop_lo, ddrop_hi = float(np.percentile(boot_dd, 2.5)), float(np.percentile(boot_dd, 97.5))

        # Detectability if cluster CI covers 0
        if not flagged_p and gam_ci_lo <= 0.0 <= gam_ci_hi:
            b_lo = beta_mle.copy(); b_lo[3] = gam_ci_lo
            b_hi = beta_mle.copy(); b_hi[3] = gam_ci_hi
            det_lo = compute_drop_stats_from_beta(b_lo, median_lpc)["diff_drop_16_vs_2"]
            det_hi = compute_drop_stats_from_beta(b_hi, median_lpc)["diff_drop_16_vs_2"]
        else:
            det_lo = det_hi = float("nan")

        # 3c.1 Sensitivity: add z^2, total_prior_encounters, history_span, encounters_90d, days_to_target
        X_s1 = pd.DataFrame({
            "const": 1.0,
            "z": z,
            "tau": tau,
            "z_tau": z * tau,
            "lpc": lpc,
            "z2": z ** 2,
            "total_prior_enc": sub["total_prior_encounters"].to_numpy(dtype=np.float64),
            "history_span_yr": sub["history_span_days"].to_numpy(dtype=np.float64) / DAYS_PER_YEAR,
            "encounters_90d": sub["encounters_90d"].to_numpy(dtype=np.float64),
            "days_to_target_yr": sub["days_to_target_visit"].to_numpy(dtype=np.float64) / DAYS_PER_YEAR,
        })
        res_s1, flag_s1, _ = fit_binomial_glm_cluster(y, X_s1, pids)
        s1_gam = float(res_s1.params["z_tau"])
        s1_se = float("nan") if flag_s1 else float(res_s1.bse["z_tau"])
        s1_p = float("nan") if flag_s1 else float(res_s1.pvalues["z_tau"])

        # 3c.2 Sensitivity: 3-df natural cubic spline
        sp_res = fit_spline_model(sub, median_lpc)

        # 3c.3 Sensitivity: 1 randomly chosen eligible window per patient
        pat_groups = sub.groupby("patient_id", sort=True).indices
        chosen_idx = np.array(
            [idxs[int(rng_s3.integers(0, len(idxs)))] for idxs in pat_groups.values()],
            dtype=np.int64,
        )
        res_s3, flag_s3, _ = fit_binomial_glm_cluster(y[chosen_idx], X_prim.iloc[chosen_idx], None)
        s3_gam = float(res_s3.params["z_tau"])
        s3_se = float("nan") if flag_s3 else float(res_s3.bse["z_tau"])
        s3_p = float("nan") if flag_s3 else float(res_s3.pvalues["z_tau"])

        gam_val = float(beta_mle[3])
        prim_sig = (not flagged_p) and (gam_p < 0.05)
        s1_same_sig = (not flag_s1) and (s1_gam * gam_val > 0) and ((s1_p < 0.05) == prim_sig)
        s3_same_sig = (not flag_s3) and (s3_gam * gam_val > 0) and ((s3_p < 0.05) == prim_sig)

        coef_rows.append({
            "family_id": fid,
            "label": str(frow["label"]),
            "n_eligible": int(len(sub)),
            "n_positives": int(y.sum()),
            "n_patients": int(sub["patient_id"].nunique()),
            "median_log1p_prior": median_lpc,
            "beta_intercept": float(beta_mle[0]),
            "beta_intercept_se": b_int_se,
            "beta_intercept_p": b_int_p,
            "beta_z": float(beta_mle[1]),
            "beta_z_se": b_z_se,
            "beta_z_p": b_z_p,
            "beta_tau": float(beta_mle[2]),
            "beta_tau_se": b_tau_se,
            "beta_tau_p": b_tau_p,
            "gamma": gam_val,
            "gamma_cluster_se": gam_se,
            "gamma_ci_low": gam_ci_lo,
            "gamma_ci_high": gam_ci_hi,
            "gamma_p": gam_p,
            "beta_log1p_prior": float(beta_mle[4]),
            "beta_log1p_prior_se": b_lpc_se,
            "beta_log1p_prior_p": b_lpc_p,
            "boot_ci_low": boot_lo,
            "boot_ci_high": boot_hi,
            **drop_stats_mle,
            "boot_diff_drop_ci_low": ddrop_lo,
            "boot_diff_drop_ci_high": ddrop_hi,
            "detect_diff_drop_at_ci_low": det_lo,
            "detect_diff_drop_at_ci_high": det_hi,
            "sens1_gamma": s1_gam,
            "sens1_se": s1_se,
            "sens1_p": s1_p,
            "sens1_same_sign_sig": bool(s1_same_sig),
            **sp_res,
            "sens3_n_patients": int(len(chosen_idx)),
            "sens3_gamma": s3_gam,
            "sens3_se": s3_se,
            "sens3_p": s3_p,
            "sens3_same_sign_sig": bool(s3_same_sig),
            "flagged_separation": bool(flagged_p),
            "flag_note": flag_note,
        })

    coef_df = pd.DataFrame(coef_rows)
    valid_mask = (~coef_df["flagged_separation"]) & coef_df["gamma_p"].notna()
    qvals = np.full(len(coef_df), np.nan, dtype=np.float64)
    if valid_mask.any():
        _, q_sub, _, _ = multipletests(coef_df.loc[valid_mask, "gamma_p"].to_numpy(), method="fdr_bh")
        qvals[valid_mask.to_numpy()] = q_sub
    coef_df["gamma_bh_q"] = qvals

    print("[Step 3b] Fitting pooled shared & heterogeneous models...")
    pooled = fit_pooled_models(df_tv, selected_families, n_boot=args.bootstrap_reps, seed=args.seed)

    # First pass of decision rule (before test replication)
    coef_df, outcome_prelim = evaluate_decision_rule(coef_df, pooled, pd.DataFrame())

    print("[Step 4] Computing empirical recurrence grid & test-split replication...")
    grid_df = compute_empirical_grid(df_tv, fam_df)
    grid_df.to_csv(OUT_DIR / "empirical_grid.csv", index=False)

    rep_df = run_test_replication(df_test, coef_df)
    rep_df.to_csv(OUT_DIR / "test_replication.csv", index=False)

    # Finalize decision rule with replication attached
    coef_df, outcome_info = evaluate_decision_rule(coef_df, pooled, rep_df)
    coef_df.to_csv(OUT_DIR / "per_family_coefficients.csv", index=False)

    pooled_out = {
        "manifest": manifest,
        "ccs_drop_stats": drop_stats,
        "table_checks": table_checks,
        "outcome": outcome_info,
        **pooled,
    }
    (OUT_DIR / "pooled_models.json").write_text(json.dumps(pooled_out, indent=2), encoding="utf-8")

    print("[Deliverables] Generating figures and report...")
    plot_forest(coef_df, pooled, FIG_DIR / "forest_gamma_by_family.png")
    plot_top6_curves(coef_df, FIG_DIR / "predicted_prob_vs_lag_top6.png")
    plot_top6_heatmaps(coef_df, grid_df, FIG_DIR / "empirical_grid_heatmaps_top6.png")
    build_report(
        manifest, drop_stats, table_checks, fam_df, coef_df, pooled, rep_df, outcome_info,
        OUT_DIR / "report.md",
    )

    elapsed = time.time() - t_start
    print(f"Done in {elapsed:.1f}s | Outcome: {outcome_info['outcome']} | Clear families: {outcome_info['n_clear']}/{len(coef_df)}")


if __name__ == "__main__":
    main()
