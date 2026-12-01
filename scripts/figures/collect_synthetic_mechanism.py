#!/usr/bin/env python3
"""Data collection for placeholder figure `fig:synthetic_mechanism`.

Collects:
  1. Panels A-D: S2 age x lag response surfaces S(a, tau) and double-centered
     interaction components I(a, tau) for:
       - Oracle (analytical S2 generator, beta* = -2.5)
       - DTR (DTRCModel with AttentionPoolingEncoder E01, b_r = 0, calibrated)
       - CEHR-BERT (existing Gen-7 synthetic S2 checkpoints, 3 seeds)
       - MOTOR (existing Gen-7 synthetic S2 checkpoints, 3 seeds)
     Uses the exact existing counterfactual probe from
     `analysis/final_results/build_final_paper_artifacts.py` and
     `baselines/synthetic/counterfactual_eval.py`.

  2. Panels E-F: DTR-C Calibrated (E01) sweep across planted
     beta* in {-2.5, -1.5, -0.75, 0, +0.75, +1.5, +2.5}
     (seeds 42, 43, 44; plus 45, 46 at beta* = 0 for the null band),
     recording beta_hat, K=20 gate-only age shuffle dBCE, beta=0 dBCE,
     and B=200 patient-bootstrap null bands at beta* = 0.

Outputs in `artifacts/fig_synthetic_mechanism/`:
  - surface_S_{oracle,dtr,cehrbert,motor}.{npy,csv}
  - surface_I_{oracle,dtr,cehrbert,motor}.{npy,csv}
  - sweep_runs.csv
  - summary.json
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
SAT_DIR = REPO_ROOT / "synthetic_age_temporal"
if str(SAT_DIR) not in sys.path:
    sys.path.insert(1, str(SAT_DIR))


def _ensure_dtr_c_importable() -> str:
    """Import baselines.dtr_c from working tree, or extract read-only from git gen10."""
    model_py = REPO_ROOT / "baselines" / "dtr_c" / "model.py"
    if model_py.exists():
        return "working_tree"
    cache_dir = REPO_ROOT / "scratch" / "_dtr_c_gen10_readonly"
    pkg_dir = cache_dir / "baselines" / "dtr_c"
    pkg_dir.mkdir(parents=True, exist_ok=True)
    ns_init = cache_dir / "baselines" / "__init__.py"
    if not ns_init.exists():
        tmp_ns = ns_init.with_suffix(".tmp")
        tmp_ns.write_text('__path__ = __import__("pkgutil").extend_path(__path__, __name__)\n')
        tmp_ns.replace(ns_init)
    for fname in ("__init__.py", "model.py", "spline.py", "adapter.py", "calibrated_training.py"):
        out_f = pkg_dir / fname
        if not out_f.exists():
            code = subprocess.check_output(
                ["git", "show", f"gen10:baselines/dtr_c/{fname}"],
                cwd=str(REPO_ROOT),
            )
            tmp_f = out_f.with_suffix(".tmp")
            tmp_f.write_bytes(code)
            tmp_f.replace(out_f)
    if str(cache_dir) not in sys.path:
        sys.path.insert(0, str(cache_dir))
    return "git:gen10"


DTR_C_SOURCE = _ensure_dtr_c_importable()

from baselines.dtr_c.adapter import DTRCAdapter  # noqa: E402
from baselines.dtr_c.calibrated_training import train_dtr_c_calibrated  # noqa: E402
from baselines.dtr_c.model import DTRCModel  # noqa: E402
from analysis.final_results.build_final_paper_artifacts import (  # noqa: E402
    _load_baseline_checkpoint,
    _select_templates,
)
from baselines.common.counterfactual import (  # noqa: E402
    SURFACE_AGES,
    SURFACE_LAGS_DAYS,
    build_surface_grid,
    surface_rmse,
)
from baselines.synthetic.counterfactual_eval import (  # noqa: E402
    _build_oracle_fns,
    make_predict_fns,
)
from baselines.synthetic.runner import build_model  # noqa: E402
from synthetic_age_temporal.config import (  # noqa: E402
    DATA_SEED,
    NOISE_STD,
    TARGET_PREVALENCE,
    THETA0_DEFAULT,
    tau_from_days,
)
from synthetic_age_temporal.dataset import build_vocab, load_scenario_dir  # noqa: E402
from synthetic_age_temporal.dataset_dtr import DTRDataset, collate_dtr  # noqa: E402
from synthetic_age_temporal.ground_truth import (  # noqa: E402
    ExampleSignals,
    calibrate_target_biases,
    compute_target_logits,
    sample_targets,
)

OUT_DIR = REPO_ROOT / "artifacts" / "fig_synthetic_mechanism"
S2_DATA_DIR = REPO_ROOT / "synthetic_age_temporal/outputs/data/seed20260922/controlled/S2"

SWEEP_BETAS = [-2.5, -1.5, -0.75, 0.0, 0.75, 1.5, 2.5]
BASE_SEEDS = [42, 43, 44]
NULL_EXTRA_SEEDS = [45, 46]

K_PERMUTATIONS = 20
B_BOOTSTRAPS = 200


class _DTRPredictWrapper:
    """Adapter wrapper matching `make_predict_fns` interface for raw DTRCModel."""

    uses_encounter_batch = True

    def __init__(self, model: DTRCModel) -> None:
        self.model = model

    def eval(self) -> None:
        self.model.eval()

    def to(self, device: torch.device) -> "_DTRPredictWrapper":
        self.model.to(device)
        return self

    def predict(self, b: dict[str, torch.Tensor]) -> Any:
        class _Out:
            pass

        out = _Out()
        out.logits = self.model(
            enc_code_ids=b["enc_code_ids"],
            enc_code_mask=b["enc_code_mask"],
            enc_tau=b["enc_tau"],
            enc_padding_mask=b["enc_padding_mask"],
            age=b["age"],
        )
        return out


def double_center(S: np.ndarray) -> np.ndarray:
    """Compute I = S - row_mean(S) - col_mean(S) + grand_mean(S) and verify zero means."""
    row_mean = S.mean(axis=1, keepdims=True)
    col_mean = S.mean(axis=0, keepdims=True)
    grand_mean = S.mean()
    I = S - row_mean - col_mean + grand_mean
    assert np.allclose(I.mean(axis=1), 0.0, atol=1e-11), f"Row means not zero: {I.mean(axis=1)}"
    assert np.allclose(I.mean(axis=0), 0.0, atol=1e-11), f"Col means not zero: {I.mean(axis=0)}"
    return I


def _probs_to_scale(probs: np.ndarray, scale: str) -> np.ndarray:
    if scale == "prob":
        return probs
    p = np.clip(probs, 1e-7, 1.0 - 1e-7)
    return np.log(p / (1.0 - p))


def _save_surface_csv(path: Path, arr: np.ndarray, ages: np.ndarray, lags: np.ndarray) -> None:
    cols = [f"lag_{int(d)}d" for d in lags]
    df = pd.DataFrame(arr, columns=cols)
    df.insert(0, "age_years", ages)
    df.to_csv(path, index=False)


def collect_panels_ad(scale: str, device: torch.device) -> dict[str, Any]:
    """Evaluate the exact S2 counterfactual probe on Oracle, DTR, CEHR-BERT, and MOTOR."""
    print(f"\n[Step 1A] Collecting Panels A-D (scale={scale})...", flush=True)
    template, dtr_template, _vocab, info, specs, meta, itos = _select_templates("S2", device)
    ages = np.asarray(SURFACE_AGES, dtype=np.float64)
    lags = np.asarray(SURFACE_LAGS_DAYS, dtype=np.float64)

    # Panel A: Oracle
    _, _, o_surf = _build_oracle_fns(
        template, itos, specs, "S2", float(meta["theta0"]), float(meta["beta_true"])
    )
    o_grid = build_surface_grid(o_surf, SURFACE_AGES, SURFACE_LAGS_DAYS)
    S_oracle = _probs_to_scale(o_grid, scale).mean(axis=-1)

    surfaces_S: dict[str, np.ndarray] = {"oracle": S_oracle}
    surfaces_I: dict[str, np.ndarray] = {"oracle": double_center(S_oracle)}
    checkpoints_used: dict[str, list[dict[str, Any]]] = {"oracle": []}
    surface_rmses_full: dict[str, list[float]] = {"oracle": [0.0]}

    # Panel B: DTR-C Calibrated (E01, b_r = 0)
    dtr_ckpts = [
        (42, REPO_ROOT / "artifacts/g10_step1_convergence/runs/A_S2_42"),
        (43, REPO_ROOT / "artifacts/g10_step1_convergence/runs/A_S2_43"),
        (44, REPO_ROOT / "artifacts/g10_step1_convergence/runs/A_S2_44"),
    ]
    dtr_grids = []
    dtr_srmses = []
    for seed, run_dir in dtr_ckpts:
        ckpt_path = run_dir / "checkpoint.pt"
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Missing DTR-C S2 checkpoint: {ckpt_path}")
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model = DTRCModel(
            n_codes=int(ckpt.get("n_codes", info["n_codes"])),
            n_targets=int(ckpt.get("n_targets", info["n_targets"])),
            d_model=64,
            arm="age_temporal",
            encoder_type="attention_pooling",
            dropout=0.0,
        )
        model.load_state_dict(ckpt["model_state_dict"])
        wrapper = _DTRPredictWrapper(model).to(device)
        wrapper.eval()
        _, _, p_surf, _ = make_predict_fns(wrapper, dtr_template, device, info["n_codes"])
        g = build_surface_grid(p_surf, SURFACE_AGES, SURFACE_LAGS_DAYS)
        dtr_grids.append(_probs_to_scale(g, scale))
        dtr_srmses.append(float(surface_rmse(p_surf, o_surf)))
        checkpoints_used.setdefault("dtr", []).append({
            "seed": seed,
            "path": str(ckpt_path.relative_to(REPO_ROOT)),
            "selected_epoch": int(ckpt.get("selected_epoch", -1)),
            "last_epoch_run": int(ckpt.get("last_epoch_run", -1)),
            "beta_hat": float(model.beta.item()),
            "theta0_hat": float(model.theta0.item()),
        })
    S_dtr = np.mean(dtr_grids, axis=0).mean(axis=-1)
    surfaces_S["dtr"] = S_dtr
    surfaces_I["dtr"] = double_center(S_dtr)
    surface_rmses_full["dtr"] = dtr_srmses

    # Panels C & D: CEHR-BERT and MOTOR (existing Gen-7 synthetic S2 checkpoints, seeds 0, 1, 2)
    baseline_specs = {
        "cehrbert": [
            (0, REPO_ROOT / "results/baselines/synthetic/cehrbert/S2"),
            (1, REPO_ROOT / "results/baselines/synthetic/seed_1/cehrbert/S2"),
            (2, REPO_ROOT / "results/baselines/synthetic/seed_2/cehrbert/S2"),
        ],
        "motor": [
            (0, REPO_ROOT / "results/baselines/synthetic/motor/S2"),
            (1, REPO_ROOT / "results/baselines/synthetic/seed_1/motor/S2"),
            (2, REPO_ROOT / "results/baselines/synthetic/seed_2/motor/S2"),
        ],
    }
    for mname, ckpt_list in baseline_specs.items():
        grids = []
        srmses = []
        for seed, model_dir in ckpt_list:
            ckpt_file = model_dir / "best_checkpoint.pt"
            if not ckpt_file.exists():
                ckpt_file = model_dir / "checkpoint.pt"
            if not ckpt_file.exists():
                raise FileNotFoundError(f"Missing Gen-7 checkpoint for {mname}: {model_dir}")
            model = build_model(
                mname, info["n_codes"], info.get("n_types", 11), info["n_targets"]
            )
            _load_baseline_checkpoint(model, model_dir)
            model.to(device)
            model.eval()
            _, _, p_surf, _ = make_predict_fns(model, template, device, info["n_codes"])
            g = build_surface_grid(p_surf, SURFACE_AGES, SURFACE_LAGS_DAYS)
            grids.append(_probs_to_scale(g, scale))
            srmses.append(float(surface_rmse(p_surf, o_surf)))
            epochs_trained = None
            res_json = model_dir / "result.json"
            if res_json.exists():
                epochs_trained = json.loads(res_json.read_text()).get("train", {}).get("epochs_trained")
            checkpoints_used.setdefault(mname, []).append({
                "seed": seed,
                "path": str(ckpt_file.relative_to(REPO_ROOT)),
                "epochs_trained": epochs_trained,
            })
        S_m = np.mean(grids, axis=0).mean(axis=-1)
        surfaces_S[mname] = S_m
        surfaces_I[mname] = double_center(S_m)
        surface_rmses_full[mname] = srmses

    # Save raw S and I per model (.npy and .csv)
    for key in ("oracle", "dtr", "cehrbert", "motor"):
        np.save(OUT_DIR / f"surface_S_{key}.npy", surfaces_S[key])
        np.save(OUT_DIR / f"surface_I_{key}.npy", surfaces_I[key])
        _save_surface_csv(OUT_DIR / f"surface_S_{key}.csv", surfaces_S[key], ages, lags)
        _save_surface_csv(OUT_DIR / f"surface_I_{key}.csv", surfaces_I[key], ages, lags)

    # Interaction comparison metrics vs oracle (JSON only)
    I_oracle = surfaces_I["oracle"]
    interaction_metrics: dict[str, dict[str, float]] = {}
    for key in ("dtr", "cehrbert", "motor"):
        I_m = surfaces_I[key]
        rmse_i = float(np.sqrt(np.mean((I_m - I_oracle) ** 2)))
        r_i = float(pearsonr(I_m.ravel(), I_oracle.ravel())[0])
        interaction_metrics[key] = {
            "interaction_rmse": rmse_i,
            "interaction_pearson_r": r_i,
            "max_abs_I": float(np.max(np.abs(I_m))),
            "mean_full_surface_rmse": float(np.mean(surface_rmses_full[key])),
        }
        print(
            f"  {key:9s}: RMSE(I)={rmse_i:.5f}, r(I)={r_i:.4f}, "
            f"max|I|={np.max(np.abs(I_m)):.5f}, full_Surface_RMSE={np.mean(surface_rmses_full[key]):.4f}",
            flush=True,
        )

    return {
        "ages": ages.tolist(),
        "lags_days": lags.tolist(),
        "tau": [float(tau_from_days(d)) for d in lags],
        "oracle_max_abs_I": float(np.max(np.abs(I_oracle))),
        "interaction_metrics_vs_oracle": interaction_metrics,
        "checkpoints_used": checkpoints_used,
    }


def _extract_signals_list(examples_df: pd.DataFrame) -> list[ExampleSignals]:
    sigs = []
    for row in examples_df.itertuples(index=False):
        codes = np.asarray(row.history_codes, dtype=object)
        types = np.asarray(row.history_types, dtype=object)
        lags = np.asarray(row.history_lag_days, dtype=np.float64)
        mask = types == "signal"
        s_lags = lags[mask]
        sigs.append(
            ExampleSignals(
                codes=codes[mask],
                lag_days=s_lags,
                tau=tau_from_days(s_lags),
                times=np.array([], dtype="datetime64[ns]"),
            )
        )
    return sigs


def _generate_beta_labels(
    examples_df: pd.DataFrame,
    sigs: list[ExampleSignals],
    base_specs: list[dict[str, Any]],
    beta_star: float,
    canonical_labels: np.ndarray,
) -> np.ndarray:
    """Generate labels identical to S2 except for planted beta_true = beta_star."""
    if abs(beta_star - (-2.5)) < 1e-12:
        return canonical_labels.astype(np.float32)

    rng = np.random.default_rng(DATA_SEED + int(round((beta_star + 10.0) * 1000)))
    ages = examples_df["age_at_cutoff"].to_numpy(dtype=np.float64)
    train_mask = (examples_df["split"] == "train").to_numpy()

    specs = [dict(sp) for sp in base_specs]
    specs = calibrate_target_biases(
        ages=ages[train_mask],
        signal_list=[sigs[i] for i in range(len(examples_df)) if train_mask[i]],
        specs=specs,
        scenario="S2",
        theta0=THETA0_DEFAULT,
        beta=beta_star,
        rng=rng,
        target_p=TARGET_PREVALENCE,
        noise_std=NOISE_STD,
    )

    n = len(examples_df)
    n_t = len(specs)
    noise = rng.normal(0.0, NOISE_STD, size=(n, n_t))
    Y = np.zeros((n, n_t), dtype=np.float32)
    for i in range(n):
        _, probs, _, _ = compute_target_logits(
            age=float(ages[i]),
            signals=sigs[i],
            specs=specs,
            scenario="S2",
            theta0=THETA0_DEFAULT,
            beta=beta_star,
            noise=noise[i],
        )
        Y[i] = sample_targets(probs, rng)
    return Y


class _TensorMemLoader:
    """Fast GPU/CPU-resident mini-batch iterator matching DTRDataset tensors."""

    def __init__(self, tensors: dict[str, torch.Tensor], batch_size: int, shuffle: bool, seed: int = 0) -> None:
        self.tensors = tensors
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.n = int(tensors["age"].size(0))
        self.dev = tensors["age"].device
        self.gen = torch.Generator(device="cpu")
        self.gen.manual_seed(seed)

    def __len__(self) -> int:
        return (self.n + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        if self.shuffle:
            idx = torch.randperm(self.n, generator=self.gen).to(self.dev)
        else:
            idx = torch.arange(self.n, device=self.dev)
        for start in range(0, self.n, self.batch_size):
            sl = idx[start : start + self.batch_size]
            yield {k: v[sl] for k, v in self.tensors.items()}


def _per_patient_inter_bce(logits: torch.Tensor, labels: torch.Tensor) -> np.ndarray:
    """Per-patient mean BCE over the 8 interaction targets (indices 0..7)."""
    loss = torch.nn.functional.binary_cross_entropy_with_logits(
        logits[:, :8], labels[:, :8], reduction="none"
    )
    return loss.mean(dim=1).detach().cpu().numpy()


@torch.no_grad()
def _eval_interventions(
    model: DTRCModel,
    test_tensors: dict[str, torch.Tensor],
    seed: int,
    k_perms: int = K_PERMUTATIONS,
) -> dict[str, Any]:
    """Compute unperturbed, gate-only shuffle (K=20), and beta=0 per-patient BCEs on 8 interaction targets."""
    model.eval()
    dev = test_tensors["age"].device
    n_test = int(test_tensors["age"].size(0))
    batch_size = 256

    base_bce_chunks = []
    b0_bce_chunks = []
    for start in range(0, n_test, batch_size):
        sl = slice(start, start + batch_size)
        c = test_tensors["enc_code_ids"][sl]
        cm = test_tensors["enc_code_mask"][sl]
        tau = test_tensors["enc_tau"][sl]
        pad = test_tensors["enc_padding_mask"][sl]
        age = test_tensors["age"][sl]
        y = test_tensors["labels"][sl]

        l_base = model(c, cm, tau, pad, age)
        l_b0 = model(c, cm, tau, pad, age, beta_zero=True)
        base_bce_chunks.append(_per_patient_inter_bce(l_base, y))
        b0_bce_chunks.append(_per_patient_inter_bce(l_b0, y))

    bce_base = np.concatenate(base_bce_chunks, axis=0)
    bce_b0 = np.concatenate(b0_bce_chunks, axis=0)
    diff_b0 = bce_b0 - bce_base

    # K=20 gate-only age permutations (shuffled age enters gate_age only; f_age keeps true age)
    rng = np.random.default_rng(100_000 + seed)
    ages_np = test_tensors["age"].detach().cpu().numpy()
    diff_shuf_matrix = np.zeros((k_perms, n_test), dtype=np.float64)
    for k in range(k_perms):
        perm_ages = torch.tensor(rng.permutation(ages_np), dtype=torch.float32, device=dev)
        shuf_chunks = []
        for start in range(0, n_test, batch_size):
            sl = slice(start, start + batch_size)
            l_shuf = model(
                test_tensors["enc_code_ids"][sl],
                test_tensors["enc_code_mask"][sl],
                test_tensors["enc_tau"][sl],
                test_tensors["enc_padding_mask"][sl],
                test_tensors["age"][sl],
                gate_age=perm_ages[sl],
            )
            shuf_chunks.append(_per_patient_inter_bce(l_shuf, test_tensors["labels"][sl]))
        diff_shuf_matrix[k] = np.concatenate(shuf_chunks, axis=0) - bce_base

    return {
        "dBCE_beta0": float(diff_b0.mean()),
        "dBCE_shuffle": float(diff_shuf_matrix.mean(axis=1).mean()),
        "diff_b0": diff_b0,
        "diff_shuf_matrix": diff_shuf_matrix,
    }


def _run_sweep_worker(args_tuple: tuple) -> list[dict[str, Any]]:
    """Train & evaluate a subset of (beta_star, seed) jobs on an assigned device."""
    (
        jobs,
        gpu_id,
        base_tensors,
        split_masks,
        labels_by_beta,
        n_codes,
        max_epochs,
        warmup_epochs,
        patience,
        min_epochs,
    ) = args_tuple

    _ensure_dtr_c_importable()
    dev_str = "cuda" if (gpu_id is not None and torch.cuda.is_available()) else "cpu"
    dev = torch.device(dev_str)

    # Pre-stage input tensors once on this worker's device
    split_inputs: dict[str, dict[str, torch.Tensor]] = {}
    for sp, mask_np in split_masks.items():
        mask = torch.from_numpy(mask_np)
        split_inputs[sp] = {
            k: torch.from_numpy(v)[mask].to(dev) for k, v in base_tensors.items()
        }

    out_rows = []
    for beta_star, seed in jobs:
        t0 = time.time()
        Y_full = labels_by_beta[beta_star]
        loaders = {}
        for sp, mask in split_masks.items():
            tensors_sp = dict(split_inputs[sp])
            tensors_sp["labels"] = torch.tensor(Y_full[mask], dtype=torch.float32, device=dev)
            if sp == "train":
                loaders[sp] = _TensorMemLoader(tensors_sp, batch_size=64, shuffle=True, seed=seed)
            elif sp == "val":
                loaders[sp] = _TensorMemLoader(tensors_sp, batch_size=256, shuffle=False, seed=seed)
            else:
                loaders[sp] = tensors_sp

        adapter = DTRCAdapter(
            arm="age_temporal",
            n_codes=n_codes,
            n_targets=32,
            d_model=64,
            dropout=0.0,
            encoder_type="attention_pooling",
        )
        train_res = train_dtr_c_calibrated(
            adapter,
            loaders["train"],
            loaders["val"],
            lr=3e-4,
            temporal_lr=1e-3,
            weight_decay=1e-2,
            max_epochs=max_epochs,
            warmup_epochs=warmup_epochs,
            patience=patience,
            min_epochs=min_epochs,
            grad_clip=1.0,
            device=dev_str,
            run_dir=None,
            seed=seed,
            val_max_batches=None,
            val_metrics_mode="bce",
        )
        eval_res = _eval_interventions(adapter.model, loaders["test"], seed=seed, k_perms=K_PERMUTATIONS)
        dt = time.time() - t0
        rec = {
            "beta_star": float(beta_star),
            "seed": int(seed),
            "beta_hat": float(train_res["final_beta"]),
            "theta0_hat": float(train_res["final_theta0"]),
            "best_val_bce": float(train_res["best_val_bce"]),
            "best_epoch": int(train_res["best_epoch"]),
            "epochs_trained": int(train_res["epochs_trained"]),
            "dBCE_shuffle": eval_res["dBCE_shuffle"],
            "dBCE_beta0": eval_res["dBCE_beta0"],
            "train_time_s": round(dt, 2),
            "diff_b0": eval_res["diff_b0"] if abs(beta_star) < 1e-12 else None,
            "diff_shuf_matrix": eval_res["diff_shuf_matrix"] if abs(beta_star) < 1e-12 else None,
        }
        print(
            f"  [dev={dev_str}] beta*={beta_star:+.2f} seed={seed}: "
            f"beta_hat={rec['beta_hat']:+.4f} dBCE_shuf={rec['dBCE_shuffle']:+.5f} "
            f"dBCE_b0={rec['dBCE_beta0']:+.5f} (ep={rec['best_epoch']}/{rec['epochs_trained']}, {dt:.1f}s)",
            flush=True,
        )
        out_rows.append(rec)
    return out_rows


def collect_sweep_ef(max_epochs: int, warmup_epochs: int, patience: int, min_epochs: int) -> dict[str, Any]:
    """Run the DTR-C Calibrated beta* sweep and compute the beta*=0 null bootstrap band."""
    print(f"\n[Step 1B] Running beta* sweep (max_epochs={max_epochs}, warmup={warmup_epochs})...", flush=True)
    examples, canonical_labels, _meta, specs = load_scenario_dir(S2_DATA_DIR)
    vocab = build_vocab(examples)
    sigs = _extract_signals_list(examples)

    # Collate inputs once for all 7,007 examples
    t0 = time.time()
    all_ds = DTRDataset(examples, canonical_labels, split="train", vocab=vocab)
    # Build full dense tensor across ALL splits by overwriting all_ds.examples/labels
    all_ds.examples = examples.reset_index(drop=True)
    all_ds.labels = canonical_labels
    collated = collate_dtr([all_ds[i] for i in range(len(all_ds))])
    base_tensors = {
        k: collated[k].numpy()
        for k in ("enc_code_ids", "enc_code_mask", "enc_tau", "enc_padding_mask", "age")
    }
    split_arr = examples["split"].to_numpy()
    split_masks = {sp: (split_arr == sp) for sp in ("train", "val", "test")}
    print(f"  Pre-collated all {len(examples)} histories in {time.time() - t0:.2f}s", flush=True)

    labels_by_beta = {
        b: _generate_beta_labels(examples, sigs, specs, b, canonical_labels)
        for b in SWEEP_BETAS
    }

    jobs: list[tuple[float, int]] = []
    for b in SWEEP_BETAS:
        seeds = BASE_SEEDS + (NULL_EXTRA_SEEDS if abs(b) < 1e-12 else [])
        for s in seeds:
            jobs.append((b, s))

    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    gpu_id = 0 if n_gpus >= 1 else None
    raw_results = _run_sweep_worker(
        (
            jobs,
            gpu_id,
            base_tensors,
            split_masks,
            labels_by_beta,
            len(vocab),
            max_epochs,
            warmup_epochs,
            patience,
            min_epochs,
        )
    )

    # Sort deterministically by (beta_star, seed)
    raw_results.sort(key=lambda r: (r["beta_star"], r["seed"]))

    # Compute beta* = 0 null band via B=200 patient-bootstrap resamples
    null_rows = [r for r in raw_results if abs(r["beta_star"]) < 1e-12]
    n_test = int(split_masks["test"].sum())
    boot_rng = np.random.default_rng(20261201)
    boot_idx = boot_rng.integers(0, n_test, size=(B_BOOTSTRAPS, n_test))

    null_shuf_vals = []
    null_b0_vals = []
    for r in null_rows:
        # diff_shuf_matrix: [K=20, N_test] -> [K=20, B=200]
        shuf_mat = r["diff_shuf_matrix"]
        b0_vec = r["diff_b0"]
        for b in range(B_BOOTSTRAPS):
            idx = boot_idx[b]
            null_shuf_vals.extend(shuf_mat[:, idx].mean(axis=1).tolist())
            null_b0_vals.append(float(b0_vec[idx].mean()))

    pooled_null = np.asarray(null_shuf_vals + null_b0_vals, dtype=np.float64)
    shuf_arr = np.asarray(null_shuf_vals, dtype=np.float64)
    b0_arr = np.asarray(null_b0_vals, dtype=np.float64)

    null_bands = {
        "pooled_q025_q975": [float(np.percentile(pooled_null, 2.5)), float(np.percentile(pooled_null, 97.5))],
        "shuffle_q025_q975": [float(np.percentile(shuf_arr, 2.5)), float(np.percentile(shuf_arr, 97.5))],
        "beta0_q025_q975": [float(np.percentile(b0_arr, 2.5)), float(np.percentile(b0_arr, 97.5))],
        "n_pooled_samples": int(pooled_null.size),
        "n_shuffle_samples": int(shuf_arr.size),
        "n_beta0_samples": int(b0_arr.size),
    }

    csv_cols = [
        "beta_star",
        "seed",
        "beta_hat",
        "theta0_hat",
        "best_val_bce",
        "best_epoch",
        "epochs_trained",
        "dBCE_shuffle",
        "dBCE_beta0",
        "train_time_s",
    ]
    sweep_df = pd.DataFrame([{k: r[k] for k in csv_cols} for r in raw_results])
    sweep_df.to_csv(OUT_DIR / "sweep_runs.csv", index=False)

    # Aggregate table per beta*
    agg_rows = []
    for b in SWEEP_BETAS:
        sub = sweep_df[sweep_df["beta_star"] == b]
        agg_rows.append({
            "beta_star": float(b),
            "n_seeds": int(len(sub)),
            "beta_hat_mean": float(sub["beta_hat"].mean()),
            "beta_hat_sd": float(sub["beta_hat"].std(ddof=1)),
            "dBCE_shuffle_mean": float(sub["dBCE_shuffle"].mean()),
            "dBCE_shuffle_sd": float(sub["dBCE_shuffle"].std(ddof=1)),
            "dBCE_beta0_mean": float(sub["dBCE_beta0"].mean()),
            "dBCE_beta0_sd": float(sub["dBCE_beta0"].std(ddof=1)),
        })

    return {
        "sweep_betas": SWEEP_BETAS,
        "sweep_summary": agg_rows,
        "null_bands_beta0": null_bands,
        "epochs_per_sweep_run": max_epochs,
        "warmup_epochs": warmup_epochs,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scale", choices=("prob", "logit"), default="prob")
    parser.add_argument("--max-epochs", type=int, default=35)
    parser.add_argument("--warmup-epochs", type=int, default=2)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--min-epochs", type=int, default=15)
    parser.add_argument("--skip-sweep", action="store_true", help="Reuse existing sweep_runs.csv if already collected")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    eval_dev = torch.device("cpu")
    panels_ad = collect_panels_ad(args.scale, eval_dev)
    sweep_ef = collect_sweep_ef(args.max_epochs, args.warmup_epochs, args.patience, args.min_epochs)

    git_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(REPO_ROOT), text=True).strip()
    summary = {
        "provenance": {
            "git_commit": git_commit,
            "git_branch": subprocess.check_output(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=str(REPO_ROOT), text=True).strip(),
            "dtr_c_code_source": DTR_C_SOURCE,
            "scale": args.scale,
            "grid": {
                "ages": panels_ad["ages"],
                "lags_days": panels_ad["lags_days"],
                "tau": panels_ad["tau"],
            },
            "surface_probe": "analysis/final_results/build_final_paper_artifacts.py:_select_templates + make_predict_fns + build_surface_grid (all 32 targets mean)",
            "dbce_target_set": "8 interaction targets (indices 0..7) on patient-disjoint test split (n=1031), matching run_canonical_synthetic_benchmark.py and DTR_EXPERIMENT_RESULTS.md",
            "dbce_k_permutations": K_PERMUTATIONS,
            "null_band_b_bootstraps": B_BOOTSTRAPS,
            "fallback_used": False,
            "checkpoints_panels_ad": panels_ad["checkpoints_used"],
            "seeds_sweep": {"default": BASE_SEEDS, "beta_star_0": BASE_SEEDS + NULL_EXTRA_SEEDS},
            "sweep_schedule": {
                "lr": 3e-4,
                "temporal_lr": 1e-3,
                "weight_decay": 1e-2,
                "temporal_weight_decay": 0.0,
                "warmup_epochs": args.warmup_epochs,
                "max_epochs": args.max_epochs,
                "min_epochs": args.min_epochs,
                "patience": args.patience,
            },
        },
        "panels_ad": {
            "oracle_max_abs_I": panels_ad["oracle_max_abs_I"],
            "interaction_metrics_vs_oracle": panels_ad["interaction_metrics_vs_oracle"],
        },
        "sweep_ef": sweep_ef,
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nSaved all artifacts to {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
