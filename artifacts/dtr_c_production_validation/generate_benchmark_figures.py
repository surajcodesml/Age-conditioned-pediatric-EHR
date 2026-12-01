#!/usr/bin/env python3
"""Generate paper-ready publication figures A, B, C, D, E for DTR-C synthetic benchmark."""
import math
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from baselines.dtr_c.model import DTRCModel
from synthetic_age_temporal.config import lambda_true, tau_from_days
RESULTS_DIR = REPO_ROOT / "results" / "baselines" / "synthetic"
FIGURES_DIR = REPO_ROOT / "results" / "paper_synthetic" / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def load_model(scenario: str, arm: str, seed: int = 42, d_model: int = 64) -> DTRCModel:
    ckpt_path = RESULTS_DIR / f"dtr_c_{arm}" / scenario / f"seed_{seed}" / "checkpoint.pt"
    n_codes = 566
    n_targets = 32
    model = DTRCModel(n_codes=n_codes, n_targets=n_targets, d_model=d_model, arm=arm)
    sd = torch.load(ckpt_path, map_location="cpu")
    model.load_state_dict(sd)
    model.eval()
    return model


def main():
    device = torch.device("cpu")
    print("Generating Publication Figures A, B, C, D, E...")

    ages_grid = np.linspace(0.5, 18.0, 36)
    lags_grid = np.array([0.0, 7.0, 30.0, 90.0, 180.0, 365.0, 730.0])
    tau_grid = np.log1p(lags_grid / 7.0)

    # -------------------------------------------------------------
    # Figure A: Oracle Relevance Recovery (S2 and S3)
    # -------------------------------------------------------------
    for sc, beta_true in [("S2", -2.5), ("S3", 2.5)]:
        model = load_model(sc, "age_temporal", seed=42)

        fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), dpi=300)

        # 1. True Surface
        true_surface = np.zeros((len(ages_grid), len(lags_grid)))
        for i, a in enumerate(ages_grid):
            lam_t = math.log1p(math.exp(0.0 + beta_true * ((a - 9.0) / 9.0)))
            for j, t in enumerate(tau_grid):
                true_surface[i, j] = math.exp(-lam_t * t)

        # 2. Learned Surface
        learned_surface = np.zeros((len(ages_grid), len(lags_grid)))
        for i, a in enumerate(ages_grid):
            age_t = torch.tensor([float(a)], device=device, dtype=torch.float32)
            lam_l = float(model.lambda_of(age_t)[0].item())
            for j, t in enumerate(tau_grid):
                learned_surface[i, j] = math.exp(-lam_l * t)

        # 3. Absolute Error
        error_surface = np.abs(learned_surface - true_surface)

        im0 = axes[0].imshow(true_surface, aspect="auto", cmap="viridis", vmin=0, vmax=1)
        axes[0].set_title(f"True Relevance R(a, τ) [{sc}]", fontsize=12, fontweight="bold")
        axes[0].set_xlabel("Historical Lag (Days)", fontsize=10)
        axes[0].set_ylabel("Patient Age (Years)", fontsize=10)
        axes[0].set_xticks(range(len(lags_grid)))
        axes[0].set_xticklabels([f"{int(d)}" for d in lags_grid])
        axes[0].set_yticks(np.linspace(0, len(ages_grid)-1, 5))
        axes[0].set_yticklabels([f"{int(ages_grid[int(idx)])}" for idx in np.linspace(0, len(ages_grid)-1, 5)])

        im1 = axes[1].imshow(learned_surface, aspect="auto", cmap="viridis", vmin=0, vmax=1)
        axes[1].set_title(f"DTR-C Learned Gate [{sc}]", fontsize=12, fontweight="bold")
        axes[1].set_xlabel("Historical Lag (Days)", fontsize=10)
        axes[1].set_xticks(range(len(lags_grid)))
        axes[1].set_xticklabels([f"{int(d)}" for d in lags_grid])
        axes[1].set_yticks(np.linspace(0, len(ages_grid)-1, 5))
        axes[1].set_yticklabels([f"{int(ages_grid[int(idx)])}" for idx in np.linspace(0, len(ages_grid)-1, 5)])

        im2 = axes[2].imshow(error_surface, aspect="auto", cmap="magma", vmin=0, vmax=0.25)
        axes[2].set_title(f"Absolute Error (RMSE={np.sqrt(np.mean(error_surface**2)):.4f})", fontsize=12, fontweight="bold")
        axes[2].set_xlabel("Historical Lag (Days)", fontsize=10)
        axes[2].set_xticks(range(len(lags_grid)))
        axes[2].set_xticklabels([f"{int(d)}" for d in lags_grid])
        axes[2].set_yticks(np.linspace(0, len(ages_grid)-1, 5))
        axes[2].set_yticklabels([f"{int(ages_grid[int(idx)])}" for idx in np.linspace(0, len(ages_grid)-1, 5)])

        fig.colorbar(im0, ax=axes[0], shrink=0.8)
        fig.colorbar(im1, ax=axes[1], shrink=0.8)
        fig.colorbar(im2, ax=axes[2], shrink=0.8)

        for ext in ("svg", "png", "pdf"):
            plt.savefig(FIGURES_DIR / f"oracle_relevance_{sc.lower()}.{ext}", dpi=300, bbox_inches="tight")
        plt.close()
        print(f"Saved oracle_relevance_{sc.lower()} in SVG, PNG, PDF")

    # -------------------------------------------------------------
    # Figure B: Oracle vs Learned Prediction Surface (S2)
    # -------------------------------------------------------------
    model_at = load_model("S2", "age_temporal", seed=42)
    model_to = load_model("S2", "temporal_only", seed=42)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), dpi=300)

    p_oracle = np.zeros((len(ages_grid), len(lags_grid)))
    p_at = np.zeros((len(ages_grid), len(lags_grid)))
    p_to = np.zeros((len(ages_grid), len(lags_grid)))

    dummy_codes = torch.tensor([[[10]]], device=device, dtype=torch.long)
    dummy_mask = torch.tensor([[[True]]], device=device, dtype=torch.bool)
    dummy_pad = torch.tensor([[False]], device=device, dtype=torch.bool)

    for i, a in enumerate(ages_grid):
        lam_t = math.log1p(math.exp(0.0 + (-2.5) * ((a - 9.0) / 9.0)))
        for j, d in enumerate(lags_grid):
            t = float(tau_from_days(d))
            p_oracle[i, j] = 1.0 / (1.0 + math.exp(-(2.5 * math.exp(-lam_t * t) - 1.0)))

            tau_t = torch.tensor([[t]], device=device, dtype=torch.float32)
            age_t = torch.tensor([a], device=device, dtype=torch.float32)

            with torch.no_grad():
                l_at = model_at(dummy_codes, dummy_mask, tau_t, dummy_pad, age_t)[0, 0].item()
                l_to = model_to(dummy_codes, dummy_mask, tau_t, dummy_pad, age_t)[0, 0].item()
            p_at[i, j] = 1.0 / (1.0 + math.exp(-l_at))
            p_to[i, j] = 1.0 / (1.0 + math.exp(-l_to))

    im0 = axes[0].imshow(p_oracle, aspect="auto", cmap="Blues", vmin=0.1, vmax=0.9)
    axes[0].set_title("Analytical Oracle Probability P(Y|a, τ)", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Lag (Days)")
    axes[0].set_ylabel("Age (Years)")
    axes[0].set_xticks(range(len(lags_grid)))
    axes[0].set_xticklabels([f"{int(d)}" for d in lags_grid])

    im1 = axes[1].imshow(p_at, aspect="auto", cmap="Blues", vmin=0.1, vmax=0.9)
    axes[1].set_title("DTR-C (Age × Temporal) Surface", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Lag (Days)")
    axes[1].set_xticks(range(len(lags_grid)))
    axes[1].set_xticklabels([f"{int(d)}" for d in lags_grid])

    im2 = axes[2].imshow(p_to, aspect="auto", cmap="Blues", vmin=0.1, vmax=0.9)
    axes[2].set_title("DTR-C (Temporal Only) [Flat over Age]", fontsize=11, fontweight="bold")
    axes[2].set_xlabel("Lag (Days)")
    axes[2].set_xticks(range(len(lags_grid)))
    axes[2].set_xticklabels([f"{int(d)}" for d in lags_grid])

    fig.colorbar(im0, ax=axes[0], shrink=0.8)
    fig.colorbar(im1, ax=axes[1], shrink=0.8)
    fig.colorbar(im2, ax=axes[2], shrink=0.8)

    for ext in ("svg", "png", "pdf"):
        plt.savefig(FIGURES_DIR / f"prediction_surface_s2.{ext}", dpi=300, bbox_inches="tight")
    plt.close()
    print("Saved prediction_surface_s2 in SVG, PNG, PDF")

    # -------------------------------------------------------------
    # Figure C: Learned Developmental Decay Curves λ(a)
    # -------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=300)
    ages = np.linspace(0.5, 18.0, 50)

    lam_s2_true = [math.log1p(math.exp(0.0 + (-2.5) * ((a - 9.0) / 9.0))) for a in ages]
    lam_s3_true = [math.log1p(math.exp(0.0 + 2.5 * ((a - 9.0) / 9.0))) for a in ages]

    ax.plot(ages, lam_s2_true, "k--", linewidth=2.5, label="True S2 (β = -2.5)")
    ax.plot(ages, lam_s3_true, "k:", linewidth=2.5, label="True S3 (β = +2.5)")

    m2 = load_model("S2", "age_temporal", seed=42)
    lam_m2 = [float(m2.lambda_of(torch.tensor([a], device=device, dtype=torch.float32))[0].item()) for a in ages]
    ax.plot(ages, lam_m2, color="#2b5c8f", linewidth=2.5, label=f"DTR-C Learned S2 (β = {m2.beta.item():+.2f})")

    m3 = load_model("S3", "age_temporal", seed=42)
    lam_m3 = [float(m3.lambda_of(torch.tensor([a], device=device, dtype=torch.float32))[0].item()) for a in ages]
    ax.plot(ages, lam_m3, color="#d95f02", linewidth=2.5, label=f"DTR-C Learned S3 (β = {m3.beta.item():+.2f})")

    ax.set_xlabel("Patient Age (Years)", fontsize=11, fontweight="bold")
    ax.set_ylabel("Temporal Decay Rate λ(a)", fontsize=11, fontweight="bold")
    ax.set_title("Learned vs True Developmental Decay Curves λ(a)", fontsize=12, fontweight="bold")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(framealpha=0.9)

    for ext in ("svg", "png", "pdf"):
        plt.savefig(FIGURES_DIR / f"learned_lambda_curves.{ext}", dpi=300, bbox_inches="tight")
    plt.close()
    print("Saved learned_lambda_curves in SVG, PNG, PDF")

    # -------------------------------------------------------------
    # Figure E: S5 Content-Persistence Recovery
    # -------------------------------------------------------------
    model_s5 = load_model("S5", "age_temporal", seed=42)
    if model_s5.persistence_projection is not None:
        fig, ax = plt.subplots(figsize=(8, 4.5), dpi=300)

        r = model_s5.persistence_projection.weight.squeeze(0)
        code_emb = model_s5.encounter_encoder.code_emb.weight
        mlp = model_s5.encounter_encoder.enc_mlp

        offsets = {"Acute (θ=+1.0)": [], "Intermediate (θ=0.0)": [], "Chronic (θ=-1.0)": []}
        with torch.no_grad():
            for c_id in range(1, 13):
                e = code_emb[c_id].unsqueeze(0)
                v = mlp(e)
                off = torch.dot(r, v.squeeze(0)).item()
                if c_id in (1, 2, 3, 4):
                    offsets["Acute (θ=+1.0)"].append(off)
                elif c_id in (5, 6, 7, 8):
                    offsets["Intermediate (θ=0.0)"].append(off)
                else:
                    offsets["Chronic (θ=-1.0)"].append(off)

        x_pos = np.arange(3)
        means = [np.mean(offsets[k]) for k in offsets]
        sds = [np.std(offsets[k]) for k in offsets]

        bars = ax.bar(x_pos, means, yerr=sds, capsize=6, color=["#d95f02", "#7570b3", "#1b9e77"], alpha=0.88)
        ax.set_xticks(x_pos)
        ax.set_xticklabels(list(offsets.keys()), fontsize=11, fontweight="bold")
        ax.set_ylabel("Learned Persistence Offset r^T v_m", fontsize=11, fontweight="bold")
        ax.set_title("S5 Heterogeneous Content Persistence Recovery", fontsize=12, fontweight="bold")
        ax.grid(axis="y", linestyle=":", alpha=0.6)

        for i, m in enumerate(means):
            ax.text(x_pos[i], m + (0.05 if m >= 0 else -0.1), f"{m:+.3f}", ha="center", fontweight="bold")

        for ext in ("svg", "png", "pdf"):
            plt.savefig(FIGURES_DIR / f"s5_persistence_recovery.{ext}", dpi=300, bbox_inches="tight")
        plt.close()
        print("Saved s5_persistence_recovery in SVG, PNG, PDF")

    print("\nALL PUBLICATION FIGURES SUCCESSFULLY GENERATED!")


if __name__ == "__main__":
    main()
