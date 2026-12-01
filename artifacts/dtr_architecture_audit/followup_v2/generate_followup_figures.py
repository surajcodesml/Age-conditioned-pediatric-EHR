"""Generate publication-quality diagnostic figures for DTR Audit Follow-up (v2).

Produces:
1. figures/step0_gradient_dynamics.png:
   - Gradient norms by module and % zero-grad parameter tensors dropping from 80% to 0% at Step 1
   - Loss trajectories and beta evolution across zero-init, small Gaussian, and standard PyTorch
2. figures/gradient_interference_decomposition.png:
   - Exact mathematical decomposition of grad_beta by target group (interaction vs non-interaction)
   - Opposing gradient signs and cancellation ratio over training steps
3. figures/supervision_regimes_comparison.png:
   - beta recovery across G0, G1, G2, G3 on S0, S1, S2, S3
   - Restoration of true beta (-2.24 vs -2.5) and doubling of gate reliance under G1
4. figures/age_bypass_functional_evidence.png:
   - Clinical content age probe R^2 (-0.0059 signal-only vs 0.7931 full background)
   - Gate-only shuffle delta-BCE attenuation (0.2486 -> 0.1143)
   - Counterfactual age prediction curves vs oracle decay
5. figures/aggregation_history_length_robustness.png:
   - Gradient sensitivity to acute clinical signal as history length increases (0 to 80 background encounters)
   - Raw additive (stable) vs weighted mean / mass-aware (71-fold dilution)
6. figures/isolated_oracle_components.png:
   - Isolated component substitution from Full Learned Baseline to Bayes Ceiling
"""
from __future__ import annotations

import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

AUDIT_DIR = Path(__file__).resolve().parent
FIGURES_DIR = AUDIT_DIR / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# Styling
plt.rcParams["font.sans-serif"] = "DejaVu Sans"
plt.rcParams["font.family"] = "sans-serif"


def plot_step0_dynamics():
    csv_path = AUDIT_DIR / "step0_dynamics_audit.csv"
    if not csv_path.exists():
        return
    df = pd.read_csv(csv_path)

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5), dpi=300)

    # 1. % Zero-Grad Tensors over Steps
    for init in df["init_scheme"].unique():
        sub = df[df["init_scheme"] == init]
        axes[0].plot(sub["step"], sub["pct_zero_tensors"], marker="o", label=init, linewidth=2)
    axes[0].set_xlabel("Optimization Step", fontsize=11, fontweight="bold")
    axes[0].set_ylabel("% Tensors with Zero Gradient", fontsize=11, fontweight="bold")
    axes[0].set_title("Step-0 Gradient Unblocking Dynamics", fontsize=12, fontweight="bold")
    axes[0].grid(True, linestyle=":", alpha=0.6)
    axes[0].legend(framealpha=0.9)

    # 2. History-Head Final Layer Grad Norm vs Encoder Grad Norm
    for init in df["init_scheme"].unique():
        sub = df[df["init_scheme"] == init]
        axes[1].plot(sub["step"], sub["grad_history_head_last"], marker="s", label=f"{init} (W_last)", linewidth=1.5)
    axes[1].set_xlabel("Optimization Step", fontsize=11, fontweight="bold")
    axes[1].set_ylabel("Gradient Norm ||dL/dW||", fontsize=11, fontweight="bold")
    axes[1].set_title("dL/dW_last is Non-Zero at Step 0", fontsize=12, fontweight="bold")
    axes[1].grid(True, linestyle=":", alpha=0.6)
    axes[1].legend(fontsize=8, framealpha=0.9)

    # 3. Train Loss Trajectory
    for init in df["init_scheme"].unique():
        sub = df[df["init_scheme"] == init]
        axes[2].plot(sub["step"], sub["train_loss"], marker="^", label=init, linewidth=2)
    axes[2].set_xlabel("Optimization Step", fontsize=11, fontweight="bold")
    axes[2].set_ylabel("Train BCE Loss", fontsize=11, fontweight="bold")
    axes[2].set_title("Loss Convergence (Step 0 to 100)", fontsize=12, fontweight="bold")
    axes[2].grid(True, linestyle=":", alpha=0.6)
    axes[2].legend(framealpha=0.9)

    plt.tight_layout()
    out = FIGURES_DIR / "step0_gradient_dynamics.png"
    plt.savefig(out, dpi=300)
    plt.close()
    print(f"Saved: {out}")


def plot_gradient_interference():
    csv_path = AUDIT_DIR / "gradient_interference.csv"
    if not csv_path.exists():
        return
    df = pd.read_csv(csv_path)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5), dpi=300)

    # 1. Target Group Gradients into Beta
    steps = df["step"]
    axes[0].plot(steps, df["grad_beta_interaction"], marker="o", color="#d95f02", linewidth=2.5, label="Interaction Targets (n=8)")
    axes[0].plot(steps, df["grad_beta_temporal"], marker="s", color="#7570b3", linewidth=1.5, label="Temporal-only Targets (n=6)")
    axes[0].plot(steps, df["grad_beta_content"], marker="^", color="#1b9e77", linewidth=1.5, label="Content-only Targets (n=6)")
    axes[0].plot(steps, df["grad_beta_null"], marker="d", color="#666666", linewidth=1.5, label="Null Targets (n=6)")
    axes[0].axhline(0, color="black", linestyle="--", alpha=0.5)
    axes[0].set_xlabel("Optimization Step", fontsize=11, fontweight="bold")
    axes[0].set_ylabel("Gradient into Beta (dL/dβ)", fontsize=11, fontweight="bold")
    axes[0].set_title("Target-Group Gradient Conflict into Beta", fontsize=12, fontweight="bold")
    axes[0].grid(True, linestyle=":", alpha=0.6)
    axes[0].legend(framealpha=0.9)

    # 2. Cancellation Ratio
    axes[1].plot(steps, df["cancellation_ratio"], marker="o", color="#e7298a", linewidth=2.5)
    axes[1].axhline(1.0, color="gray", linestyle="--", label="No Cancellation (Ratio = 1.0)")
    axes[1].set_xlabel("Optimization Step", fontsize=11, fontweight="bold")
    axes[1].set_ylabel("Cancellation Ratio (|Σ g| / Σ |g|)", fontsize=11, fontweight="bold")
    axes[1].set_title("Severe Gradient Cancellation (< 0.15) over Training", fontsize=12, fontweight="bold")
    axes[1].set_ylim(0.0, 1.05)
    axes[1].grid(True, linestyle=":", alpha=0.6)
    axes[1].legend(framealpha=0.9)

    plt.tight_layout()
    out = FIGURES_DIR / "gradient_interference_decomposition.png"
    plt.savefig(out, dpi=300)
    plt.close()
    print(f"Saved: {out}")


def plot_supervision_regimes():
    csv_path = AUDIT_DIR / "optimization_comparison.csv"
    if not csv_path.exists():
        return
    df = pd.read_csv(csv_path)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2), dpi=300)

    # Filter S2 and S3 (the interaction scenarios)
    sub_s2 = df[df["scenario"] == "S2"]
    sub_s3 = df[df["scenario"] == "S3"]

    regimes = ["G0", "G1", "G2", "G3"]
    labels = ["G0: All 32\nTargets", "G1: Inter Only\n(8 Targets)", "G2: Group\nBalanced", "G3: Staged\nOpt"]
    x = np.arange(len(regimes))
    width = 0.35

    # 1. Beta Recovery
    beta_s2 = [sub_s2[sub_s2["regime"] == r]["learned_beta"].iloc[0] for r in regimes]
    beta_s3 = [sub_s3[sub_s3["regime"] == r]["learned_beta"].iloc[0] for r in regimes]

    axes[0].bar(x - width/2, beta_s2, width, label="S2 (True β = -2.5)", color="#2b5c8f", alpha=0.9)
    axes[0].bar(x + width/2, beta_s3, width, label="S3 (True β = +2.5)", color="#d95f02", alpha=0.9)
    axes[0].axhline(-2.5, color="#2b5c8f", linestyle="--", alpha=0.6, label="S2 True β")
    axes[0].axhline(2.5, color="#d95f02", linestyle="--", alpha=0.6, label="S3 True β")
    axes[0].axhline(0, color="black", linestyle="-", alpha=0.3)
    axes[0].set_ylabel("Learned Beta (β)", fontsize=11, fontweight="bold")
    axes[0].set_title("Beta Recovery across Supervision Regimes", fontsize=12, fontweight="bold")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=10)
    axes[0].grid(axis="y", linestyle=":", alpha=0.6)
    axes[0].legend(loc="lower right", framealpha=0.9)

    for i in range(len(x)):
        axes[0].text(x[i] - width/2, beta_s2[i] - 0.25 if beta_s2[i] < 0 else beta_s2[i] + 0.1, f"{beta_s2[i]:+.2f}", ha="center", fontsize=9, fontweight="bold")
        axes[0].text(x[i] + width/2, beta_s3[i] + 0.1 if beta_s3[i] > 0 else beta_s3[i] - 0.25, f"{beta_s3[i]:+.2f}", ha="center", fontsize=9, fontweight="bold")

    # 2. Gate-Only Shuffle Delta-BCE
    shuf_s2 = [sub_s2[sub_s2["regime"] == r]["delta_bce_gate_shuf"].iloc[0] for r in regimes]
    shuf_s3 = [sub_s3[sub_s3["regime"] == r]["delta_bce_gate_shuf"].iloc[0] for r in regimes]

    axes[1].bar(x - width/2, shuf_s2, width, label="S2 Gate Shuffle ΔBCE", color="#2b5c8f", alpha=0.9)
    axes[1].bar(x + width/2, shuf_s3, width, label="S3 Gate Shuffle ΔBCE", color="#d95f02", alpha=0.9)
    axes[1].set_ylabel("Gate-Only Shuffle ΔBCE (Sensitivity)", fontsize=11, fontweight="bold")
    axes[1].set_title("Functional Gate Reliance Doubles under G1", fontsize=12, fontweight="bold")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, fontsize=10)
    axes[1].grid(axis="y", linestyle=":", alpha=0.6)
    axes[1].legend(loc="upper right", framealpha=0.9)

    for i in range(len(x)):
        axes[1].text(x[i] - width/2, shuf_s2[i] + 0.008, f"+{shuf_s2[i]:.3f}", ha="center", fontsize=9, fontweight="bold")
        axes[1].text(x[i] + width/2, shuf_s3[i] + 0.008, f"+{shuf_s3[i]:.3f}", ha="center", fontsize=9, fontweight="bold")

    plt.tight_layout()
    out = FIGURES_DIR / "supervision_regimes_comparison.png"
    plt.savefig(out, dpi=300)
    plt.close()
    print(f"Saved: {out}")


def plot_age_bypass_functional():
    csv_path = AUDIT_DIR / "age_bypass_functional.csv"
    if not csv_path.exists():
        return
    df = pd.read_csv(csv_path)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5), dpi=300)

    # 1. Content Age Probe R^2 & Gate Reliance Drop
    x = np.arange(2)
    width = 0.35

    s2_sig = df[(df["scenario"] == "S2") & (df["variant"] == "signal_only")].iloc[0]
    s2_full = df[(df["scenario"] == "S2") & (df["variant"] == "full_background")].iloc[0]

    r2_vals = [s2_sig["age_probe_r2"], s2_full["age_probe_r2"]]
    shuf_vals = [s2_sig["delta_bce_gate_shuf"], s2_full["delta_bce_gate_shuf"]]

    ax0_twin = axes[0].twinx()
    b1 = axes[0].bar(x - width/2, r2_vals, width, label="Age Probe R²", color="#7570b3", alpha=0.85)
    b2 = ax0_twin.bar(x + width/2, shuf_vals, width, label="Gate Shuffle ΔBCE", color="#1b9e77", alpha=0.85)

    axes[0].set_ylabel("Content Age-Probe R²", color="#7570b3", fontsize=11, fontweight="bold")
    ax0_twin.set_ylabel("Gate Shuffle ΔBCE (Functional Reliance)", color="#1b9e77", fontsize=11, fontweight="bold")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(["Signal-Only\n(Zero Implicit Age)", "Full Background\n(Strong Implicit Age)"], fontsize=11)
    axes[0].set_title("Implicit Age vs Gate Reliance (S2)", fontsize=12, fontweight="bold")
    axes[0].set_ylim(-0.1, 1.0)
    ax0_twin.set_ylim(0.0, 0.30)
    axes[0].grid(axis="y", linestyle=":", alpha=0.5)

    # 2. Counterfactual Age Intervention Curves
    cf_ages = [2.0, 5.0, 9.0, 13.0, 16.0]
    preds_sig = json.loads(s2_sig["cf_model_preds"])
    preds_full = json.loads(s2_full["cf_model_preds"])

    axes[1].plot(cf_ages, preds_sig, marker="o", linewidth=2.5, color="#2b5c8f", label="Signal-Only (Follows True Dynamic Range)")
    axes[1].plot(cf_ages, preds_full, marker="s", linewidth=2.5, color="#d95f02", label="Full Background (Attenuated Range)")
    axes[1].set_xlabel("Intervened Patient Age (Years)", fontsize=11, fontweight="bold")
    axes[1].set_ylabel("Predicted Interaction Probability", fontsize=11, fontweight="bold")
    axes[1].set_title("Counterfactual Age Interventions on History", fontsize=12, fontweight="bold")
    axes[1].grid(True, linestyle=":", alpha=0.6)
    axes[1].legend(framealpha=0.9)

    plt.tight_layout()
    out = FIGURES_DIR / "age_bypass_functional_evidence.png"
    plt.savefig(out, dpi=300)
    plt.close()
    print(f"Saved: {out}")


def plot_aggregation_robustness():
    csv_path = AUDIT_DIR / "aggregation_robustness.csv"
    if not csv_path.exists():
        return
    df = pd.read_csv(csv_path)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5), dpi=300)

    # 1 Signal event across background lengths
    sub1 = df[df["n_signals"] == 1]

    for var, color in [("A_global_raw", "#2b5c8f"), ("C_content_raw", "#1b9e77"), ("D_content_mass", "#d95f02")]:
        v_sub = sub1[sub1["variant"] == var]
        axes[0].plot(v_sub["n_background"], v_sub["signal_grad_sensitivity"], marker="o", label=var, color=color, linewidth=2.5)
        axes[1].plot(v_sub["n_background"], v_sub["logit_output"], marker="s", label=var, color=color, linewidth=2)

    axes[0].set_xlabel("Number of Irrelevant Background Encounters", fontsize=11, fontweight="bold")
    axes[0].set_ylabel("Gradient Sensitivity ||dL/dv_sig||", fontsize=11, fontweight="bold")
    axes[0].set_title("Gradient Dilution: Raw Additive vs Weighted Mean (D)", fontsize=12, fontweight="bold")
    axes[0].grid(True, linestyle=":", alpha=0.6)
    axes[0].legend(framealpha=0.9)

    axes[1].set_xlabel("Number of Irrelevant Background Encounters", fontsize=11, fontweight="bold")
    axes[1].set_ylabel("Logit Output", fontsize=11, fontweight="bold")
    axes[1].set_title("Output Scaling with History Length", fontsize=12, fontweight="bold")
    axes[1].grid(True, linestyle=":", alpha=0.6)
    axes[1].legend(framealpha=0.9)

    plt.tight_layout()
    out = FIGURES_DIR / "aggregation_history_length_robustness.png"
    plt.savefig(out, dpi=300)
    plt.close()
    print(f"Saved: {out}")


def plot_isolated_oracle_components():
    csv_path = AUDIT_DIR / "oracle_component_validation.csv"
    if not csv_path.exists():
        return
    df = pd.read_csv(csv_path)

    fig, ax = plt.subplots(figsize=(10, 5), dpi=300)

    stages = df["stage"].tolist()
    labels = [
        "1. Full Baseline\n(Learned All)",
        "2. True Gate\n(Init)",
        "3. True Gate\n(Eval Sub)",
        "4. Uniform\nRelevance",
        "5. Linear\nReadout",
        "6. Signal Only\n(No BG)",
    ]
    x = np.arange(len(stages))
    width = 0.5

    bars = ax.bar(x, df["inter_auroc"], width, color=["#2b5c8f", "#1b7837", "#e7298a", "#7570b3", "#d95f02", "#1b9e77"], alpha=0.88)
    ax.axhline(df["inter_auroc"].iloc[0], color="gray", linestyle="--", label="Baseline AUROC (0.9199)")
    ax.set_ylabel("Interaction-Target AUROC", fontsize=12, fontweight="bold")
    ax.set_title("Isolated One-at-a-Time Component Substitution on S2", fontsize=13, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylim(0.88, 0.94)
    ax.grid(axis="y", linestyle=":", alpha=0.6)
    ax.legend(loc="lower left", framealpha=0.9)

    for i in range(len(x)):
        val = df["inter_auroc"].iloc[i]
        diff = val - df["inter_auroc"].iloc[0]
        ax.text(x[i], val + 0.0015, f"{val:.4f}\n({diff:+.4f})", ha="center", fontsize=8.5, fontweight="bold")

    plt.tight_layout()
    out = FIGURES_DIR / "isolated_oracle_components.png"
    plt.savefig(out, dpi=300)
    plt.close()
    print(f"Saved: {out}")


if __name__ == "__main__":
    plot_step0_dynamics()
    plot_gradient_interference()
    plot_supervision_regimes()
    plot_age_bypass_functional()
    plot_aggregation_robustness()
    plot_isolated_oracle_components()
