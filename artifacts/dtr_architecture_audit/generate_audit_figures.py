"""Generate publication-quality diagnostic figures for the DTR Architecture Audit.

Figures produced:
1. oracle_ladder_progression.png: AUROC / AUPRC across O0-O5 isolating the bottleneck.
2. age_bypass_probes.png: Age decoding R^2 and accuracy across signal vs background vs count.
3. four_condition_shuffle_decomposition.png: Decomposing delta-BCE into gate vs age-head confound.
4. architecture_variants_comparison.png: Variants A, B, C, D across S0-S3.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

AUDIT_DIR = Path(__file__).resolve().parent
FIGURES_DIR = AUDIT_DIR / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def plot_oracle_ladder():
    csv_path = AUDIT_DIR / "oracle_component_results.csv"
    if not csv_path.exists():
        print(f"Skipping oracle ladder plot: {csv_path} not found")
        return
    df = pd.read_csv(csv_path)

    fig, ax = plt.subplots(1, 2, figsize=(14, 5.5), dpi=300)

    stages = df["stage"].tolist()
    labels = [
        "O0: Bayes\nOracle",
        "O1: Gate +\n1-Hot",
        "O2: Gate +\nEnc Enc",
        "O3: Gate + Enc\n+ Relevance",
        "O4: Gate + Enc\n+ Relevance+MLP",
        "O5: Full\nBackground",
    ]
    x = np.arange(len(stages))
    width = 0.35

    # 1. AUROC
    ax[0].bar(x - width/2, df["inter_micro_AUROC"], width, label="Interaction Targets (0-7)", color="#2b5c8f", alpha=0.9)
    ax[0].bar(x + width/2, df["all_micro_AUROC"], width, label="All 32 Targets", color="#b0c4de", alpha=0.9)
    ax[0].axhline(y=df["inter_micro_AUROC"].iloc[0], color="#2b5c8f", linestyle="--", alpha=0.5, label="O0 Inter Ceiling")
    ax[0].set_ylabel("AUROC", fontsize=12, fontweight="bold")
    ax[0].set_title("AUROC across Component Oracle Ladder (O0 - O5)", fontsize=13, fontweight="bold")
    ax[0].set_xticks(x)
    ax[0].set_xticklabels(labels, fontsize=9)
    ax[0].set_ylim(0.5, 1.0)
    ax[0].grid(axis="y", linestyle=":", alpha=0.6)
    ax[0].legend(loc="lower left", framealpha=0.9)

    for i in range(len(x)):
        ax[0].text(x[i] - width/2, df["inter_micro_AUROC"].iloc[i] + 0.01, f"{df['inter_micro_AUROC'].iloc[i]:.3f}", ha="center", fontsize=8, fontweight="bold")
        ax[0].text(x[i] + width/2, df["all_micro_AUROC"].iloc[i] + 0.01, f"{df['all_micro_AUROC'].iloc[i]:.3f}", ha="center", fontsize=8)

    # 2. AUPRC
    ax[1].bar(x - width/2, df["inter_micro_AUPRC"], width, label="Interaction Targets (0-7)", color="#1b7837", alpha=0.9)
    ax[1].bar(x + width/2, df["all_micro_AUPRC"], width, label="All 32 Targets", color="#a6dba0", alpha=0.9)
    ax[1].axhline(y=df["inter_micro_AUPRC"].iloc[0], color="#1b7837", linestyle="--", alpha=0.5, label="O0 Inter Ceiling")
    ax[1].set_ylabel("AUPRC", fontsize=12, fontweight="bold")
    ax[1].set_title("AUPRC across Component Oracle Ladder (O0 - O5)", fontsize=13, fontweight="bold")
    ax[1].set_xticks(x)
    ax[1].set_xticklabels(labels, fontsize=9)
    ax[1].set_ylim(0.3, 1.0)
    ax[1].grid(axis="y", linestyle=":", alpha=0.6)
    ax[1].legend(loc="lower left", framealpha=0.9)

    for i in range(len(x)):
        ax[1].text(x[i] - width/2, df["inter_micro_AUPRC"].iloc[i] + 0.015, f"{df['inter_micro_AUPRC'].iloc[i]:.3f}", ha="center", fontsize=8, fontweight="bold")
        ax[1].text(x[i] + width/2, df["all_micro_AUPRC"].iloc[i] + 0.015, f"{df['all_micro_AUPRC'].iloc[i]:.3f}", ha="center", fontsize=8)

    plt.tight_layout()
    out_path = FIGURES_DIR / "oracle_ladder_progression.png"
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"Saved: {out_path}")


def plot_age_bypass_probes():
    csv_path = AUDIT_DIR / "age_bypass_results.csv"
    if not csv_path.exists():
        print(f"Skipping age bypass plot: {csv_path} not found")
        return
    df = pd.read_csv(csv_path)

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.5), dpi=300)

    # Select representative probe rows
    sub_df = df[
        ((df["history_condition"] == "signal_only") & (df["probe_feature"].isin(["A_mean_enc", "B_content_agg"]))) |
        ((df["history_condition"] == "background_only") & (df["probe_feature"].isin(["B_content_agg", "D_history_length"]))) |
        ((df["history_condition"] == "full") & (df["probe_feature"] == "B_content_agg"))
    ].reset_index(drop=True)

    names = [
        "Signal Enc\n(Mean Pool)",
        "Signal Enc\n(Agg Content)",
        "Clinical Bg\n(Agg Content)",
        "Count Only\n(Bg Enc Count)",
        "Full Enc\n(Signal + Bg)",
    ]
    colors = ["#e7298a", "#ce1256", "#1f78b4", "#ff7f00", "#33a02c"]

    # 1. R^2
    r2_vals = sub_df["age_R2"]
    ax[0].bar(names, r2_vals, color=colors, alpha=0.85, edgecolor="black", linewidth=0.8)
    ax[0].axhline(y=0.0, color="gray", linestyle="-", linewidth=0.8)
    ax[0].set_ylabel(r"$R^2$ Score", fontsize=11, fontweight="bold")
    ax[0].set_title("Age Variance Explained ($R^2$)", fontsize=12, fontweight="bold")
    ax[0].grid(axis="y", linestyle=":", alpha=0.6)
    ax[0].set_ylim(-0.1, 1.0)
    for i, v in enumerate(r2_vals):
        ax[0].text(i, max(v, 0) + 0.03, f"{v:.3f}", ha="center", fontsize=9, fontweight="bold")

    # 2. MAE (Years)
    mae_vals = sub_df["age_MAE_years"]
    ax[1].bar(names, mae_vals, color=colors, alpha=0.85, edgecolor="black", linewidth=0.8)
    ax[1].set_ylabel("Mean Absolute Error (Years)", fontsize=11, fontweight="bold")
    ax[1].set_title("Age Prediction Error (MAE in Years)", fontsize=12, fontweight="bold")
    ax[1].grid(axis="y", linestyle=":", alpha=0.6)
    ax[1].set_ylim(0, 5.0)
    for i, v in enumerate(mae_vals):
        ax[1].text(i, v + 0.1, f"{v:.2f}y", ha="center", fontsize=9, fontweight="bold")

    # 3. Accuracy in Age Band (+/- 1 Year)
    acc_pct = sub_df["age_band_accuracy"] * 100
    ax[2].bar(names, acc_pct, color=colors, alpha=0.85, edgecolor="black", linewidth=0.8)
    ax[2].set_ylabel("Accuracy Within +/- 1 Year (%)", fontsize=11, fontweight="bold")
    ax[2].set_title("Age Band Classification Accuracy", fontsize=12, fontweight="bold")
    ax[2].grid(axis="y", linestyle=":", alpha=0.6)
    ax[2].set_ylim(0, 100)
    for i, v in enumerate(acc_pct):
        ax[2].text(i, v + 2.0, f"{v:.1f}%", ha="center", fontsize=9, fontweight="bold")

    plt.tight_layout()
    out_path = FIGURES_DIR / "age_bypass_probes.png"
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"Saved: {out_path}")


def plot_four_condition_shuffle():
    json_path = AUDIT_DIR / "eval_4_condition_results.json"
    if not json_path.exists():
        print(f"Skipping 4-condition shuffle plot: {json_path} not found")
        return
    with open(json_path) as f:
        data = json.load(f)

    fig, ax = plt.subplots(figsize=(8, 5), dpi=300)

    gate_d = data["delta_bce_gate_only_mean"]
    head_d = data["delta_bce_age_main_only_mean"]
    both_d = data["delta_bce_full_both_mean"]
    sum_d = gate_d + head_d

    conds = [
        "Gate Only\nShuffle",
        "Age-Head Only\nShuffle (Confound)",
        "Sum of Parts\n(Gate + Head)",
        "Both Simultaneously\n(Legacy Shuffled)",
    ]
    deltas = [gate_d, head_d, sum_d, both_d]
    colors = ["#2b5c8f", "#d95f02", "#7570b3", "#e7298a"]

    bars = ax.bar(conds, deltas, color=colors, alpha=0.85, edgecolor="black", linewidth=1.0, width=0.55)
    ax.set_ylabel(r"$\Delta$ BCE Loss (Higher = More Sensitive)", fontsize=11, fontweight="bold")
    ax.set_title("Decomposition of Age-Shuffle Sensitivity on Trained C00 (S2)", fontsize=13, fontweight="bold")
    ax.grid(axis="y", linestyle=":", alpha=0.6)
    ax.set_ylim(0, max(deltas) * 1.25)

    for i, (bar, d) in enumerate(zip(bars, deltas)):
        pct = (d / both_d) * 100
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.0007, f"+{d:.6f}\n({pct:.1f}%)", ha="center", fontsize=9, fontweight="bold")

    ax.text(
        0.5, 0.88,
        "Crucial Finding: ~48% of the legacy 'age sensitivity'\nwas actually shuffling the additive age-main effect head!",
        transform=ax.transAxes, ha="center", fontsize=10,
        bbox=dict(boxstyle="round,pad=0.5", facecolor="#fff2ae", edgecolor="#e6ab02", alpha=0.9),
    )

    plt.tight_layout()
    out_path = FIGURES_DIR / "four_condition_shuffle_decomposition.png"
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"Saved: {out_path}")


def plot_architecture_comparison():
    csv_path = AUDIT_DIR / "architecture_comparison.csv"
    if not csv_path.exists():
        print(f"Skipping architecture comparison plot: {csv_path} not found")
        return
    df = pd.read_csv(csv_path)
    if len(df) == 0:
        return

    scenarios = df["scenario"].unique()
    variants = df["variant"].unique()

    fig, ax = plt.subplots(len(scenarios), 2, figsize=(14, 3.8 * len(scenarios)), dpi=300)
    if len(scenarios) == 1:
        ax = np.expand_dims(ax, axis=0)

    for i, sc in enumerate(scenarios):
        sc_df = df[df["scenario"] == sc]
        var_names = [v.replace("_", "\n") for v in sc_df["variant"]]
        x = np.arange(len(sc_df))
        width = 0.35

        # Column 1: Interaction Targets AUROC (TO vs AT)
        ax[i, 0].bar(x - width/2, sc_df["to_inter_auroc"], width, label="Temporal Only (beta=0)", color="#7570b3", alpha=0.85)
        ax[i, 0].bar(x + width/2, sc_df["at_inter_auroc"], width, label="Age Temporal (Trainable)", color="#1b9e77", alpha=0.85)
        ax[i, 0].set_ylabel("Interaction AUROC", fontsize=10, fontweight="bold")
        ax[i, 0].set_title(f"Scenario {sc}: Interaction AUROC (Targets 0-7)", fontsize=11, fontweight="bold")
        ax[i, 0].set_xticks(x)
        ax[i, 0].set_xticklabels(var_names, fontsize=8)
        ax[i, 0].set_ylim(0.5, 1.0)
        ax[i, 0].grid(axis="y", linestyle=":", alpha=0.6)
        ax[i, 0].legend(loc="lower left", fontsize=8)

        # Column 2: Learned Beta vs True Beta
        ax[i, 1].bar(x, sc_df["learned_beta"], color="#d95f02", alpha=0.85, width=0.5, label="Learned beta")
        true_beta = sc_df["beta_true"].iloc[0]
        ax[i, 1].axhline(y=true_beta, color="black", linestyle="--", linewidth=1.2, label=f"True beta ({true_beta:+.1f})")
        ax[i, 1].set_ylabel("Learned Beta", fontsize=10, fontweight="bold")
        ax[i, 1].set_title(f"Scenario {sc}: Learned Beta vs Ground Truth", fontsize=11, fontweight="bold")
        ax[i, 1].set_xticks(x)
        ax[i, 1].set_xticklabels(var_names, fontsize=8)
        ax[i, 1].grid(axis="y", linestyle=":", alpha=0.6)
        ax[i, 1].legend(loc="best", fontsize=8)

    plt.tight_layout()
    out_path = FIGURES_DIR / "architecture_variants_comparison.png"
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"Saved: {out_path}")


def main():
    plot_oracle_ladder()
    plot_age_bypass_probes()
    plot_four_condition_shuffle()
    plot_architecture_comparison()


if __name__ == "__main__":
    main()
