#!/usr/bin/env python3
"""Plot `fig:synthetic_mechanism` from cached artifacts in `artifacts/fig_synthetic_mechanism/`.

Reads only cached artifacts (.npy, .csv, .json) and imports no model or training code.
Outputs:
  - figures/pdf/fig_synthetic_mechanism.pdf
  - figures/png/fig_synthetic_mechanism.png
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
ARTIFACT_DIR = REPO_ROOT / "artifacts" / "fig_synthetic_mechanism"
PDF_OUT = REPO_ROOT / "figures" / "pdf" / "fig_synthetic_mechanism.pdf"
PNG_OUT = REPO_ROOT / "figures" / "png" / "fig_synthetic_mechanism.png"

# Colors matching figures/scripts/_paper_style.py (old Fig. 2 script)
C_BLUE = "#2B6CB0"
C_ACCENT = "#C05621"
C_GRAY = "#718096"


def apply_ieee_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 7.5,
            "axes.labelsize": 8,
            "axes.titlesize": 8,
            "legend.fontsize": 7,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.grid": False,
        }
    )


def _midpoint_edges(centers: np.ndarray) -> np.ndarray:
    """Compute cell edges at midpoints between 1D bin centers."""
    c = np.asarray(centers, dtype=np.float64)
    if len(c) == 1:
        return np.array([c[0] - 0.5, c[0] + 0.5])
    mids = 0.5 * (c[:-1] + c[1:])
    first = c[0] - 0.5 * (c[1] - c[0])
    last = c[-1] + 0.5 * (c[-1] - c[-2])
    return np.concatenate([[first], mids, [last]])


def _format_lag_ticks(lags_days: np.ndarray) -> list[str]:
    labs = []
    for d in lags_days:
        v = float(d)
        if abs(v) < 1e-9:
            labs.append("0")
        elif abs(v - 365.0) < 1.0:
            labs.append("1y")
        elif abs(v - 730.0) < 1.0:
            labs.append("2y")
        else:
            labs.append(str(int(round(v))))
    return labs


def _render_unavailable(ax: plt.Axes, title: str, reason: str) -> None:
    ax.set_title(title, fontsize=8, pad=4)
    ax.text(
        0.5,
        0.5,
        f"data unavailable: {reason}",
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=7,
        color="#4A5568",
        wrap=True,
    )
    ax.set_xticks([])
    ax.set_yticks([])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-dir", type=Path, default=ARTIFACT_DIR)
    parser.add_argument("--scale", choices=("prob", "logit"), default=None)
    parser.add_argument("--draft", action="store_true", help="Stamp 'placeholder data' note")
    args = parser.parse_args()

    apply_ieee_style()
    adir = args.artifact_dir

    summary_path = adir / "summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    scale = args.scale or summary.get("provenance", {}).get("scale", "prob")

    fig = plt.figure(figsize=(7.16, 3.9), constrained_layout=True)
    outer = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.02], hspace=0.14)

    # Top row: 4 heatmaps + 1 narrow shared colourbar
    top_gs = outer[0].subgridspec(1, 5, width_ratios=[1.0, 1.0, 1.0, 1.0, 0.055], wspace=0.09)
    ax_hm = [fig.add_subplot(top_gs[0, i]) for i in range(4)]
    cax = fig.add_subplot(top_gs[0, 4])

    # Bottom row: E and F, each spanning half width
    bot_gs = outer[1].subgridspec(1, 2, wspace=0.22)
    ax_e = fig.add_subplot(bot_gs[0, 0])
    ax_f = fig.add_subplot(bot_gs[0, 1])

    # ------------------------------------------------------------------
    # Panels A-D: Interaction heatmaps (age x log lag)
    # ------------------------------------------------------------------
    panel_specs = [
        ("oracle", "(A) Oracle"),
        ("dtr", "(B) DTR"),
        ("cehrbert", "(C) CEHR-BERT"),
        ("motor", "(D) MOTOR"),
    ]
    loaded_I: dict[str, np.ndarray] = {}
    missing_reasons: dict[str, str] = {}
    for key, _ in panel_specs:
        p = adir / f"surface_I_{key}.npy"
        if p.exists():
            loaded_I[key] = np.load(p)
        else:
            missing_reasons[key] = f"missing {p.name}"

    grid_info = summary.get("provenance", {}).get("grid", {})
    ages = np.asarray(grid_info.get("ages", list(range(19))), dtype=np.float64)
    lags_days = np.asarray(
        grid_info.get("lags_days", [0.0, 7.0, 30.0, 90.0, 180.0, 365.0, 730.0]),
        dtype=np.float64,
    )
    tau = np.log1p(lags_days / 7.0)
    tau_edges = _midpoint_edges(tau)
    age_edges = _midpoint_edges(ages)

    if loaded_I:
        vlim = max(float(np.max(np.abs(arr))) for arr in loaded_I.values())
        vlim = max(vlim, 1e-6)
        vmin, vmax = -vlim, vlim
    else:
        vmin, vmax = -0.1, 0.1

    mappable = None
    clim_list = []
    lag_labels = _format_lag_ticks(lags_days)
    age_ticks = [0, 3, 6, 9, 12, 15, 18]

    for idx, (key, title) in enumerate(panel_specs):
        ax = ax_hm[idx]
        if key not in loaded_I:
            _render_unavailable(ax, title, missing_reasons[key])
            continue
        I_mat = loaded_I[key]
        mesh = ax.pcolormesh(
            tau_edges,
            age_edges,
            I_mat,
            cmap="RdBu_r",
            vmin=vmin,
            vmax=vmax,
            shading="flat",
            rasterized=True,
        )
        clim_list.append(mesh.get_clim())
        if mappable is None:
            mappable = mesh

        ax.set_title(title, fontsize=8, pad=4)
        ax.set_xticks(tau)
        ax.set_xticklabels(lag_labels, fontsize=6.0)
        ax.set_xlabel("Lag (log scale)", fontsize=8)
        ax.set_yticks(age_ticks)
        ax.set_xlim(tau_edges[0], tau_edges[-1])
        ax.set_ylim(age_edges[0], age_edges[-1])
        ax.spines["top"].set_visible(True)
        ax.spines["right"].set_visible(True)
        ax.tick_params(axis="both", labelsize=7, length=2.5)
        if idx == 0:
            ax.set_yticklabels([str(a) for a in age_ticks], fontsize=7)
            ax.set_ylabel("Age (years)", fontsize=8)
        else:
            ax.set_yticklabels([])

    if len(clim_list) > 1:
        for c in clim_list[1:]:
            assert np.allclose(c, clim_list[0]), f"Colour limits mismatch across A-D: {clim_list}"

    if mappable is not None:
        cbar = fig.colorbar(mappable, cax=cax)
        cbar.ax.tick_params(labelsize=7, length=2.5)
        if scale == "logit":
            cbar.set_label(r"Interaction component of logit $\hat{y}(a, \tau)$", fontsize=7.5)
        else:
            cbar.set_label(r"Interaction component of $\hat{p}(y \mid a, \tau)$", fontsize=7.5)
    else:
        cax.axis("off")

    # ------------------------------------------------------------------
    # Panels E & F: Beta sweep and Functional interventions
    # ------------------------------------------------------------------
    sweep_csv = adir / "sweep_runs.csv"
    if not sweep_csv.exists():
        _render_unavailable(ax_e, "(E) Recovery of β", "missing sweep_runs.csv")
        _render_unavailable(ax_f, "(F) Functional interventions", "missing sweep_runs.csv")
    else:
        df = pd.read_csv(sweep_csv)
        grouped = df.groupby("beta_star", as_index=False).agg(
            beta_hat_mean=("beta_hat", "mean"),
            beta_hat_sd=("beta_hat", "std"),
            shuf_mean=("dBCE_shuffle", "mean"),
            shuf_sd=("dBCE_shuffle", "std"),
            b0_mean=("dBCE_beta0", "mean"),
            b0_sd=("dBCE_beta0", "std"),
        ).sort_values("beta_star")

        x = grouped["beta_star"].to_numpy()

        # Panel E: Recovery of beta
        ax_e.axhline(0.0, color="#CBD5E0", lw=0.7, zorder=0)
        ax_e.axvline(0.0, color="#CBD5E0", lw=0.7, zorder=0)
        ax_e.plot([-3.0, 3.0], [-3.0, 3.0], linestyle="--", color="#4A5568", lw=1.0, label="Identity", zorder=1)
        ax_e.errorbar(
            x,
            grouped["beta_hat_mean"],
            yerr=grouped["beta_hat_sd"].fillna(0.0),
            fmt="o-",
            color=C_BLUE,
            markersize=4,
            lw=1.2,
            capsize=2.5,
            elinewidth=0.9,
            label=r"DTR $\hat{\beta}$ (mean $\pm$ s.d.)",
            zorder=3,
        )
        ax_e.set_xlim(-3.0, 3.0)
        ax_e.set_ylim(-3.0, 3.0)
        ax_e.set_xticks([-2.5, -1.5, -0.75, 0.0, 0.75, 1.5, 2.5])
        ax_e.set_xticklabels(["-2.5", "-1.5", "-0.75", "0", "0.75", "1.5", "2.5"], fontsize=6.8)
        ax_e.set_yticks([-3, -2, -1, 0, 1, 2, 3])
        ax_e.set_xlabel(r"Planted $\beta^*$", fontsize=8)
        ax_e.set_ylabel(r"Learned $\hat{\beta}$", fontsize=8)
        ax_e.set_title(r"(E) Recovery of $\beta$", fontsize=8, pad=4)
        ax_e.legend(frameon=False, loc="upper left", fontsize=7)

        # Panel F: Functional interventions
        ax_f.axhline(0.0, color="#CBD5E0", lw=0.7, zorder=0)
        null_band = (
            summary.get("sweep_ef", {})
            .get("null_bands_beta0", {})
            .get("pooled_q025_q975", None)
        )
        if null_band is not None and len(null_band) == 2:
            lo, hi = float(null_band[0]), float(null_band[1])
            ax_f.axhspan(
                lo,
                hi,
                color="#A0AEC0",
                alpha=0.35,
                zorder=1,
                label=r"$\beta^*=0$ null 95% range",
            )

        ax_f.errorbar(
            x,
            grouped["shuf_mean"],
            yerr=grouped["shuf_sd"].fillna(0.0),
            fmt="o-",
            color=C_BLUE,
            markersize=4,
            lw=1.2,
            capsize=2.5,
            elinewidth=0.9,
            label="Gate-only age shuffle",
            zorder=3,
        )
        ax_f.errorbar(
            x,
            grouped["b0_mean"],
            yerr=grouped["b0_sd"].fillna(0.0),
            fmt="s--",
            color=C_ACCENT,
            markersize=3.8,
            lw=1.2,
            capsize=2.5,
            elinewidth=0.9,
            label=r"$\beta = 0$",
            zorder=3,
        )
        ax_f.set_xlim(-2.85, 2.85)
        ax_f.set_xticks([-2.5, -1.5, -0.75, 0.0, 0.75, 1.5, 2.5])
        ax_f.set_xticklabels(["-2.5", "-1.5", "-0.75", "0", "0.75", "1.5", "2.5"], fontsize=6.8)
        ax_f.set_xlabel(r"Planted $\beta^*$", fontsize=8)
        ax_f.set_ylabel(r"$\Delta\mathrm{BCE}$", fontsize=8)
        ax_f.set_title("(F) Functional interventions", fontsize=8, pad=4)
        ax_f.legend(frameon=False, loc="upper center", fontsize=6.8)

    if args.draft:
        fig.text(
            0.995,
            -0.015,
            "placeholder data",
            ha="right",
            va="top",
            fontsize=6.5,
            color="#718096",
            style="italic",
        )

    PDF_OUT.parent.mkdir(parents=True, exist_ok=True)
    PNG_OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(PDF_OUT, bbox_inches="tight")
    fig.savefig(PNG_OUT, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {PDF_OUT}")
    print(f"Wrote {PNG_OUT}")


if __name__ == "__main__":
    main()
