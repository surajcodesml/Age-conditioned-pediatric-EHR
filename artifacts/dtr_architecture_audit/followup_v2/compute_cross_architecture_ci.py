"""Compute paired cross-architecture differences (C vs A, C vs B, C vs D) across matched seeds."""
import pandas as pd
import numpy as np
from scipy import stats
from pathlib import Path

csv_path = Path("artifacts/dtr_architecture_audit/followup_v2/architecture_comparison_5seed.csv")
df = pd.read_csv(csv_path)

records = []
scenarios = df["scenario"].unique()

for sc in scenarios:
    sub = df[df["scenario"] == sc]
    c_df = sub[sub["variant"] == "C_content_raw"].set_index("seed")
    
    for comp_var in ["A_global_raw", "B_global_mass", "D_content_mass"]:
        comp_df = sub[sub["variant"] == comp_var].set_index("seed")
        
        # Match seeds
        common_seeds = sorted(list(set(c_df.index).intersection(set(comp_df.index))))
        n = len(common_seeds)
        
        c_at_auroc = c_df.loc[common_seeds, "at_inter_auroc"].values
        comp_at_auroc = comp_df.loc[common_seeds, "at_inter_auroc"].values
        diff_auroc = c_at_auroc - comp_at_auroc
        
        c_at_auprc = c_df.loc[common_seeds, "at_inter_auprc"].values
        comp_at_auprc = comp_df.loc[common_seeds, "at_inter_auprc"].values
        diff_auprc = c_at_auprc - comp_at_auprc

        c_at_bce = c_df.loc[common_seeds, "at_inter_bce"].values
        comp_at_bce = comp_df.loc[common_seeds, "at_inter_bce"].values
        diff_bce = comp_at_bce - c_at_bce  # Positive means C is lower BCE (better)

        # Mechanism differences
        c_rmse = c_df.loc[common_seeds, "surface_rmse"].values
        comp_rmse = comp_df.loc[common_seeds, "surface_rmse"].values
        diff_rmse = comp_rmse - c_rmse  # Positive means C has lower RMSE (better)

        t_crit = stats.t.ppf(0.975, df=n-1)
        
        m_d_auroc = np.mean(diff_auroc)
        s_d_auroc = np.std(diff_auroc, ddof=1)
        se_d_auroc = s_d_auroc / np.sqrt(n)
        ci_auroc = [m_d_auroc - t_crit * se_d_auroc, m_d_auroc + t_crit * se_d_auroc]
        t_stat, p_auroc = stats.ttest_rel(c_at_auroc, comp_at_auroc)

        m_d_auprc = np.mean(diff_auprc)
        s_d_auprc = np.std(diff_auprc, ddof=1)
        se_d_auprc = s_d_auprc / np.sqrt(n)
        ci_auprc = [m_d_auprc - t_crit * se_d_auprc, m_d_auprc + t_crit * se_d_auprc]

        m_d_bce = np.mean(diff_bce)
        s_d_bce = np.std(diff_bce, ddof=1)
        se_d_bce = s_d_bce / np.sqrt(n)
        ci_bce = [m_d_bce - t_crit * se_d_bce, m_d_bce + t_crit * se_d_bce]

        records.append({
            "scenario": sc,
            "comparison": f"C vs {comp_var.split('_')[0]}",
            "comp_variant": comp_var,
            "n": n,
            "diff_auroc_mean": m_d_auroc,
            "diff_auroc_sd": s_d_auroc,
            "ci_auroc_low": ci_auroc[0],
            "ci_auroc_high": ci_auroc[1],
            "p_val_auroc": p_auroc,
            "diff_auprc_mean": m_d_auprc,
            "diff_auprc_sd": s_d_auprc,
            "ci_auprc_low": ci_auprc[0],
            "ci_auprc_high": ci_auprc[1],
            "diff_bce_mean": m_d_bce,
            "diff_bce_sd": s_d_bce,
            "ci_bce_low": ci_bce[0],
            "ci_bce_high": ci_bce[1],
        })

out_df = pd.DataFrame(records)
out_df.to_csv("artifacts/dtr_architecture_audit/followup_v2/cross_architecture_comparison.csv", index=False)
print("Saved cross_architecture_comparison.csv")
print(out_df.to_string())
