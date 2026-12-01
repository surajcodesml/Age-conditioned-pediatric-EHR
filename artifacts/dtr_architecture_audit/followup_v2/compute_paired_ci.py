"""Compute mean, standard deviation, and paired 95% confidence intervals for 5-seed architecture comparison."""
import pandas as pd
import numpy as np
from scipy import stats
from pathlib import Path

csv_path = Path("artifacts/dtr_architecture_audit/followup_v2/architecture_comparison_5seed.csv")
df = pd.read_csv(csv_path)

records = []
for (scenario, variant), group in df.groupby(["scenario", "variant"], sort=False):
    n = len(group)
    to_auroc_mean = group["to_inter_auroc"].mean()
    to_auroc_sd = group["to_inter_auroc"].std()
    
    at_auroc_mean = group["at_inter_auroc"].mean()
    at_auroc_sd = group["at_inter_auroc"].std()
    
    # Paired differences: AT - TO
    d_auroc = group["gain_inter_auroc"].values
    mean_d_auroc = np.mean(d_auroc)
    sd_d_auroc = np.std(d_auroc, ddof=1) if n > 1 else 0.0
    se_d_auroc = sd_d_auroc / np.sqrt(n) if n > 1 else 0.0
    
    d_auprc = group["gain_inter_auprc"].values
    mean_d_auprc = np.mean(d_auprc)
    sd_d_auprc = np.std(d_auprc, ddof=1) if n > 1 else 0.0
    se_d_auprc = sd_d_auprc / np.sqrt(n) if n > 1 else 0.0

    d_bce = group["gain_inter_bce"].values
    mean_d_bce = np.mean(d_bce)
    sd_d_bce = np.std(d_bce, ddof=1) if n > 1 else 0.0
    se_d_bce = sd_d_bce / np.sqrt(n) if n > 1 else 0.0

    beta_vals = group["learned_beta"].values
    mean_beta = np.mean(beta_vals)
    sd_beta = np.std(beta_vals, ddof=1) if n > 1 else 0.0

    shuf_vals = group["delta_bce_gate_shuf"].values
    mean_shuf = np.mean(shuf_vals)
    sd_shuf = np.std(shuf_vals, ddof=1) if n > 1 else 0.0

    rmse_vals = group["surface_rmse"].values
    mean_rmse = np.mean(rmse_vals)
    sd_rmse = np.std(rmse_vals, ddof=1) if n > 1 else 0.0

    # 95% CI for paired difference using t-distribution
    if n > 1:
        t_crit = stats.t.ppf(0.975, df=n-1)
        ci_auroc_low = mean_d_auroc - t_crit * se_d_auroc
        ci_auroc_high = mean_d_auroc + t_crit * se_d_auroc
        
        ci_auprc_low = mean_d_auprc - t_crit * se_d_auprc
        ci_auprc_high = mean_d_auprc + t_crit * se_d_auprc

        ci_bce_low = mean_d_bce - t_crit * se_d_bce
        ci_bce_high = mean_d_bce + t_crit * se_d_bce

        t_stat, p_val = stats.ttest_rel(group["at_inter_auroc"], group["to_inter_auroc"])
    else:
        ci_auroc_low, ci_auroc_high = mean_d_auroc, mean_d_auroc
        ci_auprc_low, ci_auprc_high = mean_d_auprc, mean_d_auprc
        ci_bce_low, ci_bce_high = mean_d_bce, mean_d_bce
        p_val = 1.0

    records.append({
        "scenario": scenario,
        "variant": variant,
        "n": n,
        "beta_true": group["beta_true"].iloc[0],
        "beta_mean": mean_beta,
        "beta_sd": sd_beta,
        "to_auroc_mean": to_auroc_mean,
        "to_auroc_sd": to_auroc_sd,
        "at_auroc_mean": at_auroc_mean,
        "at_auroc_sd": at_auroc_sd,
        "d_auroc_mean": mean_d_auroc,
        "d_auroc_sd": sd_d_auroc,
        "ci_auroc_low": ci_auroc_low,
        "ci_auroc_high": ci_auroc_high,
        "d_auprc_mean": mean_d_auprc,
        "d_auprc_sd": sd_d_auprc,
        "ci_auprc_low": ci_auprc_low,
        "ci_auprc_high": ci_auprc_high,
        "d_bce_mean": mean_d_bce,
        "d_bce_sd": sd_d_bce,
        "ci_bce_low": ci_bce_low,
        "ci_bce_high": ci_bce_high,
        "shuf_mean": mean_shuf,
        "shuf_sd": sd_shuf,
        "rmse_mean": mean_rmse,
        "rmse_sd": sd_rmse,
        "p_val": p_val,
    })

res_df = pd.DataFrame(records)
res_df.to_csv("artifacts/dtr_architecture_audit/followup_v2/paired_statistics_summary.csv", index=False)
print("Saved paired_statistics_summary.csv")
print(res_df.to_string())
