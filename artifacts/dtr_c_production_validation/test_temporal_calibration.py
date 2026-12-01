"""Deterministic unit test: verify temporal calibration across ages and lags."""
import math
import json
from pathlib import Path
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
import sys
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "synthetic_age_temporal"))

from synthetic_age_temporal.config import (
    AGE_CENTER, AGE_SCALE, TAU_WEEK_SCALE,
    z_age, tau_from_days, lambda_true, relevance, softplus_np
)
from artifacts.dtr_architecture_audit.unified_dtr import ConfigurableDTR

def test_calibration_consistency():
    ages = [1.0, 5.0, 9.0, 15.0, 18.0]
    lags = [0.0, 7.0, 30.0, 90.0, 180.0, 365.0, 730.0]
    theta0 = 0.0
    beta = -2.5

    # 1. Compare against ground_truth calibration.json on disk
    calib_path = REPO_ROOT / "synthetic_age_temporal/outputs/data/seed20260922/controlled/S2/calibration.json"
    assert calib_path.exists(), f"Missing {calib_path}"
    with open(calib_path) as f:
        calib_disk = json.load(f)

    # 2. Instantiate ConfigurableDTR
    model = ConfigurableDTR(
        n_codes=100, n_targets=32, d_model=64,
        variant="C_content_raw", age_temporal=True
    )
    model.eval()
    with torch.no_grad():
        model.theta0.fill_(theta0)
        model.beta.fill_(beta)

    print("=== Testing Temporal Calibration Parity ===")
    for a in ages:
        z_ana = (a - 9.0) / 9.0
        assert math.isclose(float(z_age(a)), z_ana, rel_tol=1e-7)

        lam_ana = math.log1p(math.exp(theta0 + beta * z_ana))
        lam_cfg = float(lambda_true(a, theta0, beta))
        if str(a) in calib_disk["lambda_by_age"]:
            lam_disk = calib_disk["lambda_by_age"][str(a)]["lambda"]
            assert math.isclose(lam_disk, lam_ana, rel_tol=1e-5), f"Age {a}: lam_disk {lam_disk} != {lam_ana}"

        lam_model = float(model.lambda_of(torch.tensor([a]))[0].item())
        assert math.isclose(lam_model, lam_ana, rel_tol=1e-5), f"Age {a}: lam_model {lam_model} != {lam_ana}"

        for d in lags:
            tau_ana = math.log1p(d / 7.0)
            tau_cfg = float(tau_from_days(d))
            assert math.isclose(tau_cfg, tau_ana, rel_tol=1e-7)

            ret_ana = math.exp(-lam_ana * tau_ana)
            ret_cfg = float(relevance(a, tau_ana, theta0, beta))
            assert math.isclose(ret_cfg, ret_ana, rel_tol=1e-5)

            if d > 0 and str(a) in calib_disk["relevance_by_age_lag"]:
                ret_disk = calib_disk["relevance_by_age_lag"][str(a)][f"{int(d)}d"]["relevance"]
                assert math.isclose(ret_disk, ret_ana, rel_tol=1e-5), f"Age {a}, lag {d}: disk {ret_disk} != ana {ret_ana}"

            # Test model tensorized forward gate: g = exp(-lam * tau)
            tau_t = torch.tensor([[tau_ana]])
            g_model = torch.exp(-model.lambda_of(torch.tensor([a])) * tau_t).item()
            assert math.isclose(g_model, ret_ana, rel_tol=1e-5)

    print("ALL CALIBRATION CHECKS PASSED PERFECTLY!")
    print("\nVerified specific values for S2 (Age 1.0, Lag 30d):")
    tau_30 = math.log1p(30.0 / 7.0)
    lam_1 = math.log1p(math.exp(0.0 + (-2.5) * ((1.0 - 9.0) / 9.0)))
    ret_30 = math.exp(-lam_1 * tau_30)
    print(f"  Age: 1.0 -> z: {(1-9)/9:.4f}")
    print(f"  Lambda: {lam_1:.6f}")
    print(f"  Lag 30d -> tau: {tau_30:.6f}")
    print(f"  True Retention g(a, tau): {ret_30:.6f} (~0.0208)")
    print(f"  Disk calibration.json has: {calib_disk['relevance_by_age_lag']['1.0']['30d']['relevance']:.6f}")

if __name__ == "__main__":
    test_calibration_consistency()
