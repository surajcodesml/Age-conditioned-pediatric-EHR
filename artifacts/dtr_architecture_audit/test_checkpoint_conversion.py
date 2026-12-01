"""Test mathematically equivalent checkpoint conversion from legacy DTR to identifiable ConfigurableDTR."""
from __future__ import annotations

import sys
from pathlib import Path
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "synthetic_age_temporal"))

from model_dtr import DevelopmentalTemporalRetrieval
from artifacts.dtr_architecture_audit.unified_dtr import ConfigurableDTR, convert_legacy_checkpoint


def test_conversion():
    torch.manual_seed(42)
    ckpt_path = REPO_ROOT / "artifacts/dtr_atomic_followup/C00_current_dtr/s2/age_temporal/seed_0/checkpoint_best.pt"
    if not ckpt_path.exists():
        print(f"Warning: {ckpt_path} not found. Creating a synthetic legacy model with arbitrary non-zero biases to test conversion.")
        legacy_model = DevelopmentalTemporalRetrieval(n_codes=100, n_targets=32, d_model=64, age_temporal=True, content_persistence=True)
        # Fill non-zero redundant parameters
        with torch.no_grad():
            legacy_model.theta0.fill_(0.35)
            legacy_model.persistence_projection.bias.fill_(-0.15)
            legacy_model.beta.fill_(0.72)
            legacy_model.history_head[-1].bias.normal_()
            legacy_model.age_head.bias.normal_()
            legacy_model.bias.normal_()
        legacy_sd = legacy_model.state_dict()
        n_codes = 100
        n_targets = 32
    else:
        print(f"Loading real trained checkpoint: {ckpt_path}")
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        legacy_sd = ckpt["state_dict"]
        n_codes = int(ckpt.get("n_codes", 100))
        n_targets = int(ckpt.get("n_targets", 32))
        legacy_model = DevelopmentalTemporalRetrieval(n_codes=n_codes, n_targets=n_targets, d_model=64, age_temporal=True, content_persistence=True)
        # Adapt keys if wrapped under base.
        cleaned_sd = {}
        for k, v in legacy_sd.items():
            k_clean = k.replace("base.", "")
            cleaned_sd[k_clean] = v
        legacy_model.load_state_dict(cleaned_sd, strict=False)
        legacy_sd = cleaned_sd

    legacy_model.eval()

    # Create new identifiable model (bias=False on persistence_projection and head outputs)
    new_model = ConfigurableDTR(
        n_codes=n_codes,
        n_targets=n_targets,
        d_model=64,
        variant="C_content_raw",
        age_temporal=True,
        identifiable_biases=True,
    )

    # Convert state dict
    converted_sd = convert_legacy_checkpoint(legacy_sd, new_model)
    new_model.load_state_dict(converted_sd)
    new_model.eval()

    # Create dummy evaluation batch
    B, M, C = 16, 10, 8
    batch_codes = torch.randint(1, n_codes, (B, M, C))
    batch_mask = torch.ones(B, M, C, dtype=torch.bool)
    batch_tau = torch.rand(B, M) * 4.0
    batch_pad = torch.zeros(B, M, dtype=torch.bool)
    batch_pad[:, -2:] = True  # Last 2 encounters are padding
    batch_age = torch.rand(B) * 18.0

    with torch.no_grad():
        out_legacy = legacy_model(
            enc_code_ids=batch_codes,
            enc_code_mask=batch_mask,
            enc_tau=batch_tau,
            enc_padding_mask=batch_pad,
            age=batch_age,
        )
        out_new = new_model(
            enc_code_ids=batch_codes,
            enc_code_mask=batch_mask,
            enc_tau=batch_tau,
            enc_padding_mask=batch_pad,
            age=batch_age,
        )

    max_gap = float((out_legacy - out_new).abs().max().item())
    mean_gap = float((out_legacy - out_new).abs().mean().item())
    print(f"Checkpoint conversion test results:")
    print(f"  Max absolute logit difference:  {max_gap:.8e}")
    print(f"  Mean absolute logit difference: {mean_gap:.8e}")

    passed = max_gap < 1e-5
    print(f"Logit equivalence test: {'PASSED' if passed else 'FAILED'}")
    return passed


if __name__ == "__main__":
    success = test_conversion()
    if not success:
        sys.exit(1)
