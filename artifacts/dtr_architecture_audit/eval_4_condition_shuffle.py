"""Rigorous 4-Condition Age-Shuffle and Mechanism Isolation Evaluator.

Decouples the temporal gate from the additive age main-effect head to eliminate the
confound in the legacy whole-model age shuffle.

Four conditions evaluated on identical held-out examples:
  1. Original: unperturbed age for both age head and temporal gate
  2. Gate-only shuffle: permuted age in temporal gate, TRUE age in age head
  3. Age-main-effect-only shuffle: TRUE age in temporal gate, permuted age in age head
  4. Both shuffled: permuted age in both (legacy confounded condition)
  + beta=0 inference ablation: beta set to 0, TRUE age in age head

Reports:
  - delta_BCE for each condition vs Original
  - Mean absolute logit difference for each condition
  - Repeated shuffle seeds (deterministic patient-level permutations)
  - Formal invariance assertions

Outputs to:
  - artifacts/dtr_architecture_audit/eval_4_condition_results.json
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "synthetic_age_temporal"))

from ladder.cached_data import cached_dtr_loaders
from artifacts.dtr_architecture_audit.unified_dtr import ConfigurableDTR, convert_legacy_checkpoint

OUTPUT_PATH = REPO_ROOT / "artifacts/dtr_architecture_audit/eval_4_condition_results.json"


def evaluate_model_conditions(
    model: ConfigurableDTR,
    test_loader,
    device: torch.device,
    shuffle_seeds: list[int] = [42, 43, 44, 45, 46],
) -> dict[str, Any]:
    model.eval()
    model.to(device)

    # 1. Collect all batches from test loader
    all_batches = []
    all_ages = []
    all_labels = []

    for b in test_loader:
        batch_dev = {k: v.to(device) if torch.is_tensor(v) else v for k, v in b.items()}
        all_batches.append(batch_dev)
        all_ages.append(b["age"].numpy())
        all_labels.append(b["labels"].numpy())

    ages_flat = np.concatenate(all_ages)
    labels_flat = np.concatenate(all_labels)
    N = len(ages_flat)

    # 2. Baseline original forward pass
    orig_logits_list = []
    orig_age_head_list = []
    with torch.no_grad():
        for b in all_batches:
            parts = model(
                enc_code_ids=b["enc_code_ids"],
                enc_code_mask=b["enc_code_mask"],
                enc_tau=b["enc_tau"],
                enc_padding_mask=b["enc_padding_mask"],
                age=b["age"],
                gate_age=b["age"],
                return_parts=True,
            )
            orig_logits_list.append(parts["logits"].cpu().numpy())
            orig_age_head_list.append(parts["age_logit"].cpu().numpy())

    orig_logits = np.concatenate(orig_logits_list, axis=0)
    orig_age_head = np.concatenate(orig_age_head_list, axis=0)
    bce_orig = float(F.binary_cross_entropy_with_logits(torch.from_numpy(orig_logits), torch.from_numpy(labels_flat)).item())

    # 3. Beta=0 ablation pass
    b0_logits_list = []
    b0_age_head_list = []
    with torch.no_grad():
        for b in all_batches:
            parts = model(
                enc_code_ids=b["enc_code_ids"],
                enc_code_mask=b["enc_code_mask"],
                enc_tau=b["enc_tau"],
                enc_padding_mask=b["enc_padding_mask"],
                age=b["age"],
                gate_age=b["age"],
                beta_zero=True,
                return_parts=True,
            )
            b0_logits_list.append(parts["logits"].cpu().numpy())
            b0_age_head_list.append(parts["age_logit"].cpu().numpy())

    b0_logits = np.concatenate(b0_logits_list, axis=0)
    b0_age_head = np.concatenate(b0_age_head_list, axis=0)
    bce_b0 = float(F.binary_cross_entropy_with_logits(torch.from_numpy(b0_logits), torch.from_numpy(labels_flat)).item())
    delta_bce_b0 = bce_b0 - bce_orig
    mean_abs_logit_b0 = float(np.mean(np.abs(b0_logits - orig_logits)))

    # Invariance check: beta=0 must not touch age-head output
    age_head_diff_b0 = float(np.max(np.abs(b0_age_head - orig_age_head)))
    assert age_head_diff_b0 < 1e-6, f"beta=0 modified age head by {age_head_diff_b0}"

    # 4. Multi-seed shuffle evaluations
    seed_results = []

    for s in shuffle_seeds:
        rng = np.random.default_rng(s)
        perm = rng.permutation(N)
        shuffled_ages = ages_flat[perm]

        gate_shuf_logits_list = []
        gate_shuf_age_head_list = []
        main_shuf_logits_list = []
        both_shuf_logits_list = []

        ptr = 0
        with torch.no_grad():
            for b in all_batches:
                bs = b["age"].shape[0]
                perm_age_b = torch.from_numpy(shuffled_ages[ptr : ptr + bs]).to(device).float()
                ptr += bs

                # Condition 2: Gate-only shuffle (gate uses perm_age_b, age head uses true age b["age"])
                out_gate = model(
                    enc_code_ids=b["enc_code_ids"],
                    enc_code_mask=b["enc_code_mask"],
                    enc_tau=b["enc_tau"],
                    enc_padding_mask=b["enc_padding_mask"],
                    age=b["age"],
                    gate_age=perm_age_b,
                    return_parts=True,
                )
                gate_shuf_logits_list.append(out_gate["logits"].cpu().numpy())
                gate_shuf_age_head_list.append(out_gate["age_logit"].cpu().numpy())

                # Condition 3: Age-main-effect-only shuffle (gate uses true age b["age"], age head uses perm_age_b)
                out_main = model(
                    enc_code_ids=b["enc_code_ids"],
                    enc_code_mask=b["enc_code_mask"],
                    enc_tau=b["enc_tau"],
                    enc_padding_mask=b["enc_padding_mask"],
                    age=perm_age_b,
                    gate_age=b["age"],
                )
                main_shuf_logits_list.append(out_main.cpu().numpy())

                # Condition 4: Both shuffled (legacy condition: both use perm_age_b)
                out_both = model(
                    enc_code_ids=b["enc_code_ids"],
                    enc_code_mask=b["enc_code_mask"],
                    enc_tau=b["enc_tau"],
                    enc_padding_mask=b["enc_padding_mask"],
                    age=perm_age_b,
                    gate_age=perm_age_b,
                )
                both_shuf_logits_list.append(out_both.cpu().numpy())

        # Concatenate condition outputs
        gate_logits = np.concatenate(gate_shuf_logits_list, axis=0)
        gate_age_heads = np.concatenate(gate_shuf_age_head_list, axis=0)
        main_logits = np.concatenate(main_shuf_logits_list, axis=0)
        both_logits = np.concatenate(both_shuf_logits_list, axis=0)

        # Invariance check: gate-only shuffle must NEVER alter age-main head
        diff_gate_age_head = float(np.max(np.abs(gate_age_heads - orig_age_head)))
        assert diff_gate_age_head < 1e-6, f"Gate-only shuffle altered age head output by {diff_gate_age_head}"

        # Compute metrics
        bce_gate = float(F.binary_cross_entropy_with_logits(torch.from_numpy(gate_logits), torch.from_numpy(labels_flat)).item())
        bce_main = float(F.binary_cross_entropy_with_logits(torch.from_numpy(main_logits), torch.from_numpy(labels_flat)).item())
        bce_both = float(F.binary_cross_entropy_with_logits(torch.from_numpy(both_logits), torch.from_numpy(labels_flat)).item())

        seed_results.append({
            "shuffle_seed": s,
            "delta_bce_gate_only": bce_gate - bce_orig,
            "delta_bce_age_main_only": bce_main - bce_orig,
            "delta_bce_full_both": bce_both - bce_orig,
            "mean_abs_logit_diff_gate_only": float(np.mean(np.abs(gate_logits - orig_logits))),
            "mean_abs_logit_diff_age_main_only": float(np.mean(np.abs(main_logits - orig_logits))),
            "mean_abs_logit_diff_full_both": float(np.mean(np.abs(both_logits - orig_logits))),
        })

    # Summary across seeds
    def mean_std(key):
        vals = [r[key] for r in seed_results]
        return float(np.mean(vals)), float(np.std(vals))

    m_gate, s_gate = mean_std("delta_bce_gate_only")
    m_main, s_main = mean_std("delta_bce_age_main_only")
    m_both, s_both = mean_std("delta_bce_full_both")
    m_abs_gate, _ = mean_std("mean_abs_logit_diff_gate_only")
    m_abs_main, _ = mean_std("mean_abs_logit_diff_age_main_only")
    m_abs_both, _ = mean_std("mean_abs_logit_diff_full_both")

    summary = {
        "bce_orig": bce_orig,
        "delta_bce_beta0": delta_bce_b0,
        "mean_abs_logit_diff_beta0": mean_abs_logit_b0,
        "delta_bce_gate_only_mean": m_gate,
        "delta_bce_gate_only_std": s_gate,
        "delta_bce_age_main_only_mean": m_main,
        "delta_bce_age_main_only_std": s_main,
        "delta_bce_full_both_mean": m_both,
        "delta_bce_full_both_std": s_both,
        "mean_abs_logit_diff_gate_only": m_abs_gate,
        "mean_abs_logit_diff_age_main_only": m_abs_main,
        "mean_abs_logit_diff_full_both": m_abs_both,
        "learned_beta": float(model.beta.detach().cpu().item()),
        "learned_theta0": float(model.theta0.detach().cpu().item()),
        "per_seed_runs": seed_results,
    }

    return summary


def run_4_condition_evaluation():
    device = torch.device("cpu")
    print("Loading test loader for scenario S2...")
    _, _, test_loader, vocab, info = cached_dtr_loaders("S2", data_seed=20260922, batch_size=32)
    n_codes = int(info["n_codes"])
    n_targets = int(info["n_targets"])

    # Load C00 trained checkpoint
    ckpt_path = REPO_ROOT / "artifacts/dtr_atomic_followup/C00_current_dtr/s2/age_temporal/seed_0/checkpoint_best.pt"
    print(f"Loading checkpoint {ckpt_path}...")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    legacy_sd = {k.replace("base.", ""): v for k, v in ckpt["state_dict"].items()}

    model = ConfigurableDTR(
        n_codes=n_codes,
        n_targets=n_targets,
        d_model=64,
        variant="C_content_raw",
        age_temporal=True,
        identifiable_biases=True,
    )
    converted_sd = convert_legacy_checkpoint(legacy_sd, model)
    model.load_state_dict(converted_sd)

    print("Running 4-condition age-shuffle evaluation...")
    summary = evaluate_model_conditions(model, test_loader, device=device)

    print("\n=== EVALUATION RESULTS ===")
    print(f"Base BCE:                       {summary['bce_orig']:.6f}")
    print(f"Beta=0 delta_BCE:               {summary['delta_bce_beta0']:+.6f} (mean |dLogit|: {summary['mean_abs_logit_diff_beta0']:.6f})")
    print(f"Gate-Only Shuffle delta_BCE:    {summary['delta_bce_gate_only_mean']:+.6f} +/- {summary['delta_bce_gate_only_std']:.6f} (mean |dLogit|: {summary['mean_abs_logit_diff_gate_only']:.6f})")
    print(f"Age-Main Only Shuffle delta_BCE:{summary['delta_bce_age_main_only_mean']:+.6f} +/- {summary['delta_bce_age_main_only_std']:.6f} (mean |dLogit|: {summary['mean_abs_logit_diff_age_main_only']:.6f})")
    print(f"Full (Both) Shuffle delta_BCE:  {summary['delta_bce_full_both_mean']:+.6f} +/- {summary['delta_bce_full_both_std']:.6f} (mean |dLogit|: {summary['mean_abs_logit_diff_full_both']:.6f})")
    print(f"Learned beta: {summary['learned_beta']:.4f}, theta0: {summary['learned_theta0']:.4f}")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_PATH.open("w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved results to {OUTPUT_PATH}")


if __name__ == "__main__":
    run_4_condition_evaluation()
