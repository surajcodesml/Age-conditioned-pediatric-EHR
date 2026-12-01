"""Verification script for Section 1.1: C04 decoupling and C05/C06 mixture symmetry.

Tests:
1. DevelopmentalTemporalRetrieval (model_dtr.py) with content_persistence=False:
   - Does setting beta != 0 change lambda, g, and logits?
   - Does autograd compute non-zero gradient for beta?
2. AtomicDTR (atomic/models.py) with variant="no_persistence":
   - Does setting beta != 0 change lambda, g, and logits?
   - Does autograd compute non-zero gradient for beta?
   - Is beta included in optimizer?
3. Checkpoint inspection:
   - Check weights in saved C04 checkpoint (checkpoint_best.pt).
4. C05/C06 mixture symmetry:
   - Does zero-initialized f_mix keep mixture components stuck by symmetry or do they break symmetry?
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "synthetic_age_temporal"))

from synthetic_age_temporal.model_dtr import DevelopmentalTemporalRetrieval
from synthetic_age_temporal.atomic.models import AtomicDTR, build_atomic


def test_model_dtr_no_persistence():
    print("=" * 70)
    print("TEST 1: DevelopmentalTemporalRetrieval with content_persistence=False")
    print("=" * 70)
    torch.manual_seed(42)
    B, M, C = 4, 3, 2
    n_codes = 20
    n_targets = 4
    d_model = 16

    codes = torch.randint(1, n_codes, (B, M, C))
    mask = torch.ones(B, M, C, dtype=torch.bool)
    pad = torch.zeros(B, M, dtype=torch.bool)
    tau = torch.rand(B, M) * 2.0 + 0.1
    age = torch.tensor([2.0, 6.0, 10.0, 14.0])

    model = DevelopmentalTemporalRetrieval(
        n_codes=n_codes,
        n_targets=n_targets,
        d_model=d_model,
        age_temporal=True,
        content_persistence=False,
    )
    print(f"model.content_persistence = {model.content_persistence}")
    print(f"model.age_temporal = {model.age_temporal}")
    print(f"model.beta requires_grad = {model.beta.requires_grad}")

    # Forward with beta = 0
    with torch.no_grad():
        model.beta.fill_(0.0)
    out0 = model(codes, mask, tau, pad, age, return_parts=True)
    lam0 = out0["lambda"].clone()
    logits0 = out0["logits"].clone()

    # Forward with beta = 2.0
    with torch.no_grad():
        model.beta.fill_(2.0)
    out1 = model(codes, mask, tau, pad, age, return_parts=True)
    lam1 = out1["lambda"].clone()
    logits1 = out1["logits"].clone()

    diff_lam = (lam1 - lam0).abs().max().item()
    diff_logits = (logits1 - logits0).abs().max().item()
    print(f"Max abs diff in lambda when beta changes 0.0 -> 2.0: {diff_lam:.8e}")
    print(f"Max abs diff in logits when beta changes 0.0 -> 2.0: {diff_logits:.8e}")

    # Backward grad check
    model.zero_grad()
    out = model(codes, mask, tau, pad, age)
    loss = out.sum()
    loss.backward()
    beta_grad = model.beta.grad
    print(f"model.beta.grad after backward: {beta_grad}")

    return {
        "model_dtr_diff_lam": diff_lam,
        "model_dtr_diff_logits": diff_logits,
        "model_dtr_beta_grad": float(beta_grad.item()) if beta_grad is not None else None,
    }


def test_atomic_dtr_no_persistence():
    print("\n" + "=" * 70)
    print("TEST 2: AtomicDTR with variant='no_persistence'")
    print("=" * 70)
    torch.manual_seed(42)
    B, M, C = 4, 3, 2
    n_codes = 20
    n_targets = 4
    d_model = 16

    codes = torch.randint(1, n_codes, (B, M, C))
    mask = torch.ones(B, M, C, dtype=torch.bool)
    pad = torch.zeros(B, M, dtype=torch.bool)
    tau = torch.rand(B, M) * 2.0 + 0.1
    age = torch.tensor([2.0, 6.0, 10.0, 14.0])

    atomic_model = AtomicDTR(
        n_codes=n_codes,
        n_targets=n_targets,
        d_model=d_model,
        variant="no_persistence",
        age_temporal=True,
    )
    print(f"atomic_model.variant = {atomic_model.variant}")
    print(f"atomic_model.base.content_persistence = {atomic_model.base.content_persistence}")
    print(f"atomic_model.base.beta requires_grad = {atomic_model.base.beta.requires_grad}")

    # Check temporal parameters
    t_params = atomic_model.temporal_parameters()
    print(f"atomic_model.temporal_parameters() names: {[p.shape for p in t_params]}")

    # Forward with beta = 0
    with torch.no_grad():
        atomic_model.base.beta.fill_(0.0)
    out0 = atomic_model(codes, mask, tau, pad, age, return_parts=True)
    lam0 = out0["lambda"].clone() if "lambda" in out0 else None
    logits0 = out0["logits"].clone() if isinstance(out0, dict) else out0.clone()

    # Forward with beta = 2.0
    with torch.no_grad():
        atomic_model.base.beta.fill_(2.0)
    out1 = atomic_model(codes, mask, tau, pad, age, return_parts=True)
    lam1 = out1["lambda"].clone() if "lambda" in out1 else None
    logits1 = out1["logits"].clone() if isinstance(out1, dict) else out1.clone()

    diff_logits = (logits1 - logits0).abs().max().item()
    diff_lam = (lam1 - lam0).abs().max().item() if lam0 is not None and lam1 is not None else float("nan")
    print(f"AtomicDTR max abs diff in lambda when beta changes 0.0 -> 2.0: {diff_lam:.8e}")
    print(f"AtomicDTR max abs diff in logits when beta changes 0.0 -> 2.0: {diff_logits:.8e}")

    # Backward grad check
    atomic_model.zero_grad()
    out = atomic_model(codes, mask, tau, pad, age)
    loss = (out["logits"] if isinstance(out, dict) else out).sum()
    loss.backward()
    beta_grad = atomic_model.base.beta.grad
    print(f"AtomicDTR base.beta.grad after backward: {beta_grad}")

    return {
        "atomic_diff_lam": diff_lam,
        "atomic_diff_logits": diff_logits,
        "atomic_beta_grad": float(beta_grad.item()) if beta_grad is not None else None,
    }


def inspect_c04_checkpoint():
    print("\n" + "=" * 70)
    print("TEST 3: Inspect trained C04 checkpoint in artifacts/dtr_atomic_followup")
    print("=" * 70)
    ckpt_path = REPO_ROOT / "artifacts/dtr_atomic_followup/C04_no_content_persistence/s2/age_temporal/seed_0/checkpoint_best.pt"
    if not ckpt_path.exists():
        print(f"Checkpoint not found at {ckpt_path}")
        return {}

    state = torch.load(ckpt_path, map_location="cpu")
    sd = state.get("state_dict", state)
    print(f"Keys in checkpoint matching 'beta' or 'theta':")
    res = {}
    for k, v in sd.items():
        if "beta" in k or "theta" in k:
            print(f"  {k:35s}: shape={v.shape}, value={v.numpy()}")
            res[k] = v.tolist()

    metrics_path = ckpt_path.parent / "mechanism_metrics.json"
    if metrics_path.exists():
        m = json.loads(metrics_path.read_text())
        print(f"mechanism_metrics.json beta: {m.get('beta')}")
        print(f"mechanism_metrics.json theta: {m.get('theta')}")
        res["metrics_beta"] = m.get("beta")

    return res


def test_mixture_symmetry():
    print("\n" + "=" * 70)
    print("TEST 4: C05/C06 Mixture Symmetry Breakdown")
    print("=" * 70)
    torch.manual_seed(42)
    B, M, C = 8, 4, 2
    n_codes, n_targets, d_model = 32, 8, 16

    codes = torch.randint(1, n_codes, (B, M, C))
    mask = torch.ones(B, M, C, dtype=torch.bool)
    pad = torch.zeros(B, M, dtype=torch.bool)
    tau = torch.rand(B, M) * 2.0 + 0.1
    age = torch.linspace(2.0, 16.0, B)

    # Initialize C06: component beta mixture
    model = AtomicDTR(
        n_codes=n_codes,
        n_targets=n_targets,
        d_model=d_model,
        variant="component_beta_mixture",
        age_temporal=True,
        n_components=3,
    )
    # Confirm initial f_mix weights are zero
    print(f"f_mix.weight norm: {model.f_mix.weight.norm().item():.6f}")
    print(f"f_mix.bias norm:   {model.f_mix.bias.norm().item():.6f}")
    print(f"theta_k:           {model.theta_k.data.tolist()}")
    print(f"beta_k:            {model.beta_k.data.tolist()}")

    # Forward at step 0
    out0 = model(codes, mask, tau, pad, age, return_parts=True)
    pi0 = out0["pi"][0, 0].detach().tolist()
    print(f"Step 0 mixture probabilities pi[0, 0]: {pi0}")

    # Backward step
    opt = torch.optim.AdamW(model.parameters(), lr=0.01)
    target = torch.rand(B, n_targets)
    loss = F.binary_cross_entropy_with_logits(out0["logits"], target)
    loss.backward()

    print(f"Step 0 f_mix.weight grad norm: {model.f_mix.weight.grad.norm().item():.6e}")
    print(f"Step 0 f_mix.bias grad norm:   {model.f_mix.bias.grad.norm().item():.6e}")
    print(f"Step 0 beta_k grad:            {model.beta_k.grad.tolist()}")
    print(f"Step 0 theta_k grad:           {model.theta_k.grad.tolist()}")

    # Perform 5 training steps
    for step in range(5):
        opt.zero_grad()
        out = model(codes, mask, tau, pad, age, return_parts=True)
        l = F.binary_cross_entropy_with_logits(out["logits"], target)
        l.backward()
        opt.step()

    out5 = model(codes, mask, tau, pad, age, return_parts=True)
    pi5 = out5["pi"][0, 0].detach().tolist()
    print(f"After 5 steps: mixture weights pi[0, 0]: {pi5}")
    print(f"After 5 steps: theta_k = {model.theta_k.data.tolist()}")
    print(f"After 5 steps: beta_k  = {model.beta_k.data.tolist()}")
    print(f"Are beta_k components identical? {model.beta_k[0].item() == model.beta_k[1].item()}")


if __name__ == "__main__":
    r1 = test_model_dtr_no_persistence()
    r2 = test_atomic_dtr_no_persistence()
    r3 = inspect_c04_checkpoint()
    test_mixture_symmetry()
