"""Calibrated / Staged Optimization for DTR-C Models (Arm C).

Implements the staged developmental optimization schedule:
1. Stage A (Warmup, e.g. epochs 1-2):
   - beta is strictly frozen at 0.0 (requires_grad=False).
   - History head, encounter encoder, relevance and demographic heads adapt to NCH.
2. Stage B (Calibrated Temporal Learning, e.g. epochs 3-10):
   - beta is unfrozen (requires_grad=True).
   - Temporal decay parameters (theta0, beta) train with conservative temporal_lr (1e-3)
     and zero weight decay.
   - Base parameters continue training with base lr (3e-4) and weight decay (1e-2).
3. Diagnostic Logging:
   - Tracks beta, theta0, ||grad_beta||, ||grad_theta0||, and learning curves.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.utils.data import DataLoader

from baselines.common.training import (
    evaluate_loader,
    get_device,
    set_seed,
)


def train_dtr_c_calibrated(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    *,
    lr: float = 3e-4,
    temporal_lr: float = 1e-3,
    weight_decay: float = 1e-2,
    max_epochs: int = 10,
    warmup_epochs: int = 2,
    patience: int = 3,
    min_epochs: int = 5,
    grad_clip: float = 1.0,
    device: str = "cuda",
    run_dir: Path | None = None,
    seed: int = 0,
    val_max_batches: int | None = 50,
    grad_accum_steps: int = 1,
    amp: str = "fp32",
    val_metrics_mode: str = "full",
    freeze_beta: bool = False,
) -> dict[str, Any]:
    """Train DTR-C with calibrated staged temporal optimization."""
    set_seed(seed)
    dev = get_device(device)
    model.to(dev)
    grad_accum_steps = max(1, int(grad_accum_steps))
    amp = str(amp or "fp32").lower()
    use_amp = amp in ("bf16", "fp16") and dev.type == "cuda"
    amp_dtype = torch.bfloat16 if amp == "bf16" else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp == "fp16"))

    if run_dir is not None:
        run_dir = Path(run_dir)
        run_dir.mkdir(parents=True, exist_ok=True)

    # Initial validation: ensure beta = 0.0 at start
    inner_model = getattr(model, "model", model)
    arm = getattr(inner_model, "arm", getattr(model, "arm", "age_temporal"))
    is_temporal_only = (arm == "temporal_only") or freeze_beta
    with torch.no_grad():
        inner_model.beta.fill_(0.0)
    assert abs(float(inner_model.beta.item())) < 1e-12, "Beta must start at 0.0!"

    def build_optimizer(phase: str) -> AdamW:
        if phase == "warmup" or is_temporal_only:
            inner_model.beta.requires_grad_(False)
            temporal_params = [inner_model.theta0]
            temp_ids = {id(p) for p in temporal_params}
            base_params = [p for p in model.parameters() if id(p) not in temp_ids and p.requires_grad]
            lr_temp = max(lr * 5.0, 1e-2) if phase == "warmup" else temporal_lr
            groups = [
                {"params": base_params, "lr": lr, "weight_decay": weight_decay},
                {"params": temporal_params, "lr": lr_temp, "weight_decay": 0.0},
            ]
        else:
            inner_model.beta.requires_grad_(True)
            temporal_params = [inner_model.theta0, inner_model.beta]
            temp_ids = {id(p) for p in temporal_params}
            base_params = [p for p in model.parameters() if id(p) not in temp_ids and p.requires_grad]
            groups = [
                {"params": base_params, "lr": lr, "weight_decay": weight_decay},
                {"params": temporal_params, "lr": temporal_lr, "weight_decay": 0.0},
            ]
        return AdamW(groups)

    optimizer = build_optimizer("warmup")
    print(
        f"  [Calibrated Schedule] Epochs 1-{warmup_epochs}: Warmup with beta=0 frozen. "
        f"Epochs {warmup_epochs+1}-{max_epochs}: Calibrated temporal unfreeze (temp_lr={temporal_lr}).",
        flush=True,
    )

    best_val_bce = float("inf")
    best_state = None
    best_epoch = 0
    patience_left = patience
    history: list[dict[str, Any]] = []
    temporal_diagnostics: list[dict[str, Any]] = []
    t0 = time.time()
    stopped_early = False

    n_train_batches = len(train_loader) if hasattr(train_loader, "__len__") else None

    for epoch in range(1, max_epochs + 1):
        if epoch == warmup_epochs + 1:
            print(f"  [Calibrated Schedule] Epoch {epoch}: Transitioning to Unfreeze phase (beta active, temporal_lr={temporal_lr})", flush=True)
            optimizer = build_optimizer("unfreeze")

        model.train()
        total_loss, n_samples, n_batches = 0.0, 0, 0
        epoch_t0 = time.time()
        phase = "warmup" if epoch <= warmup_epochs else "unfrozen"

        grad_norm_beta_sum = 0.0
        grad_norm_theta_sum = 0.0
        grad_steps = 0

        print(
            f"  epoch {epoch}/{max_epochs} start [phase={phase}]"
            + (f" ({n_train_batches} train batches)" if n_train_batches else "")
            + (f"  amp={amp}" if use_amp else ""),
            flush=True,
        )
        optimizer.zero_grad(set_to_none=True)

        for batch in train_loader:
            batch = {k: v.to(dev, non_blocking=True) if torch.is_tensor(v) else v for k, v in batch.items()}
            with torch.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_amp):
                result = model.training_step(batch)
                loss = result["loss"] / grad_accum_steps
            if scaler.is_enabled():
                scaler.scale(loss).backward()
            else:
                loss.backward()

            bsz = batch["labels"].size(0)
            total_loss += loss.item() * grad_accum_steps * bsz
            n_samples += bsz
            n_batches += 1

            if (n_batches % grad_accum_steps) == 0:
                if scaler.is_enabled():
                    scaler.unscale_(optimizer)

                # Track temporal gradient norms before clipping
                if inner_model.beta.grad is not None:
                    grad_norm_beta_sum += float(inner_model.beta.grad.norm().item())
                if inner_model.theta0.grad is not None:
                    grad_norm_theta_sum += float(inner_model.theta0.grad.norm().item())
                grad_steps += 1

                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                if scaler.is_enabled():
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)

            if n_batches == 1 or n_batches % 200 == 0:
                b_val = float(inner_model.beta.item())
                th_val = float(inner_model.theta0.item())
                print(
                    f"    batch {n_batches}"
                    + (f"/{n_train_batches}" if n_train_batches else "")
                    + f"  loss={loss.item() * grad_accum_steps:.4f}  beta={b_val:.5f}  theta0={th_val:.5f}  "
                    f"elapsed={time.time() - epoch_t0:.0f}s",
                    flush=True,
                )

        if (n_batches % grad_accum_steps) != 0:
            if scaler.is_enabled():
                scaler.unscale_(optimizer)
            if inner_model.beta.grad is not None:
                grad_norm_beta_sum += float(inner_model.beta.grad.norm().item())
            if inner_model.theta0.grad is not None:
                grad_norm_theta_sum += float(inner_model.theta0.grad.norm().item())
            grad_steps += 1

            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            if scaler.is_enabled():
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)

        train_loss = total_loss / max(n_samples, 1)
        val_metrics = evaluate_loader(
            model, model.predict, val_loader, dev,
            max_batches=val_max_batches, metrics_mode=val_metrics_mode,
        )
        val_bce = val_metrics["bce"]
        val_msg = f"    val done  val_bce={val_bce:.6f}"
        if not np.isnan(val_metrics.get("micro_auroc", np.nan)):
            val_msg += f"  val_auroc={val_metrics['micro_auroc']:.4f}  val_auprc={val_metrics['micro_auprc']:.4f}"
        print(val_msg, flush=True)

        curr_beta = float(inner_model.beta.item())
        curr_theta0 = float(inner_model.theta0.item())
        avg_gn_beta = (grad_norm_beta_sum / max(1, grad_steps)) if phase == "unfrozen" else 0.0
        avg_gn_theta = grad_norm_theta_sum / max(1, grad_steps)

        diag_entry = {
            "epoch": epoch,
            "phase": phase,
            "beta": curr_beta,
            "theta0": curr_theta0,
            "mean_grad_norm_beta": avg_gn_beta,
            "mean_grad_norm_theta0": avg_gn_theta,
            "train_loss": train_loss,
            "val_bce": val_bce,
        }
        temporal_diagnostics.append(diag_entry)

        print(
            f"    epoch {epoch} summary: val_bce={val_bce:.6f}  beta={curr_beta:.6f}  theta0={curr_theta0:.6f}  "
            f"||grad_beta||={avg_gn_beta:.2e}",
            flush=True,
        )

        row = {
            "epoch": epoch,
            "phase": phase,
            "train_loss": train_loss,
            "beta": curr_beta,
            "theta0": curr_theta0,
            **{f"val_{k}": v for k, v in val_metrics.items()},
            "time_s": time.time() - t0,
        }
        history.append(row)

        is_best = val_bce < best_val_bce
        if is_best:
            best_val_bce = val_bce
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_epoch = epoch
            patience_left = patience
        else:
            patience_left -= 1

        if run_dir is not None:
            torch.save(model.state_dict(), run_dir / "last_checkpoint.pt")
            if is_best and best_state is not None:
                torch.save(best_state, run_dir / "best_checkpoint.pt")
                torch.save(best_state, run_dir / "checkpoint.pt")
            with (run_dir / "history.json").open("w") as f:
                json.dump(history, f, indent=2, default=str)
            with (run_dir / "temporal_diagnostics.json").open("w") as f:
                json.dump(temporal_diagnostics, f, indent=2, default=str)

        if epoch >= min_epochs and patience_left <= 0:
            print(f"  Early stopping triggered at epoch {epoch} (best epoch {best_epoch}, val_bce={best_val_bce:.6f})")
            stopped_early = True
            break

    # Restore best checkpoint
    if best_state is not None:
        model.load_state_dict(best_state)

    train_time = time.time() - t0
    return {
        "best_val_bce": best_val_bce,
        "best_epoch": best_epoch,
        "epochs_trained": len(history),
        "history": history,
        "stopped_early": stopped_early,
        "train_time_s": train_time,
        "final_beta": float(inner_model.beta.item()),
        "final_theta0": float(inner_model.theta0.item()),
        "temporal_diagnostics": temporal_diagnostics,
    }
