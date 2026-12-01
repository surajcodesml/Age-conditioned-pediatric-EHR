#!/usr/bin/env python3
"""Smoke test script for all PIC baseline and ablation training paths.

Tests end-to-end:
dataset -> dataloader -> model -> forward -> loss -> backward -> optimizer -> val -> checkpoint -> test eval.
"""
import gc
import json
import os
import sys
import time
import functools
from pathlib import Path
print = functools.partial(print, flush=True)

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

REPO_ROOT = Path("/home/suraj/Git/Age-conditioned-pediatric-EHR")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from model_new.data_finetune import (
    TensorizedFinetuneDataset,
    make_finetune_collate,
)
from baselines.pic.runner import (
    build_model,
    transfer_mimic_checkpoint,
    resolve_mimic_ckpt_dir,
    RenameLoader,
    make_cp_collate,
    train_lightgbm_pic,
    evaluate_pic_loader,
    BASELINE_CONFIGS,
    THROUGHPUT_BATCH_SIZES,
)
from baselines.common.training import train_neural_baseline, get_device, set_seed
from baselines.common.capacity_report import count_parameters


def test_one_path(model_name: str, arm: str = "age_temporal", device: str = "cuda"):
    print(f"\n=======================================================")
    print(f"SMOKE TEST: {model_name} (arm={arm}) on {device}")
    print(f"=======================================================")
    t0 = time.time()
    set_seed(0)

    # 1. Dataset & Tiny Subset
    task_dir = REPO_ROOT / "data/tensorized/pic/heart_malformations"
    train_full = TensorizedFinetuneDataset(task_dir / "train", max_seq_len=256)
    val_full = TensorizedFinetuneDataset(task_dir / "val", max_seq_len=256)
    test_full = TensorizedFinetuneDataset(task_dir / "test", max_seq_len=256)

    # Tiny subset: 32 train, 16 val, 16 test examples
    train_ds = Subset(train_full, range(32))
    val_ds = Subset(val_full, range(16))
    test_ds = Subset(test_full, range(16))

    use_encounter = model_name in ("nest", "dtr")
    base_collate = make_finetune_collate("one_hot")

    if use_encounter:
        if model_name == "nest":
            collate = make_cp_collate(base_collate, max_codes_per_encounter=32, max_encounters=32)
        else:
            collate = make_cp_collate(base_collate)
    else:
        collate = base_collate

    def mk_ldr(ds, shuf, bsz=8):
        loader = DataLoader(ds, batch_size=bsz, shuffle=shuf, collate_fn=collate, num_workers=0)
        return loader if use_encounter else RenameLoader(loader)

    train_ldr = mk_ldr(train_ds, True, bsz=8)
    val_ldr = mk_ldr(val_ds, False, bsz=8)
    test_ldr = mk_ldr(test_ds, False, bsz=8)

    # 2. Model build
    n_codes = 2198
    model = build_model(model_name, n_codes, arm=arm)
    print(f"  Model instantiated successfully.")

    # 3. Checkpoint Transfer
    ckpt_dir = resolve_mimic_ckpt_dir(f"dtr_{arm}" if model_name == "dtr" else model_name, seed=0)
    if ckpt_dir is not None:
        ckpt_file = ckpt_dir / "best_checkpoint.pt"
        if not ckpt_file.exists():
            ckpt_file = ckpt_dir / "checkpoint.pt"
        res_transfer = transfer_mimic_checkpoint(
            model,
            ckpt_file,
            REPO_ROOT / "data/processed/code_vocab.json",
            REPO_ROOT / "data/processed/pic/code_vocab_pic.json",
        )
        print(f"  MIMIC transfer: {res_transfer['transferred_keys']} keys transferred from {ckpt_dir.name}.")
    else:
        print(f"  No Stage-1 checkpoint (training from scratch/random init).")

    # 4. Training (Forward, Loss, Backward, Optimizer, Val, Checkpoint)
    smoke_dir = REPO_ROOT / "results/baselines/pic/_smoke_test" / (f"dtr_{arm}" if model_name == "dtr" else model_name)
    smoke_dir.mkdir(parents=True, exist_ok=True)

    if model_name == "count_lightgbm":
        res_lgb = train_lightgbm_pic(model, train_ldr, val_ldr, test_ldr, n_codes)
        print(f"  LightGBM trained in {res_lgb['train_time_s']:.2f}s | Test AUROC: {res_lgb['test_metrics']['auroc']:.4f}")
        model.save_checkpoint(smoke_dir)
        test_metrics = res_lgb["test_metrics"]
    else:
        dev = get_device(device)
        model.to(dev)

        train_res = train_neural_baseline(
            model=model,
            train_fn=model.training_step,
            predict_fn=model.predict,
            train_loader=train_ldr,
            val_loader=val_ldr,
            lr=3e-4,
            max_epochs=2,
            min_epochs=1,
            patience=2,
            device=device,
            run_dir=smoke_dir,
            seed=0,
            amp="bf16",
        )
        print(f"  Neural training passed: 2 epochs, best_val_bce={train_res.get('best_val_bce'):.4f}")

        # Test evaluation
        eval_res = evaluate_pic_loader(model, test_ldr, dev)
        test_metrics = eval_res["metrics"]
        print(f"  Test evaluation passed: AUROC={test_metrics['auroc']:.4f}, AUPRC={test_metrics['auprc']:.4f}")

        if hasattr(model, "save_checkpoint"):
            model.save_checkpoint(smoke_dir)

        with (smoke_dir / "test_predictions.json").open("w") as f:
            json.dump(eval_res["predictions"], f, indent=2)

    # 5. Measure VRAM & Timing
    vram_mb = 0
    if torch.cuda.is_available():
        vram_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.empty_cache()

    elapsed = time.time() - t0
    print(f"  --> PASS: {model_name} (time={elapsed:.2f}s, peak_gpu_vram={vram_mb:.1f}MB)")

    del model, train_ldr, val_ldr, test_ldr
    gc.collect()
    return {
        "model": model_name,
        "arm": arm,
        "status": "PASS",
        "elapsed_s": elapsed,
        "peak_vram_mb": vram_mb,
        "test_auroc": test_metrics.get("auroc"),
        "test_auprc": test_metrics.get("auprc"),
    }


def test_dkm_smoke(arm: str = "kernel", device: str = "cuda"):
    print(f"\n=======================================================")
    print(f"SMOKE TEST DKM: {arm} on {device}")
    print(f"=======================================================")
    t0 = time.time()
    from baselines.pic.runner import run_dkm_finetune
    out_dir = REPO_ROOT / "results/baselines/pic/_smoke_test"
    out_dir.mkdir(parents=True, exist_ok=True)
    res = run_dkm_finetune(
        arm=arm,
        output_dir=out_dir,
        seed=0,
        smoke=True,
        device=device,
        batch_size=16,
    )
    elapsed = time.time() - t0
    vram_mb = 0
    if torch.cuda.is_available():
        vram_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)
        torch.cuda.empty_cache()
    print(f"  --> PASS: DKM {arm} (time={elapsed:.2f}s, peak_gpu_vram={vram_mb:.1f}MB)")
    return {
        "model": f"DKM_{arm}",
        "arm": arm,
        "status": "PASS",
        "elapsed_s": elapsed,
        "peak_vram_mb": vram_mb,
        "test_auroc": res.get("AUROC"),
        "test_auprc": res.get("AUPRC"),
    }


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Starting PIC Smoke Test Suite on device={device}...")
    models_to_test = [
        ("count_lightgbm", "age_temporal"),
        ("retain", "age_temporal"),
        ("ehr_bert", "age_temporal"),
        ("behrt", "age_temporal"),
        ("medbert", "age_temporal"),
        ("cehrbert", "age_temporal"),
        ("motor", "age_temporal"),
        ("tale_ehr", "age_temporal"),
        ("nest", "age_temporal"),
        ("dtr", "temporal_only"),
        ("dtr", "age_temporal"),
    ]

    results = []
    for m, arm in models_to_test:
        try:
            r = test_one_path(m, arm=arm, device=device)
            results.append(r)
        except Exception as e:
            print(f"  --> FAIL: {m} (error: {e})")
            import traceback
            traceback.print_exc()
            results.append({"model": m, "arm": arm, "status": "FAIL", "error": str(e)})

    # Test DKM arms
    for dkm_arm in ("vanilla", "kernel"):
        try:
            r = test_dkm_smoke(dkm_arm, device=device)
            results.append(r)
        except Exception as e:
            print(f"  --> FAIL DKM: {dkm_arm} (error: {e})")
            import traceback
            traceback.print_exc()
            results.append({"model": f"DKM_{dkm_arm}", "arm": dkm_arm, "status": "FAIL", "error": str(e)})

    print("\n" + "=" * 70)
    print("PIC SMOKE TEST SUMMARY")
    print("=" * 70)
    print(f"{'Model':<20} | {'Status':<8} | {'Elapsed (s)':<12} | {'VRAM (MB)':<12} | {'AUROC':<8}")
    print("-" * 70)
    for r in results:
        m = r["model"]
        st = r["status"]
        el = f"{r.get('elapsed_s', 0):.1f}" if "elapsed_s" in r else "N/A"
        vr = f"{r.get('peak_vram_mb', 0):.1f}" if "peak_vram_mb" in r else "N/A"
        roc = f"{r.get('test_auroc', 0):.3f}" if r.get('test_auroc') is not None else "N/A"
        print(f"{m:<20} | {st:<8} | {el:<12} | {vr:<12} | {roc:<8}")
    print("=" * 70)


if __name__ == "__main__":
    main()
