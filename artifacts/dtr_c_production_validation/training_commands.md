# Production Training Commands: DTR-C on MIMIC and NCH

This document specifies the exact, reproducible execution commands for Stage-1 MIMIC pretraining and Stage-2 NCH finetuning using the verified **DTR-C** (Content-Dependent Temporal Decay with Raw Additive Aggregation) architecture.

---

## 1. Environment & Pre-requisites

```bash
# Activate environment
source /home/suraj/miniconda3/etc/profile.d/conda.sh
conda activate ehr

# Set PyTorch ROCm / GPU configuration
export HIP_VISIBLE_DEVICES=0
export CUDA_VISIBLE_DEVICES=0
export PYTHONUNBUFFERED=1

# Verify GPU device availability
python -c "import torch; print('Device:', torch.cuda.get_device_name(0), '| BF16:', torch.cuda.is_bf16_supported())"
```

---

## 2. Stage-1 MIMIC Next-Visit Pretraining

Stage-1 pretrains DTR-C on MIMIC-IV next-visit prediction over clinical code vocabularies ($|V| \approx 30\text{k}$) using frozen BGE embeddings.

### 2.1 Arm 1: Temporal-Only ($\beta = 0$, frozen)
This is the primary Stage-1 foundation model. All subsequent Stage-2 pediatric finetuning arms initialize from this checkpoint.

```bash
python -m baselines.mimic.runner \
    --models dtr_c_temporal_only \
    --batch_size 32 \
    --max_epochs 10 \
    --lr 3e-4 \
    --weight_decay 0.01 \
    --seed 0 \
    --amp bf16 \
    --throughput_optimized
```

Outputs:
- Checkpoint: `results/baselines/mimic/dtr_c_temporal_only/best_checkpoint.pt`
- Configuration: `results/baselines/mimic/dtr_c_temporal_only/config.json`
- History & Metrics: `results/baselines/mimic/dtr_c_temporal_only/result.json`

### 2.2 Arm 2: Age × Temporal ($\beta$ trainable from 0)
Adult age-conditioned pretraining arm.

```bash
python -m baselines.mimic.runner \
    --models dtr_c_age_temporal \
    --batch_size 32 \
    --max_epochs 10 \
    --lr 3e-4 \
    --weight_decay 0.01 \
    --seed 0 \
    --amp bf16 \
    --throughput_optimized
```

Outputs:
- Checkpoint: `results/baselines/mimic/dtr_c_age_temporal/best_checkpoint.pt`
- Configuration: `results/baselines/mimic/dtr_c_age_temporal/config.json`
- History & Metrics: `results/baselines/mimic/dtr_c_age_temporal/result.json`

### 2.3 Short MIMIC Smoke Test (Verification Only)
```bash
python -m baselines.mimic.runner \
    --models dtr_c_temporal_only,dtr_c_age_temporal \
    --smoke
```

---

## 3. Stage-2 NCH Pediatric Finetuning

Both Stage-2 arms initialize from the **identical** Stage-1 checkpoint (`results/baselines/mimic/dtr_c_temporal_only/best_checkpoint.pt`) with $\beta = 0$, guaranteeing exact prediction identity at step 0 before finetuning.

### 3.1 Arm 1: Temporal-Only ($\beta = 0$, frozen)
Maintains content-dependent temporal decay while developmental age modulation is frozen at $\beta = 0$.

```bash
python -m baselines.nch.runner \
    --models dtr_c_temporal_only \
    --batch_size 128 \
    --max_epochs 10 \
    --lr 3e-4 \
    --weight_decay 0.01 \
    --seed 0 \
    --amp bf16 \
    --throughput_optimized
```

Outputs:
- Checkpoint: `results/baselines/nch/dtr_c_temporal_only/best_checkpoint.pt`
- Configuration: `results/baselines/nch/dtr_c_temporal_only/config.json`
- Evaluation: `results/baselines/nch/dtr_c_temporal_only/result.json`

### 3.2 Arm 2: Age × Temporal (Proposed Model: $\beta = 0$ init, trainable)
The proposed pediatric model. Learns the pediatric developmental slope $\beta$ during NCH finetuning.

```bash
python -m baselines.nch.runner \
    --models dtr_c_age_temporal \
    --batch_size 128 \
    --max_epochs 10 \
    --lr 3e-4 \
    --weight_decay 0.01 \
    --seed 0 \
    --amp bf16 \
    --throughput_optimized
```

Outputs:
- Checkpoint: `results/baselines/nch/dtr_c_age_temporal/best_checkpoint.pt`
- Configuration: `results/baselines/nch/dtr_c_age_temporal/config.json`
- Evaluation: `results/baselines/nch/dtr_c_age_temporal/result.json`

### 3.3 Optional Ablation: Adult Transfer Arm ($\beta$ initialized from MIMIC)
Ablation evaluating whether adult-learned $\beta$ transfers effectively to pediatric settings without zero-reset.

```bash
python -m baselines.nch.runner \
    --models dtr_c_age_temporal_transfer \
    --batch_size 128 \
    --max_epochs 10 \
    --lr 3e-4 \
    --weight_decay 0.01 \
    --seed 0 \
    --amp bf16
```

### 3.4 Short NCH Smoke Test (Verification Only)
```bash
python -m baselines.nch.runner \
    --models dtr_c_temporal_only,dtr_c_age_temporal \
    --smoke
```

---

## 4. Multi-Seed Replication Protocol

For full five-seed Stage-1 and Stage-2 replications (seeds 0, 1, 2, 3, 4):

```bash
for s in 0 1 2 3 4; do
    echo "=== Running Seed $s ==="
    # Stage-1 MIMIC
    python -m baselines.mimic.runner --models dtr_c_temporal_only,dtr_c_age_temporal --seed $s --throughput_optimized
    # Stage-2 NCH
    python -m baselines.nch.runner --models dtr_c_temporal_only,dtr_c_age_temporal --seed $s --throughput_optimized
done
```
