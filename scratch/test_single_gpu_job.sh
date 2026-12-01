#!/bin/bash
set -e
source /home/suraj/miniconda3/etc/profile.d/conda.sh
conda activate ehr

export HIP_VISIBLE_DEVICES=0
export CUDA_VISIBLE_DEVICES=0
export HSA_OVERRIDE_GFX_VERSION=11.0.0
export PYTORCH_HIP_ALLOC_CONF="garbage_collection_threshold:0.8,max_split_size_mb:128"

echo "Running test job on GPU in conda env ehr..."
python3 scripts/gen9/run_arm.py \
    --config configs/gen9/a6_mass_aware_temporal_only.yaml \
    --scenario S1 \
    --data-seed 20260922 \
    --model-seed 42 \
    --phase phase2 \
    --device cuda

echo "Job finished successfully!"
