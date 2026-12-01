import os
import json
from pathlib import Path

base_dir = Path("/home/suraj/Git/Age-conditioned-pediatric-EHR/artifacts/gen9_arch_synth")

phases = ["phase0", "phase1", "phase2", "phase3", "phase4"]
summary = {}

for p in phases:
    p_dir = base_dir / p
    if not p_dir.exists():
        summary[p] = "Directory does not exist"
        continue
    
    # Check subdirectories
    subdirs = [d for d in p_dir.iterdir() if d.is_dir()]
    arms = {}
    for sd in subdirs:
        # count runs inside sd
        runs = [r for r in sd.iterdir() if r.is_dir() and (r / "metrics.json").exists()]
        arms[sd.name] = {
            "completed_runs": len(runs),
            "run_names": [r.name for r in runs]
        }
    summary[p] = {
        "num_arms": len(subdirs),
        "arms": arms,
        "files": [f.name for f in p_dir.iterdir() if f.is_file()]
    }

with open("/home/suraj/Git/Age-conditioned-pediatric-EHR/scratch/campaign_status.json", "w") as f:
    json.dump(summary, f, indent=2)

print("Status written to scratch/campaign_status.json")
