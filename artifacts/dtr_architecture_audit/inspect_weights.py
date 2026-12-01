import torch
from pathlib import Path

root = Path("artifacts/dtr_atomic_followup")
exps = ["C04_no_content_persistence", "C05_shared_beta_mixture", "C06_component_beta_mixture"]

for exp in exps:
    p = root / exp / "s2" / "age_temporal" / "seed_0" / "checkpoint_best.pt"
    ckpt = torch.load(p, map_location="cpu", weights_only=False)
    sd = ckpt["state_dict"]
    print(f"\n=== {exp} state_dict keys & values ===")
    for k in sorted(sd.keys()):
        if any(term in k for term in ["theta", "beta", "mix", "persistence"]):
            v = sd[k]
            print(f"  {k}: shape {v.shape}, values: {v.tolist() if v.numel() <= 5 else v[:5].tolist()}")
