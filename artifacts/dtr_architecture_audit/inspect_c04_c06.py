import json
import hashlib
from pathlib import Path

root = Path("artifacts/dtr_atomic_followup")
exps = ["C04_no_content_persistence", "C05_shared_beta_mixture", "C06_component_beta_mixture"]

print("=== Checking Checkpoints and Manifests ===")
for exp in exps:
    p = root / exp / "s2" / "age_temporal" / "seed_0"
    manifest_path = p / "manifest.json"
    ckpt_path = p / "checkpoint_best.pt"
    metrics_path = p / "metrics.json"
    
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        print(f"\n{exp}:")
        print("  experiment_id:", manifest.get("experiment_id"))
        print("  architecture:", manifest.get("architecture"))
        print("  checkpoint path in manifest:", manifest.get("checkpoint"))
        print("  predictions_sha256:", manifest.get("predictions_sha256"))
    
    if ckpt_path.exists():
        h = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()
        print("  actual ckpt sha256:", h)

    if metrics_path.exists():
        metrics = json.loads(metrics_path.read_text())
        print("  metrics BCE:", metrics.get("bce"), "AUROC:", metrics.get("auroc"))
