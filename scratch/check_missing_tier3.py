from pathlib import Path

base = Path("/home/suraj/Git/Age-conditioned-pediatric-EHR/artifacts/gen9_arch_synth/phase2")

for arm in ["a6_mass_aware_temporal_only", "a7_backbone"]:
    arm_dir = base / arm
    existing = set()
    if arm_dir.exists():
        existing = {d.name for d in arm_dir.iterdir() if (d / "metrics.json").exists()}
    
    expected = set()
    for s in ["S0", "S1", "S2", "S3", "S5"]:
        for m in [42, 43, 44, 45, 46]:
            expected.add(f"{s}_d20260922_m{m}")
            
    missing = sorted(list(expected - existing))
    print(f"=== {arm} ===")
    print(f"Completed: {len(existing)}/25")
    print(f"Missing ({len(missing)}): {missing}\n")
