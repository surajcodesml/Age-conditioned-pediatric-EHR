from pathlib import Path

for phase in ["phase3", "phase4"]:
    p = Path(f"/home/suraj/Git/Age-conditioned-pediatric-EHR/artifacts/gen9_arch_synth/{phase}")
    print(f"=== {phase.upper()} ===")
    for item in p.rglob("*"):
        if item.is_file():
            print(f"  {item.relative_to(p)} ({item.stat().st_size} bytes)")
