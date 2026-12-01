import os
import subprocess
import sys

env = os.environ.copy()
# Do NOT force 11.0.0! The GPU is natively gfx1201!
if "HSA_OVERRIDE_GFX_VERSION" in env:
    del env["HSA_OVERRIDE_GFX_VERSION"]

cmd = [
    "/home/suraj/miniconda3/envs/ehr/bin/python3",
    "scripts/gen9/run_arm.py",
    "--config", "configs/gen9/a6_mass_aware_temporal_only.yaml",
    "--scenario", "S1",
    "--data-seed", "20260922",
    "--model-seed", "42",
    "--phase", "phase2",
    "--device", "cuda"
]

print("Launching run_arm.py on native gfx1201 GPU...")
res = subprocess.run(cmd, env=env, text=True)
print("Process finished with return code:", res.returncode)
sys.exit(res.returncode)
