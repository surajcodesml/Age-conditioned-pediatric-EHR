import os

for f in ["scripts/generate_encoder_report.py", "scratch/test_device.py"]:
    if os.path.exists(f):
        os.remove(f)
        print(f"Removed {f}")
