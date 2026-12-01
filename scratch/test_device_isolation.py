import os
import subprocess

tests = [
    {"name": "No env", "env": {}},
    {"name": "ROCR_VISIBLE_DEVICES=0", "env": {"ROCR_VISIBLE_DEVICES": "0"}},
    {"name": "HIP_VISIBLE_DEVICES=0", "env": {"HIP_VISIBLE_DEVICES": "0"}},
    {"name": "CUDA_VISIBLE_DEVICES=0", "env": {"CUDA_VISIBLE_DEVICES": "0"}},
    {"name": "ROCR+CUDA=0", "env": {"ROCR_VISIBLE_DEVICES": "0", "CUDA_VISIBLE_DEVICES": "0"}},
]

code = """
import torch
print(f"Device count: {torch.cuda.device_count()}")
for i in range(torch.cuda.device_count()):
    print(f"  [{i}]: {torch.cuda.get_device_name(i)}")
x = torch.randn(10, 10, device='cuda:0')
y = x @ x
print("  cuda:0 test OK! Norm:", round(y.norm().item(), 2))
"""

for t in tests:
    print(f"\n=== Testing: {t['name']} ===")
    env = os.environ.copy()
    env.update(t["env"])
    res = subprocess.run(
        ["/home/suraj/miniconda3/envs/ehr/bin/python3", "-c", code],
        env=env,
        capture_output=True,
        text=True
    )
    print("Return code:", res.returncode)
    if res.stdout:
        print("STDOUT:", res.stdout.strip())
    if res.stderr:
        print("STDERR:", res.stderr.strip()[:200])
