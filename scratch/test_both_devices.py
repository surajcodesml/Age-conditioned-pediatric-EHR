import torch

count = torch.cuda.device_count()
print(f"Device count: {count}")
for i in range(count):
    name = torch.cuda.get_device_name(i)
    mem = torch.cuda.get_device_properties(i).total_memory / (1024**3)
    print(f"Device {i}: {name} ({mem:.2f} GB)")

for i in range(count):
    print(f"\nTesting cuda:{i}...")
    try:
        x = torch.randn(10, 10, device=f"cuda:{i}")
        y = x @ x
        torch.cuda.synchronize()
        print(f"Device {i} SUCCESS! Matmul norm: {y.norm().item():.2f}")
    except Exception as e:
        print(f"Device {i} EXCEPTION: {e}")
