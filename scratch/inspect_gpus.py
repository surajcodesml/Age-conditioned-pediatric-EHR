import torch
import os

print("=== Torch & ROCm Info ===")
print("torch version:", torch.__version__)
print("ROCm / HIP version:", getattr(torch.version, "hip", None))
print("CUDA available:", torch.cuda.is_available())
print("Device count:", torch.cuda.device_count())

for i in range(torch.cuda.device_count()):
    props = torch.cuda.get_device_properties(i)
    print(f"\n--- Device {i} ---")
    print("Name:", props.name)
    print("Total Memory:", round(props.total_memory / (1024**3), 2), "GB")
    print("Major.Minor:", f"{props.major}.{props.minor}")
    print("Multi-processor count:", props.multi_processor_count)
    
print("\n=== Environment Variables ===")
for k in ["HSA_OVERRIDE_GFX_VERSION", "HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"]:
    print(f"{k} = {os.environ.get(k)}")

print("\n=== Testing Tensor Ops on Each Device ===")
for i in range(torch.cuda.device_count()):
    try:
        dev = f"cuda:{i}"
        x = torch.randn(500, 500, device=dev)
        y = torch.matmul(x, x)
        print(f"Device {i} test PASS! norm = {y.norm().item():.2f}")
    except Exception as e:
        print(f"Device {i} test FAIL: {e}")
