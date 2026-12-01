import os
import torch
import torch.nn as nn

print("ROCR_VISIBLE_DEVICES:", os.environ.get("ROCR_VISIBLE_DEVICES"))
dev = torch.device("cuda:0")

for dim in [64, 65, 66, 128]:
    print(f"\nTesting nn.Linear({dim}, 64) on cuda:0...")
    try:
        lin = nn.Linear(dim, 64).to(dev)
        x = torch.randn(64, dim, device=dev)
        y = lin(x)
        torch.cuda.synchronize()
        print(f"Dimension {dim} SUCCESS! Output shape: {y.shape}")
    except Exception as e:
        print(f"Dimension {dim} FAILED: {e}")
