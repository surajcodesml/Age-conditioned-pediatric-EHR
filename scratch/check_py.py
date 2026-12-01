import sys
import torch

print("Executable:", sys.executable)
print("Torch:", torch.__version__)
print("HIP:", getattr(torch.version, "hip", None))
print("CUDA Available:", torch.cuda.is_available())
