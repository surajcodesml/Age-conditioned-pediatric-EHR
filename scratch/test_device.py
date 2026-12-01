import torch

print("PyTorch Version:", torch.__version__)
print("CUDA Available:", torch.cuda.is_available())
import os
print("CPU Count:", os.cpu_count())
print("Torch Num Threads:", torch.get_num_threads())
