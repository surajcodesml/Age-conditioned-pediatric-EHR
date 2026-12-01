import os
import torch
import torch.nn as nn

print("CUDA available:", torch.cuda.is_available())
dev = torch.device("cuda:0")

print("1. Testing Tensor to cuda...")
t = torch.randn(10, 10).to(dev)
torch.cuda.synchronize()
print("Tensor OK!")

print("2. Testing nn.Linear to cuda...")
lin = nn.Linear(64, 64).to(dev)
torch.cuda.synchronize()
print("Linear OK!")

print("3. Testing nn.Embedding to cuda...")
emb = nn.Embedding(566, 64).to(dev)
torch.cuda.synchronize()
print("Embedding OK!")

print("4. Testing nn.LayerNorm to cuda...")
ln = nn.LayerNorm(64).to(dev)
torch.cuda.synchronize()
print("LayerNorm OK!")

print("5. Testing nn.Sequential to cuda...")
seq = nn.Sequential(nn.Linear(64, 64), nn.GELU(), nn.Linear(64, 32)).to(dev)
torch.cuda.synchronize()
print("Sequential OK!")

print("6. Testing AttentionPoolingEncoder to cuda...")
from pathlib import Path
import sys
REPO_ROOT = Path("/home/suraj/Git/Age-conditioned-pediatric-EHR")
sys.path.insert(0, str(REPO_ROOT))
from baselines.dtr_c.model import AttentionPoolingEncoder
enc = AttentionPoolingEncoder(566, 64).to(dev)
torch.cuda.synchronize()
print("AttentionPoolingEncoder OK!")

print("7. Testing DTRCModel on CPU...")
from baselines.dtr_c.model import DTRCModel
m = DTRCModel(n_codes=566, n_targets=32, d_model=64, arm="temporal_only", aggregation="mass_aware")
print("DTRCModel on CPU created OK!")

print("8. Testing m.to(dev)...")
m = m.to(dev)
torch.cuda.synchronize()
print("DTRCModel m.to(dev) OK!")
