import os
import sys
import torch

print("Step 0: importing REPO_ROOT...")
from pathlib import Path
REPO_ROOT = Path("/home/suraj/Git/Age-conditioned-pediatric-EHR")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
sat_path = str(REPO_ROOT / "synthetic_age_temporal")
if sat_path not in sys.path:
    sys.path.append(sat_path)

import yaml
from baselines.dtr_c.model import DTRCModel
from synthetic_age_temporal.dataset_dtr import make_dtr_loaders

print("Step 1: Reading config...")
cfg_path = REPO_ROOT / "configs" / "gen9" / "a6_mass_aware_temporal_only.yaml"
with open(cfg_path) as f:
    cfg = yaml.safe_load(f)

print("Step 2: Loading dataset S1...")
data_dir = REPO_ROOT / "synthetic_age_temporal/outputs/data/seed20260922/controlled/S1"
train_loader, val_loader, test_loader, vocab, info = make_dtr_loaders(
    data_dir, batch_size=64, num_workers=0
)
print("Data loaded successfully! Vocab len:", len(vocab))

print("Step 3: Creating dev = torch.device('cuda:0')...")
dev = torch.device("cuda:0")

print("Step 4: Building model on CPU...")
model = DTRCModel(
    n_codes=info["n_codes"],
    n_targets=info["n_targets"],
    d_model=cfg.get("d_model", 64),
    arm=cfg.get("arm", "temporal_only"),
    encoder_type=cfg.get("encoder_type", "attention_pooling"),
    aggregation=cfg.get("aggregation", "mass_aware"),
    dropout=cfg.get("dropout", 0.0),
)
print("Model built on CPU!")

print("Step 5: Moving model to dev...")
model = model.to(dev)
torch.cuda.synchronize()
print("Model moved to dev successfully!")

print("Step 6: Getting 1 batch from train_loader...")
batch = next(iter(train_loader))
code_ids = batch["enc_code_ids"].to(dev)
code_mask = batch["enc_code_mask"].to(dev)
tau = batch["enc_tau"].to(dev)
padding_mask = batch["enc_padding_mask"].to(dev)
age = batch["age"].to(dev)
labels = batch["labels"].to(dev)
torch.cuda.synchronize()
print("Batch moved to dev successfully!")

print("Step 7: Forward pass...")
logits = model(code_ids, code_mask, tau, padding_mask, age)
torch.cuda.synchronize()
print("Forward pass OK! Logits shape:", logits.shape)

print("Step 8: Loss backward...")
criterion = torch.nn.BCEWithLogitsLoss()
loss = criterion(logits, labels)
loss.backward()
torch.cuda.synchronize()
print("Loss backward OK! Loss:", loss.item())

print("Step 9: Optimizer AdamW step...")
from torch.optim import AdamW
opt = AdamW(model.parameters(), lr=1e-3)
opt.step()
torch.cuda.synchronize()
print("Optimizer step OK!")

print("Step 10: Testing CachedPatientWindows...")
from baselines.dtr_c.profile_refit import CachedPatientWindows, run_profile_refit
train_cache = CachedPatientWindows.from_loader(model, train_loader, dev)
print("CachedPatientWindows created OK! n_samples =", train_cache.n_samples)

print("Step 11: Testing run_profile_refit...")
refit_res = run_profile_refit(model, train_cache, train_cache, max_iter=10)
print("run_profile_refit finished OK!", refit_res)
