import sys
from pathlib import Path

REPO_ROOT = Path("/home/suraj/Git/Age-conditioned-pediatric-EHR")
sys.path.insert(0, str(REPO_ROOT))

import torch
from torch.utils.data import DataLoader
from model_new.data import TensorizedPretrainDataset, make_collate, dataloader_worker_init
from baselines.mimic.runner import make_cp_collate, configure_dataloader_multiprocessing

configure_dataloader_multiprocessing(4)
tdir = REPO_ROOT / "data/processed/tensorized_flat"
vocab_path = REPO_ROOT / "data/processed/code_vocab.json"
ds = TensorizedPretrainDataset(tdir / "val", vocab_path, max_seq_len=256)
collate = make_cp_collate(make_collate("one_hot"))
loader = DataLoader(
    ds,
    batch_size=32,
    shuffle=False,
    collate_fn=collate,
    num_workers=4,
    pin_memory=True,
    worker_init_fn=dataloader_worker_init,
)
for batch in loader:
    print("SUCCESS: DataLoader multi-worker batch received! enc_code_ids shape:", batch["enc_code_ids"].shape, flush=True)
    break
