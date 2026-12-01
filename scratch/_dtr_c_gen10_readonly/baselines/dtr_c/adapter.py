"""DTR-C adapters for Synthetic benchmark, MIMIC pretraining, and NCH finetuning."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]

from baselines.common.interface import BaselineModel, ModelOutput
from baselines.common.registry import register_baseline
from baselines.dtr_c.model import DTRCModel


def ensure_encounter_batch(batch: dict[str, Any], max_codes_per_encounter: int = 32) -> dict[str, Any]:
    """Ensure batch has encounter-level keys (enc_code_ids, enc_code_mask, enc_tau, enc_padding_mask)."""
    if "enc_code_ids" in batch:
        return batch

    # Convert token-level representation to encounter-level
    code_ids = batch["code_ids"] if "code_ids" in batch else batch.get("code_indices")
    padding_mask = batch["padding_mask"] if "padding_mask" in batch else None
    if padding_mask is None and "attention_mask" in batch:
        padding_mask = ~batch["attention_mask"]
    tau = batch["tau"] if "tau" in batch else batch.get("timestamps_days")
    age = batch["age"] if "age" in batch else batch.get("age_years")
    if age is not None and age.dim() > 1:
        age = age.max(dim=1).values

    B, L = code_ids.shape
    device = code_ids.device

    # Token-level fallback: treat each non-pad token as an encounter with 1 code
    enc_code_ids = code_ids.unsqueeze(-1)  # [B, L, 1]
    enc_code_mask = (~padding_mask).unsqueeze(-1)  # [B, L, 1]
    enc_padding_mask = padding_mask  # [B, L]
    if tau.dim() == 1:
        enc_tau = tau.unsqueeze(-1).expand(B, L)
    else:
        enc_tau = tau

    out = dict(batch)
    out.update({
        "enc_code_ids": enc_code_ids,
        "enc_code_mask": enc_code_mask,
        "enc_tau": enc_tau,
        "enc_padding_mask": enc_padding_mask,
        "age": age,
    })
    return out


@register_baseline("dtr_c")
class DTRCAdapter(BaselineModel, nn.Module):
    """Adapter for DTR-C (Variant C) model conforming to the BaselineModel interface."""

    def __init__(
        self,
        arm: Literal[
            "age_temporal",
            "temporal_only",
            "age_only",
            "no_explicit_age",
            "global_decay",
            "uniform_relevance",
        ] = "age_temporal",
        n_codes: int = 566,
        n_types: int = 4,
        n_targets: int = 32,
        d_model: int = 64,
        dropout: float = 0.0,
        encoder_type: Literal["deepsets", "attention_pooling", "transformer"] = "deepsets",
        encoder_kwargs: dict[str, Any] | None = None,
        prevalence_prior: torch.Tensor | None = None,
    ) -> None:
        nn.Module.__init__(self)
        self.arm = arm
        self._n_codes = n_codes
        self._n_types = n_types
        self._n_targets = n_targets
        self._d_model = d_model
        self.dropout = dropout
        self.encoder_type = encoder_type
        self.encoder_kwargs = encoder_kwargs or {}

        self.model = DTRCModel(
            n_codes=n_codes,
            n_targets=n_targets,
            d_model=d_model,
            arm=arm,
            encoder_type=encoder_type,
            encoder_kwargs=self.encoder_kwargs,
            dropout=dropout,
            prevalence_prior=prevalence_prior,
        )

    @property
    def name(self) -> str:
        if self.encoder_type == "deepsets":
            return f"dtr_c_{self.arm}"
        return f"dtr_c_{self.encoder_type}_{self.arm}"

    @property
    def has_age_input(self) -> bool:
        return self.arm != "no_explicit_age"

    @property
    def has_time_input(self) -> bool:
        return self.arm not in ("age_only", "no_explicit_age")

    @property
    def model_card(self) -> dict[str, Any]:
        total_p = sum(p.numel() for p in self.parameters())
        trainable_p = sum(p.numel() for p in self.parameters() if p.requires_grad)
        emb_p = self.model.encounter_encoder.code_emb.weight.numel()
        return {
            "name": self.name,
            "arm": self.arm,
            "architecture": "DTR-C (Variant C, Content-Dependent Decay + Raw Additive)",
            "trainable_params": trainable_p,
            "embedding_params": emb_p,
            "total_params": total_p,
            "layers": 1,
            "heads": 1,
            "hidden_size": self._d_model,
            "ffn_size": self._d_model,
            "max_seq_len": 96,
            "beta": float(self.model.beta.item()),
            "theta0": float(self.model.theta0.item()),
            "beta_trainable": bool(self.model.beta.requires_grad),
        }

    def predict(self, batch: dict[str, torch.Tensor]) -> ModelOutput:
        self.model.eval()
        with torch.no_grad():
            b = ensure_encounter_batch(batch)
            parts = self.model(
                enc_code_ids=b["enc_code_ids"],
                enc_code_mask=b["enc_code_mask"],
                enc_tau=b["enc_tau"],
                enc_padding_mask=b["enc_padding_mask"],
                age=b["age"],
                return_parts=True,
            )
            return ModelOutput(
                logits=parts["logits"],
                patient_repr=parts["h"],
                extras={
                    "history_logit": parts["history_logit"],
                    "age_logit": parts["age_logit"],
                    "lambda": parts["lambda"],
                    "g": parts["g"],
                    "w": parts["w"],
                },
            )

    def training_step(self, batch: dict[str, torch.Tensor]) -> dict[str, Any]:
        self.model.train()
        b = ensure_encounter_batch(batch)
        logits = self.model(
            enc_code_ids=b["enc_code_ids"],
            enc_code_mask=b["enc_code_mask"],
            enc_tau=b["enc_tau"],
            enc_padding_mask=b["enc_padding_mask"],
            age=b["age"],
        )
        labels = b["labels"] if "labels" in b else b["target_codes"]
        loss = F.binary_cross_entropy_with_logits(logits, labels.float())
        return {"loss": loss, "logits": logits}

    def get_optimizer_groups(self, lr: float, weight_decay: float) -> list[dict]:
        temporal_params = [self.model.theta0]
        if self.model.beta.requires_grad:
            temporal_params.append(self.model.beta)
        temporal_ids = {id(p) for p in temporal_params}
        base_params = [p for p in self.parameters() if id(p) not in temporal_ids and p.requires_grad]

        return [
            {"params": base_params, "lr": lr, "weight_decay": weight_decay},
            {"params": temporal_params, "lr": max(lr * 5.0, 1e-2), "weight_decay": 0.0},
        ]

    def save_checkpoint(self, path: Path) -> None:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), path / "checkpoint.pt")
        with (path / "config.json").open("w") as f:
            json.dump(self.model_card, f, indent=2)

    def load_checkpoint(self, path: Path) -> None:
        path = Path(path)
        ckpt = path / "checkpoint.pt"
        if not ckpt.exists():
            ckpt = path / "best_checkpoint.pt"
        state = torch.load(ckpt, map_location="cpu", weights_only=True)
        self.load_state_dict(state)


@register_baseline("dtr_c_attention")
class DTRCAttentionAdapter(DTRCAdapter):
    """Adapter for DTR-C with Learnable Attention Pooling encounter encoder (E01)."""

    def __init__(self, **kwargs: Any) -> None:
        kwargs["encoder_type"] = "attention_pooling"
        super().__init__(**kwargs)


@register_baseline("dtr_c_transformer")
class DTRCTransformerAdapter(DTRCAdapter):
    """Adapter for DTR-C with Intra-Encounter Transformer encoder (E02)."""

    def __init__(self, **kwargs: Any) -> None:
        kwargs["encoder_type"] = "transformer"
        super().__init__(**kwargs)


# MIMIC and NCH Stage-1/Stage-2 Production Adapters
class MIMICDTRCAdapter(torch.nn.Module):
    """Production Adapter for MIMIC Stage-1 Next-Visit Pretraining with DTR-C.

    - Uses frozen BGE code table + trainable Linear(BGE->d_model) projection.
    - Zero-initialized prediction layers for numerical stability on |V|~30k.
    - Raw additive aggregation retaining evidence magnitude.
    - Trainable theta0; beta trainable if age_temporal, frozen at 0 if temporal_only.
    """

    def __init__(
        self,
        n_codes: int,
        arm: str = "age_temporal",
        d_model: int = 64,
        dropout: float = 0.0,
        encoder_type: str = "deepsets",
        encoder_kwargs: dict[str, Any] | None = None,
        bge_path: Path | None = None,
    ) -> None:
        super().__init__()
        valid_arms = ("temporal_only", "age_temporal")
        if arm not in valid_arms:
            raise ValueError(f"DTR-C MIMIC arms are {'|'.join(valid_arms)}, got {arm!r}")

        self.arm = arm
        self.n_codes = n_codes
        self.d_model = d_model
        self.n_emb_codes = n_codes + 2
        self.encoder_type = encoder_type
        self.encoder_kwargs = encoder_kwargs or {}

        self.model = DTRCModel(
            n_codes=self.n_emb_codes,
            n_targets=n_codes,
            d_model=d_model,
            arm=arm,
            encoder_type=encoder_type,
            encoder_kwargs=self.encoder_kwargs,
            dropout=dropout,
        )

        # Frozen BGE table initialization
        self._init_frozen_bge_code_table(bge_path=bge_path)

        # Zero-init prediction head for ~30k multilabel stability
        last_layer = self.model.history_head[-1]
        if isinstance(last_layer, torch.nn.Linear):
            torch.nn.init.zeros_(last_layer.weight)
            if last_layer.bias is not None:
                torch.nn.init.zeros_(last_layer.bias)
        if self.model.age_head is not None:
            torch.nn.init.zeros_(self.model.age_head.weight)
            if self.model.age_head.bias is not None:
                torch.nn.init.zeros_(self.model.age_head.bias)
        if hasattr(self.model, "bias") and isinstance(self.model.bias, torch.nn.Parameter):
            torch.nn.init.zeros_(self.model.bias)

    def _init_frozen_bge_code_table(self, bge_path: Path | None = None) -> None:
        path = bge_path or (REPO_ROOT / "data/processed/bge_embeddings.pt")
        if not path.exists():
            # Fallback for environments without preprocessed BGE embeddings (e.g. testing)
            table = torch.randn(self.n_emb_codes, 768)
        else:
            obj = torch.load(path, map_location="cpu", weights_only=False)
            table = obj["embeddings"] if isinstance(obj, dict) else obj
            table = table.float()

        if table.shape[0] < self.n_emb_codes:
            pad_rows = torch.zeros(self.n_emb_codes - table.shape[0], table.shape[1])
            table = torch.cat([table, pad_rows], dim=0)

        table = table[: self.n_emb_codes].contiguous()
        enc = self.model.encounter_encoder
        if hasattr(enc, "code_emb"):
            del enc.code_emb
        enc.register_buffer("code_emb_table", table, persistent=True)
        enc.n_emb_codes = self.n_emb_codes
        enc.code_proj = torch.nn.Linear(table.shape[1], self.d_model, bias=False)
        torch.nn.init.xavier_uniform_(enc.code_proj.weight)

    @property
    def model_card(self) -> dict[str, Any]:
        return {
            "model": f"dtr_c_{self.arm}",
            "arm": self.arm,
            "architecture": f"DTR-C ({self.encoder_type}, MIMIC Stage-1 Pretraining)",
            "encoder_type": self.encoder_type,
            "d_model": self.d_model,
            "n_codes": self.n_codes,
            "n_targets": self.n_codes,
            "beta": float(self.model.beta.item()),
            "theta0": float(self.model.theta0.item()),
            "beta_trainable": bool(self.model.beta.requires_grad),
        }

    def forward(self, batch: dict[str, Any]) -> torch.Tensor:
        b = ensure_encounter_batch(batch)
        return self.model(
            enc_code_ids=b["enc_code_ids"],
            enc_code_mask=b["enc_code_mask"],
            enc_tau=b["enc_tau"],
            enc_padding_mask=b["enc_padding_mask"],
            age=b["age"],
        )

    def training_step(self, batch: dict[str, Any]) -> dict[str, Any]:
        self.model.train()
        logits = self.forward(batch).clamp(-20.0, 20.0)
        labels = batch["labels"] if "labels" in batch else batch["target_codes"]
        loss = F.binary_cross_entropy_with_logits(logits, labels.float())
        return {"loss": loss, "logits": logits}

    def predict(self, batch: dict[str, Any]) -> dict[str, Any]:
        self.model.eval()
        with torch.no_grad():
            b = ensure_encounter_batch(batch)
            parts = self.model(
                enc_code_ids=b["enc_code_ids"],
                enc_code_mask=b["enc_code_mask"],
                enc_tau=b["enc_tau"],
                enc_padding_mask=b["enc_padding_mask"],
                age=b["age"],
                return_parts=True,
            )
            return {
                "logits": parts["logits"].clamp(-20.0, 20.0),
                "patient_repr": parts["h"],
                "extras": {
                    "history_logit": parts["history_logit"],
                    "age_logit": parts["age_logit"],
                    "lambda": parts["lambda"],
                    "g": parts["g"],
                    "w": parts["w"],
                },
            }

    def get_optimizer_groups(self, lr: float, weight_decay: float) -> list[dict]:
        temporal_params = [self.model.theta0]
        if self.model.beta.requires_grad:
            temporal_params.append(self.model.beta)
        temporal_ids = {id(p) for p in temporal_params}
        base_params = [p for p in self.parameters() if id(p) not in temporal_ids and p.requires_grad]

        return [
            {"params": base_params, "lr": lr, "weight_decay": weight_decay},
            {"params": temporal_params, "lr": max(lr * 5.0, 1e-2), "weight_decay": 0.0},
        ]

    def save_checkpoint(self, path: Path) -> None:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), path / "checkpoint.pt")
        with (path / "config.json").open("w") as f:
            json.dump(self.model_card, f, indent=2)

    def load_checkpoint(self, path: Path) -> None:
        path = Path(path)
        ckpt = path / "best_checkpoint.pt"
        if not ckpt.exists():
            ckpt = path / "checkpoint.pt"
        state = torch.load(ckpt, map_location="cpu", weights_only=True)
        self.load_state_dict(state)


class NCHDTRCAdapter(torch.nn.Module):
    """Production Adapter for NCH Stage-2 Pediatric Finetuning with DTR-C.

    - Inherits architecture from DTRCModel.
    - Loads Stage-1 MIMIC encoder weights and temporal decay parameters.
    - arm='temporal_only': beta frozen at 0.
    - arm='age_temporal': beta initialized at 0, trainable.
    - arm='age_temporal_calibrated': beta initialized at 0, calibrated/staged schedule.
    """

    def __init__(
        self,
        n_codes: int,
        arm: str = "age_temporal",
        d_model: int = 64,
        dropout: float = 0.0,
        encoder_type: str = "deepsets",
        encoder_kwargs: dict[str, Any] | None = None,
        bge_path: Path | None = None,
    ) -> None:
        super().__init__()
        valid_arms = ("temporal_only", "age_temporal", "age_temporal_calibrated")
        if arm not in valid_arms:
            raise ValueError(f"DTR-C NCH arms are {'|'.join(valid_arms)}, got {arm!r}")

        self.arm = arm
        self.n_codes = n_codes
        self.d_model = d_model
        self.n_emb_codes = n_codes + 2
        self.encoder_type = encoder_type
        self.encoder_kwargs = encoder_kwargs or {}

        # DTRCModel arm setting: calibrated uses age_temporal structure
        model_arm = "age_temporal" if arm in ("age_temporal", "age_temporal_calibrated") else arm

        self.model = DTRCModel(
            n_codes=self.n_emb_codes,
            n_targets=n_codes,
            d_model=d_model,
            arm=model_arm,
            encoder_type=encoder_type,
            encoder_kwargs=self.encoder_kwargs,
            dropout=dropout,
        )

        # Frozen BGE table initialization
        self._init_frozen_bge_code_table(bge_path=bge_path)

    def _init_frozen_bge_code_table(self, bge_path: Path | None = None) -> None:
        path = bge_path or (REPO_ROOT / "data/processed/bge_embeddings.pt")
        if not path.exists():
            table = torch.randn(self.n_emb_codes, 768)
        else:
            obj = torch.load(path, map_location="cpu", weights_only=False)
            table = obj["embeddings"] if isinstance(obj, dict) else obj
            table = table.float()

        if table.shape[0] < self.n_emb_codes:
            pad_rows = torch.zeros(self.n_emb_codes - table.shape[0], table.shape[1])
            table = torch.cat([table, pad_rows], dim=0)

        table = table[: self.n_emb_codes].contiguous()
        enc = self.model.encounter_encoder
        if hasattr(enc, "code_emb"):
            del enc.code_emb
        enc.register_buffer("code_emb_table", table, persistent=True)
        enc.n_emb_codes = self.n_emb_codes
        enc.code_proj = torch.nn.Linear(table.shape[1], self.d_model, bias=False)
        torch.nn.init.xavier_uniform_(enc.code_proj.weight)

    def load_stage1_checkpoint(self, ckpt_dir: Path) -> None:
        """Load pretrained Stage-1 encoder and temporal parameters from MIMIC checkpoint."""
        ckpt_path = ckpt_dir / "best_checkpoint.pt"
        if not ckpt_path.exists():
            ckpt_path = ckpt_dir / "checkpoint.pt"
        if not ckpt_path.exists():
            raise FileNotFoundError(f"No checkpoint found in {ckpt_dir}")

        state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        # Filter matching weights (encoder, temporal parameters)
        model_sd = self.state_dict()
        filtered_sd = {
            k: v for k, v in state.items()
            if k in model_sd and model_sd[k].shape == v.shape
        }
        self.load_state_dict(filtered_sd, strict=False)

        # Enforce Stage-2 contract: beta starts at 0 for all arms
        self.model.beta.data.zero_()
        if self.arm == "temporal_only":
            self.model.beta.requires_grad_(False)
        elif self.arm in ("age_temporal", "age_temporal_calibrated"):
            self.model.beta.requires_grad_(True)

    @property
    def model_card(self) -> dict[str, Any]:
        return {
            "model": f"dtr_c_{self.arm}",
            "arm": self.arm,
            "architecture": f"DTR-C ({self.encoder_type}, NCH Stage-2 Finetuning)",
            "encoder_type": self.encoder_type,
            "d_model": self.d_model,
            "n_codes": self.n_codes,
            "n_targets": self.n_codes,
            "beta": float(self.model.beta.item()),
            "theta0": float(self.model.theta0.item()),
            "beta_trainable": bool(self.model.beta.requires_grad),
        }

    def forward(self, batch: dict[str, Any]) -> torch.Tensor:
        b = ensure_encounter_batch(batch)
        return self.model(
            enc_code_ids=b["enc_code_ids"],
            enc_code_mask=b["enc_code_mask"],
            enc_tau=b["enc_tau"],
            enc_padding_mask=b["enc_padding_mask"],
            age=b["age"],
        )

    def training_step(self, batch: dict[str, Any]) -> dict[str, Any]:
        self.model.train()
        logits = self.forward(batch).clamp(-20.0, 20.0)
        labels = batch["labels"] if "labels" in batch else batch["target_codes"]
        loss = F.binary_cross_entropy_with_logits(logits, labels.float())
        return {"loss": loss, "logits": logits}

    def predict(self, batch: dict[str, Any]) -> dict[str, Any]:
        self.model.eval()
        with torch.no_grad():
            b = ensure_encounter_batch(batch)
            parts = self.model(
                enc_code_ids=b["enc_code_ids"],
                enc_code_mask=b["enc_code_mask"],
                enc_tau=b["enc_tau"],
                enc_padding_mask=b["enc_padding_mask"],
                age=b["age"],
                return_parts=True,
            )
            return {
                "logits": parts["logits"].clamp(-20.0, 20.0),
                "patient_repr": parts["h"],
                "extras": {
                    "history_logit": parts["history_logit"],
                    "age_logit": parts["age_logit"],
                    "lambda": parts["lambda"],
                    "g": parts["g"],
                    "w": parts["w"],
                },
            }

    def get_optimizer_groups(
        self,
        lr: float,
        weight_decay: float,
        temporal_lr: float | None = None,
    ) -> list[dict]:
        temporal_params = [self.model.theta0]
        if self.model.beta.requires_grad:
            temporal_params.append(self.model.beta)
        temporal_ids = {id(p) for p in temporal_params}
        base_params = [p for p in self.parameters() if id(p) not in temporal_ids and p.requires_grad]

        t_lr = temporal_lr if temporal_lr is not None else (1e-3 if self.arm == "age_temporal_calibrated" else max(lr * 5.0, 1e-2))
        return [
            {"params": base_params, "lr": lr, "weight_decay": weight_decay},
            {"params": temporal_params, "lr": t_lr, "weight_decay": 0.0},
        ]

    def save_checkpoint(self, path: Path) -> None:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), path / "checkpoint.pt")
        with (path / "config.json").open("w") as f:
            json.dump(self.model_card, f, indent=2)

    def load_checkpoint(self, path: Path) -> None:
        path = Path(path)
        ckpt = path / "best_checkpoint.pt"
        if not ckpt.exists():
            ckpt = path / "checkpoint.pt"
        state = torch.load(ckpt, map_location="cpu", weights_only=True)
        self.load_state_dict(state)

    def forward(self, batch: dict[str, Any]) -> torch.Tensor:
        b = ensure_encounter_batch(batch)
        return self.model(
            enc_code_ids=b["enc_code_ids"],
            enc_code_mask=b["enc_code_mask"],
            enc_tau=b["enc_tau"],
            enc_padding_mask=b["enc_padding_mask"],
            age=b["age"],
        )

