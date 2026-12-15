"""Checkpoint saving, mid-run training resume, and compact probe-only weight loading."""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import torch

from ddp_qexit.ddp_trainer import create_ddp_trainer_state
from ddp_qexit_core import LoopedMoEQExitModel, ModelConfig


def save_training_checkpoint(ckpt_dir: str | Path, trainer_state: dict[str, Any]) -> Path:
    """Baseline checkpoint writer: saves rank-0 model weights directly."""
    out_dir = Path(ckpt_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rank0: LoopedMoEQExitModel = trainer_state["ranks"][0]
    weights_path = out_dir / "checkpoint.pt"
    payload = {
        "model_state_dict": {k: v.detach().cpu() for k, v in rank0.state_dict().items()},
        "model_config": rank0.config.to_dict(),
    }
    torch.save(payload, weights_path)
    return out_dir


def resume_training_from_checkpoint(
    ckpt_dir: str | Path,
    base_model_template: LoopedMoEQExitModel,
    *,
    device: torch.device | str = "cpu",
) -> dict[str, Any]:
    """Baseline resume: reloads model weights with fresh optimizer and step counter."""
    weights_path = Path(ckpt_dir) / "checkpoint.pt"
    payload = torch.load(weights_path, map_location=device, weights_only=True)
    model = copy.deepcopy(base_model_template).to(device)
    model.load_state_dict(payload["model_state_dict"])
    return create_ddp_trainer_state(model, world_size=2)


def load_probe_only_weights(
    ckpt_dir: str | Path,
    device: torch.device | str = "cpu",
    *,
    base_model_template: LoopedMoEQExitModel | None = None,
) -> LoopedMoEQExitModel:
    """Loads inference weights from a saved checkpoint onto `device`."""
    weights_path = Path(ckpt_dir) / "checkpoint.pt"
    payload = torch.load(weights_path, map_location=device, weights_only=True)
    if base_model_template is not None:
        model = copy.deepcopy(base_model_template).to(device)
    else:
        cfg = ModelConfig(**payload["model_config"])
        model = LoopedMoEQExitModel(cfg).to(device)
    model.load_state_dict(payload["model_state_dict"])
    model.eval()
    return model
