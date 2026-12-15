"""Oracle atomic checkpointing, exact mid-run resume, and compact probe-only weight loading."""
from __future__ import annotations

import copy
import os
from pathlib import Path
import tempfile
from typing import Any

import torch

from ddp_qexit_core import LoopedMoEQExitModel, ModelConfig


def _atomic_torch_save(payload: Any, target_path: Path) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target_path.name}.", suffix=".tmp", dir=str(target_path.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        torch.save(payload, tmp_path)
        os.replace(tmp_path, target_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def _to_cpu_tree(obj: Any) -> Any:
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().clone()
    if isinstance(obj, dict):
        return {k: _to_cpu_tree(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_to_cpu_tree(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_to_cpu_tree(v) for v in obj)
    return obj


def _move_opt_state_to_device(opt: torch.optim.Optimizer, device: torch.device) -> None:
    for state in opt.state.values():
        if isinstance(state, dict):
            for k, v in list(state.items()):
                if isinstance(v, torch.Tensor):
                    state[k] = v.to(device=device)


def save_training_checkpoint(ckpt_dir: str | Path, trainer_state: dict[str, Any]) -> Path:
    """Atomically saves compact inference weights separately from full training state."""
    out_dir = Path(ckpt_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rank0: LoopedMoEQExitModel = trainer_state["ranks"][0]
    opt0: torch.optim.Optimizer = trainer_state["optimizers"][0]

    # 1. Compact probe-only inference weights (ZERO optimizer tensors)
    weights_payload = {
        "model_state_dict": {k: v.detach().cpu().clone() for k, v in rank0.state_dict().items()},
        "model_config": rank0.config.to_dict(),
        "step": int(trainer_state["step"]),
    }
    _atomic_torch_save(weights_payload, out_dir / "weights.pt")

    # 2. Full training resume state (optimizer, hyperparameters, step, RNG states)
    cuda_rng = (
        [s.cpu().clone() for s in torch.cuda.get_rng_state_all()]
        if torch.cuda.is_available()
        else None
    )
    trainer_payload = {
        "optimizer_state_dict": _to_cpu_tree(opt0.state_dict()),
        "world_size": int(trainer_state["world_size"]),
        "lr": float(trainer_state["lr"]),
        "weight_decay": float(trainer_state["weight_decay"]),
        "bias_lr": float(trainer_state["bias_lr"]),
        "seed": int(trainer_state.get("seed", 0)),
        "step": int(trainer_state["step"]),
        "losses": [float(x) for x in trainer_state.get("losses", [])],
        "cpu_rng_state": torch.get_rng_state().cpu().clone(),
        "cuda_rng_state": cuda_rng,
    }
    _atomic_torch_save(trainer_payload, out_dir / "trainer_state.pt")
    return out_dir


def resume_training_from_checkpoint(
    ckpt_dir: str | Path,
    base_model_template: LoopedMoEQExitModel,
    *,
    device: torch.device | str = "cpu",
) -> dict[str, Any]:
    """Restores exact multi-rank weights, expert_bias, AdamW state, step, and PyTorch RNG."""
    dev = torch.device(device)
    in_dir = Path(ckpt_dir)
    weights_payload = torch.load(in_dir / "weights.pt", map_location=dev, weights_only=True)
    trainer_payload = torch.load(in_dir / "trainer_state.pt", map_location="cpu", weights_only=False)

    world_size = int(trainer_payload["world_size"])
    lr = float(trainer_payload["lr"])
    weight_decay = float(trainer_payload["weight_decay"])
    bias_lr = float(trainer_payload["bias_lr"])
    seed = int(trainer_payload.get("seed", 0))
    step = int(trainer_payload["step"])
    losses = list(trainer_payload.get("losses", []))

    ranks: list[LoopedMoEQExitModel] = []
    optimizers: list[torch.optim.AdamW] = []
    for _ in range(world_size):
        replica = copy.deepcopy(base_model_template).to(dev)
        replica.load_state_dict(weights_payload["model_state_dict"])
        replica.train()
        opt = torch.optim.AdamW(replica.parameters(), lr=lr, weight_decay=weight_decay)
        opt.load_state_dict(copy.deepcopy(trainer_payload["optimizer_state_dict"]))
        _move_opt_state_to_device(opt, dev)
        ranks.append(replica)
        optimizers.append(opt)

    # Restore exact PyTorch RNG states
    cpu_rng = trainer_payload.get("cpu_rng_state")
    if isinstance(cpu_rng, torch.Tensor):
        torch.set_rng_state(cpu_rng.to(dtype=torch.uint8, device="cpu"))
    cuda_rng = trainer_payload.get("cuda_rng_state")
    if cuda_rng is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.to(dtype=torch.uint8, device="cpu") for s in cuda_rng])

    return {
        "ranks": ranks,
        "optimizers": optimizers,
        "model": ranks[0],
        "world_size": world_size,
        "lr": lr,
        "weight_decay": weight_decay,
        "bias_lr": bias_lr,
        "seed": seed,
        "step": step,
        "losses": losses,
    }


def load_probe_only_weights(
    ckpt_dir: str | Path,
    device: torch.device | str = "cpu",
    *,
    base_model_template: LoopedMoEQExitModel | None = None,
) -> LoopedMoEQExitModel:
    """Loads strictly the compact inference weights without instantiating optimizer state."""
    dev = torch.device(device)
    weights_path = Path(ckpt_dir) / "weights.pt"
    payload = torch.load(weights_path, map_location=dev, weights_only=True)
    if base_model_template is not None:
        model = copy.deepcopy(base_model_template).to(dev)
    else:
        cfg = ModelConfig(**payload["model_config"])
        model = LoopedMoEQExitModel(cfg).to(dev)
    model.load_state_dict(payload["model_state_dict"])
    model.eval()
    return model
