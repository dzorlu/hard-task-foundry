from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F

from inkling_hs.config import CompactHSConfig
from inkling_hs.model_stub import CompactInklingHS

_HF_PREFIX = "model.llm."


class CompactInklingHSStateDictAdapter:
    """
    Bidirectional `model.llm.*` Hugging Face <-> `miles` TorchTitan (`CompactInklingHS`) state-dict adapter.
    """

    @staticmethod
    def _stage_to_flat(stage: str, stage_idx: int, cfg: CompactHSConfig) -> int:
        n_pre = len(cfg.prelude_layer_ids)
        n_core = len(cfg.core_layer_ids)
        if stage == "prelude":
            return stage_idx
        if stage == "core":
            return n_pre + stage_idx
        if stage == "coda":
            return n_pre + n_core + stage_idx
        raise KeyError(f"Unknown stage {stage!r}")

    @staticmethod
    def _flat_to_stage(flat_idx: int, cfg: CompactHSConfig) -> tuple[str, int]:
        n_pre = len(cfg.prelude_layer_ids)
        n_core = len(cfg.core_layer_ids)
        n_coda = len(cfg.coda_layer_ids)
        if 0 <= flat_idx < n_pre:
            return "prelude", flat_idx
        if n_pre <= flat_idx < n_pre + n_core:
            return "core", flat_idx - n_pre
        if n_pre + n_core <= flat_idx < n_pre + n_core + n_coda:
            return "coda", flat_idx - n_pre - n_core
        raise IndexError(f"Layer index {flat_idx} out of range")

    @classmethod
    def to_hf(
        cls,
        miles_state_dict: dict[str, torch.Tensor],
        cfg: CompactHSConfig,
    ) -> dict[str, torch.Tensor]:
        hf_sd: dict[str, torch.Tensor] = {}
        pending_w1: dict[int, torch.Tensor] = {}
        pending_w3: dict[int, torch.Tensor] = {}

        for key, val in miles_state_dict.items():
            if key.endswith("route_scale_buf"):
                continue
            t = val.to(torch.bfloat16)

            if key == "tok_embeddings.weight":
                hf_sd[f"{_HF_PREFIX}embed.weight"] = t.clone()
                continue
            if key in ("output.weight", "lm_head.weight"):
                hf_sd[f"{_HF_PREFIX}unembed.weight"] = t[: cfg.unpadded_vocab_size].clone()
                continue
            if key in ("embed_norm.weight", "norm.weight", "coda_read_weights"):
                hf_sd[f"{_HF_PREFIX}{key}"] = t.clone()
                continue

            parts = key.split(".", 2)
            if len(parts) == 3 and parts[0] in ("prelude", "core", "coda"):
                stage, s_idx_str, rest = parts[0], parts[1], parts[2]
                flat_idx = cls._stage_to_flat(stage, int(s_idx_str), cfg)
                l_pref = f"{_HF_PREFIX}layers.{flat_idx}."

                if rest == "ffn.router_gate.weight":
                    hf_sd[f"{l_pref}mlp.gate.weight"] = t.clone()
                elif rest == "ffn.expert_bias":
                    hf_sd[f"{l_pref}mlp.gate.bias"] = t.clone()
                elif rest == "ffn.w1":
                    pending_w1[flat_idx] = t
                elif rest == "ffn.w3":
                    pending_w3[flat_idx] = t
                elif rest == "ffn.w2":
                    hf_sd[f"{l_pref}mlp.experts.down_proj"] = t.clone()
                elif rest == "ffn.w_gate.weight":
                    hf_sd[f"{l_pref}mlp.gate_proj.weight"] = t.clone()
                elif rest == "ffn.w_up.weight":
                    hf_sd[f"{l_pref}mlp.up_proj.weight"] = t.clone()
                elif rest == "ffn.w_down.weight":
                    hf_sd[f"{l_pref}mlp.down_proj.weight"] = t.clone()
                else:
                    hf_sd[f"{l_pref}{rest}"] = t.clone()
            else:
                hf_sd[f"{_HF_PREFIX}{key}"] = t.clone()

        for flat_idx, w1 in sorted(pending_w1.items()):
            w3 = pending_w3[flat_idx]
            hf_sd[f"{_HF_PREFIX}layers.{flat_idx}.mlp.experts.gate_up_proj"] = torch.cat([w1, w3], dim=1).contiguous()

        return hf_sd

    @classmethod
    def from_hf(
        cls,
        hf_state_dict: dict[str, torch.Tensor],
        cfg: CompactHSConfig,
    ) -> dict[str, torch.Tensor]:
        miles_sd: dict[str, torch.Tensor] = {}

        for raw_key, val in hf_state_dict.items():
            sub = raw_key[len(_HF_PREFIX) :] if raw_key.startswith(_HF_PREFIX) else raw_key

            if sub == "embed.weight":
                if val.shape[0] < cfg.vocab_size:
                    pad_rows = val[:1].expand(cfg.vocab_size - val.shape[0], -1)
                    miles_sd["tok_embeddings.weight"] = torch.cat([val, pad_rows], dim=0)
                else:
                    miles_sd["tok_embeddings.weight"] = val[: cfg.vocab_size].clone()
                continue
            if sub == "unembed.weight":
                if val.shape[0] < cfg.vocab_size:
                    pad_rows = val[:1].expand(cfg.vocab_size - val.shape[0], -1)
                    miles_sd["output.weight"] = torch.cat([val, pad_rows], dim=0)
                else:
                    miles_sd["output.weight"] = val[: cfg.vocab_size].clone()
                continue
            if sub in ("embed_norm.weight", "norm.weight", "coda_read_weights"):
                miles_sd[sub] = val.clone()
                continue

            if sub.startswith("layers."):
                parts = sub.split(".", 2)
                flat_idx, rest = int(parts[1]), parts[2]
                stage, s_idx = cls._flat_to_stage(flat_idx, cfg)
                s_pref = f"{stage}.{s_idx}."

                if rest == "mlp.gate.weight":
                    miles_sd[f"{s_pref}ffn.router_gate.weight"] = val.clone()
                elif rest == "mlp.gate.bias":
                    miles_sd[f"{s_pref}ffn.expert_bias"] = val.clone()
                elif rest == "mlp.route_scale":
                    miles_sd[f"{s_pref}ffn.route_scale_buf"] = val.clone()
                elif rest == "mlp.experts.gate_up_proj":
                    e, two_f, d = val.shape
                    f_dim = two_f // 2
                    deint = val.view(e, f_dim, 2, d)
                    miles_sd[f"{s_pref}ffn.w1"] = deint[:, :, 0, :].contiguous()
                    miles_sd[f"{s_pref}ffn.w3"] = deint[:, :, 1, :].contiguous()
                elif rest == "mlp.experts.down_proj":
                    miles_sd[f"{s_pref}ffn.w2"] = val.clone()
                elif rest == "mlp.gate_proj.weight":
                    miles_sd[f"{s_pref}ffn.w_gate.weight"] = val.clone()
                elif rest == "mlp.up_proj.weight":
                    miles_sd[f"{s_pref}ffn.w_up.weight"] = val.clone()
                elif rest == "mlp.down_proj.weight":
                    miles_sd[f"{s_pref}ffn.w_down.weight"] = val.clone()
                else:
                    miles_sd[f"{s_pref}{rest}"] = val.clone()
            else:
                miles_sd[sub] = val.clone()

        return miles_sd


def load_compact_inkling_checkpoint(
    checkpoint_dir: str | Path,
    *,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.bfloat16,
    num_passes: int | None = None,
    use_settled_replay: bool = False,
) -> tuple[CompactInklingHS, torch.Tensor]:
    """Loads an exported `CompactInklingHS` checkpoint directory for `miles` rollout/training."""
    ckpt = Path(checkpoint_dir)
    cfg = CompactHSConfig.from_json(ckpt / "compact_hs_config.json")
    if num_passes is not None:
        cfg = CompactHSConfig(**{**cfg.to_dict(), "default_passes": int(num_passes)})

    new_to_old: torch.Tensor = torch.load(ckpt / "new_to_old.pt", map_location="cpu", weights_only=True)
    model = CompactInklingHS(cfg).to(device=device, dtype=dtype)
    model.default_settled_replay_in_forward = bool(use_settled_replay)

    raw_hf_sd: dict[str, torch.Tensor] = torch.load(
        ckpt / "model_state.pt", map_location=device, weights_only=True
    )
    clean_sd = CompactInklingHSStateDictAdapter.from_hf(raw_hf_sd, cfg)
    model.load_state_dict(clean_sd, strict=False)
    model.project_row_norms()
    return model, new_to_old


def compute_packed_token_logprobs(
    model: CompactInklingHS,
    tokens: torch.Tensor,
    cu_seqlens: torch.Tensor | None = None,
    positions: torch.Tensor | None = None,
    *,
    response_mask: torch.Tensor | None = None,
    num_passes: int | None = None,
    use_settled_replay: bool = True,
    tile_tokens: int = 1024,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Tiled GRPO / RLVR token log-probability evaluation over 1D packed sequences.

    Returns:
        next_token_logprobs: [T - 1] fp32 log-probabilities.
        valid_mask:          [T - 1] bool mask of valid next-token predictions.
    """
    assert tokens.ndim == 1 and tokens.numel() >= 2
    if positions is None:
        pos_t = torch.arange(tokens.numel(), dtype=torch.long, device=tokens.device)
    else:
        pos_t = positions.to(device=tokens.device, dtype=torch.long)

    prev_skip = model._skip_lm_head
    try:
        model._skip_lm_head = True
        hidden = model(
            tokens,
            pos_t,
            num_passes=num_passes,
            use_settled_replay=use_settled_replay,
        )
    finally:
        model._skip_lm_head = prev_skip

    h_pred = hidden[:-1]
    targets = tokens[1:]
    valid_mask = torch.ones(h_pred.shape[0], dtype=torch.bool, device=tokens.device)
    if response_mask is not None:
        valid_mask = valid_mask & response_mask[1:].to(device=tokens.device, dtype=torch.bool)

    w_full = model.output.weight
    cap = model.cfg.final_logit_softcapping

    chunks: list[torch.Tensor] = []
    for s in range(0, h_pred.shape[0], tile_tokens):
        e = min(s + tile_tokens, h_pred.shape[0])
        lg = F.linear(h_pred[s:e].float(), w_full.float())
        if cap > 0:
            lg = cap * torch.tanh(lg / cap)
        logp = F.log_softmax(lg, dim=-1)
        tok_lp = logp.gather(-1, targets[s:e].unsqueeze(-1)).squeeze(-1)
        chunks.append(tok_lp)

    return torch.cat(chunks, dim=0), valid_mask
