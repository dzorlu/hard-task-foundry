from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path


def pad_vocab_to_multiple(unpadded_size: int, multiple: int = 64) -> int:
    """Rounds an unpadded vocabulary size up to the nearest hardware-aligned multiple (default 64)."""
    assert unpadded_size > 0 and multiple > 0
    return ((unpadded_size + multiple - 1) // multiple) * multiple


@dataclass(frozen=True)
class InklingArchConfig:
    """Architecture parameters for a 3-pass looped Inkling-2-Mini teacher model."""

    dim: int = 2304
    num_layers: int = 24
    vocab_size: int = 201024
    unpadded_vocab_size: int = 200058
    norm_eps: float = 1e-6
    n_heads: int = 24
    n_kv_heads: int = 8
    head_dim: int = 128
    swa_n_heads: int = 24
    swa_n_kv_heads: int = 8
    swa_head_dim: int = 128
    d_rel: int = 16
    rel_extent: int = 1024
    sliding_window: int = 1024
    local_layer_ids: tuple[int, ...] = (
        0, 1, 2, 3, 4,
        6, 7, 8, 9, 10,
        12, 13, 14, 15, 16,
        18, 19, 20, 21, 22,
    )
    sconv_kernel_size: int = 4
    qk_clip: float = 22.627416997969522
    rel_clip: float = 8.0
    log_scaling_n_floor: int = 8192
    log_scaling_alpha: float = 0.1
    block_size: int = 6
    num_experts: int = 128
    top_k: int = 8
    moe_hidden_dim: int = 1152
    route_scale: float = 8.0
    gate_cap: float = 4.0
    up_cap: float = 25.0
    final_logit_softcapping: float = 30.0
    core_start: int = 6
    core_end: int = 18
    num_passes: int = 3
    gate_rank: int = 64
    eos_token_id: int = 200006

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_json(cls, config_path: str | Path) -> "InklingArchConfig":
        raw = json.loads(Path(config_path).read_text())
        if "text_config" not in raw:
            d = dict(raw)
            if "local_layer_ids" in d:
                d["local_layer_ids"] = tuple(d["local_layer_ids"])
            return cls(**d)
        t = raw["text_config"]
        loop = t["loop_config"]
        return cls(
            dim=t["hidden_size"],
            num_layers=t["num_hidden_layers"],
            vocab_size=t["vocab_size"],
            unpadded_vocab_size=t["unpadded_vocab_size"],
            norm_eps=t["rms_norm_eps"],
            n_heads=t["num_attention_heads"],
            n_kv_heads=t["num_key_value_heads"],
            head_dim=t["head_dim"],
            swa_n_heads=t["swa_num_attention_heads"],
            swa_n_kv_heads=t["swa_num_key_value_heads"],
            swa_head_dim=t["swa_head_dim"],
            d_rel=t["d_rel"],
            rel_extent=t["rel_extent"],
            sliding_window=t["sliding_window_size"],
            local_layer_ids=tuple(sorted(t["local_layer_ids"])),
            sconv_kernel_size=t["sconv_kernel_size"],
            qk_clip=t["qk_l2_clip_threshold"],
            rel_clip=t["rel_l2_clip_threshold"],
            log_scaling_n_floor=t["log_scaling_n_floor"],
            log_scaling_alpha=t["log_scaling_alpha"],
            block_size=t["n_layers_per_attn_res_block"],
            num_experts=t["n_routed_experts"],
            top_k=t["num_experts_per_tok"],
            moe_hidden_dim=t["intermediate_size"],
            route_scale=t["route_scale"],
            gate_cap=t["mlp_gate_softcap"],
            up_cap=t["mlp_up_softcap"],
            final_logit_softcapping=t["final_logit_softcapping"],
            core_start=loop["core_start"],
            core_end=loop["core_end"],
            num_passes=loop["num_passes"],
            gate_rank=loop["gate_rank"],
            eos_token_id=raw.get("eos_token_id", 200006),
        )


@dataclass
class CompactHSConfig:
    """Configuration for a surgically compressed Compact Inkling-HS looped model."""

    name: str = "2+4+2_moe4"
    prelude_layer_ids: tuple[int, ...] = (1, 2)
    core_layer_ids: tuple[int, ...] = (5, 6, 7, 8)
    coda_layer_ids: tuple[int, ...] = (10, 11)

    # FFN surgery: "moe" (keep num_experts routed experts) or "dense" (concat dense_concat_k experts)
    ffn_mode: str = "moe"
    num_experts: int = 4
    top_k: int = 2
    dense_concat_k: int = 3

    # Vocabulary surgery: unpadded active BPE slice vs multiple-of-64 padded embedding/output tables
    unpadded_vocab_size: int = 360
    vocab_size: int = 384

    # H + S cognitive core parameters
    n_lanes: int = 4
    delta_rows: int = 8
    delta_dim: int = 32
    default_passes: int = 4
    delta_stop_tau: float = 0.06

    # Inherited base dimensions
    dim: int = 64
    norm_eps: float = 1e-6
    n_heads: int = 4
    n_kv_heads: int = 2
    head_dim: int = 16
    d_rel: int = 8
    rel_extent: int = 32
    sliding_window: int = 8
    local_source_ids: tuple[int, ...] = (0, 1, 3, 4, 6, 7, 9, 10)
    sconv_kernel_size: int = 4
    qk_clip: float = 22.627416997969522
    rel_clip: float = 8.0
    log_scaling_n_floor: int = 16
    log_scaling_alpha: float = 0.1
    moe_hidden_dim: int = 32
    route_scale: float = 4.0
    gate_cap: float = 4.0
    up_cap: float = 25.0
    final_logit_softcapping: float = 30.0

    def __post_init__(self) -> None:
        if self.vocab_size < self.unpadded_vocab_size:
            self.vocab_size = pad_vocab_to_multiple(self.unpadded_vocab_size, 64)

    @property
    def all_source_layer_ids(self) -> tuple[int, ...]:
        return (*self.prelude_layer_ids, *self.core_layer_ids, *self.coda_layer_ids)

    @property
    def num_total_layers(self) -> int:
        return len(self.prelude_layer_ids) + len(self.core_layer_ids) + len(self.coda_layer_ids)

    def is_local_source(self, src_layer_id: int) -> bool:
        return src_layer_id in self.local_source_ids

    def to_dict(self) -> dict:
        return asdict(self)

    def to_json(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2))

    @classmethod
    def from_json(cls, path: str | Path) -> "CompactHSConfig":
        d = json.loads(Path(path).read_text())
        for k in ("prelude_layer_ids", "core_layer_ids", "coda_layer_ids", "local_source_ids"):
            if k in d:
                d[k] = tuple(d[k])
        return cls(**d)
