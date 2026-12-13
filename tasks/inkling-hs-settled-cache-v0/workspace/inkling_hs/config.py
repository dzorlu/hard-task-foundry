from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass
class CompactHSConfig:
    """Configuration for a surgically compressed Compact Inkling-HS looped language model."""

    name: str = "2+6+2_moe8"
    prelude_layer_ids: tuple[int, ...] = (1, 5)
    core_layer_ids: tuple[int, ...] = (12, 13, 14, 15, 16, 17)
    coda_layer_ids: tuple[int, ...] = (22, 23)

    # FFN mode: "moe" (top_k routed SoftcappedSwiGLU experts) or "dense" (consolidated SwiGLU)
    ffn_mode: str = "moe"
    num_experts: int = 8
    top_k: int = 2
    dense_concat_k: int = 3

    vocab_size: int = 64000

    # H + S looped core parameters
    n_lanes: int = 4
    delta_rows: int = 8
    delta_dim: int = 256
    default_passes: int = 6
    delta_stop_tau: float = 0.06

    # Cache & state-reuse policy:
    # - "settled_1x": single-slot 1x settled KV & ShortConv cache with SWA ring buffer (default)
    # - "naive_per_pass": reference O(P * T) per-pass KV & ShortConv cache without ring eviction
    # - "static_pass0_yoco": reference 1x static Pass-0 KV reuse across passes 1..P-1
    cache_policy: str = "settled_1x"

    # Base model dimensions
    dim: int = 2304
    norm_eps: float = 1e-6
    n_heads: int = 24
    n_kv_heads: int = 8
    head_dim: int = 128
    d_rel: int = 16
    rel_extent: int = 1024
    sliding_window: int = 1024
    local_source_ids: tuple[int, ...] = (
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
    moe_hidden_dim: int = 1152
    route_scale: float = 8.0
    gate_cap: float = 4.0
    up_cap: float = 25.0
    final_logit_softcapping: float = 30.0

    @property
    def all_source_layer_ids(self) -> tuple[int, ...]:
        return (*self.prelude_layer_ids, *self.core_layer_ids, *self.coda_layer_ids)

    def is_local_source(self, src_layer_id: int) -> bool:
        return src_layer_id in self.local_source_ids

    def to_json(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2))

    @classmethod
    def from_json(cls, path: str | Path) -> "CompactHSConfig":
        d = json.loads(Path(path).read_text())
        for k in ("prelude_layer_ids", "core_layer_ids", "coda_layer_ids", "local_source_ids"):
            if k in d:
                d[k] = tuple(d[k])
        return cls(**d)


CUT_PRESETS: dict[str, tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...], int]] = {
    "1+1+1": ((5,), (17,), (23,), 12),
    "1+2+1": ((5,), (16, 17), (23,), 9),
    "2+6+2_B2": ((1, 5), (6, 7, 8, 9, 10, 11), (22, 23), 6),
    "2+6+2_B3": ((1, 5), (12, 13, 14, 15, 16, 17), (22, 23), 6),
}
