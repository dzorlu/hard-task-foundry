"""Compact Inkling-HS: 4-lane Hyper-Connection highway (H), Gated-Delta loop memory (S), and multi-turn cache package."""

from inkling_hs.config import CUT_PRESETS, CompactHSConfig
from inkling_hs.data import pack_token_sequences, sample_packed_pointer_chains
from inkling_hs.hs_core import BottleneckedGatedDelta, HC4Mixer, token_delta_s
from inkling_hs.layers import (
    CompactMoEFFN,
    ConsolidatedDenseFFN,
    InklingAttention,
    InklingRMSNorm,
    LayerInferenceCache,
    PackedDocs,
    ShortConv,
    unit_rms_norm,
)
from inkling_hs.model import CompactHSBlock, CompactInklingHS

__all__ = [
    "CUT_PRESETS",
    "CompactHSConfig",
    "pack_token_sequences",
    "sample_packed_pointer_chains",
    "HC4Mixer",
    "BottleneckedGatedDelta",
    "token_delta_s",
    "unit_rms_norm",
    "InklingRMSNorm",
    "ShortConv",
    "PackedDocs",
    "LayerInferenceCache",
    "InklingAttention",
    "CompactMoEFFN",
    "ConsolidatedDenseFFN",
    "CompactHSBlock",
    "CompactInklingHS",
]
