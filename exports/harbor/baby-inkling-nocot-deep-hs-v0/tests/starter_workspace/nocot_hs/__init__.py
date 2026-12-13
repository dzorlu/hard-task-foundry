"""Editable Zero-CoT Deep-Pass Looped Reasoning package (`nocot_hs`)."""
from __future__ import annotations

from .deep_adapt import adapt_deep_passes
from .highway_delta import RetrofittedLoopLM, build_retrofitted_model
from .stream_exit import streamed_adaptive_predict

__all__ = [
    "RetrofittedLoopLM",
    "adapt_deep_passes",
    "build_retrofitted_model",
    "streamed_adaptive_predict",
]
