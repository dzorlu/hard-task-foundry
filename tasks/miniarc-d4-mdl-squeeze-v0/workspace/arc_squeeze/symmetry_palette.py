"""Grid episode preprocessing and prediction restoration hooks."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .tasks_gen import GridPair, NUM_COLORS


@dataclass(frozen=True)
class EpisodeView:
    """Metadata container for an input/output grid view."""

    tag: str = "identity"
    meta: Optional[Dict[str, Any]] = None


def prepare_episode_view(
    demos: Sequence[GridPair],
    query_inputs: Sequence[np.ndarray],
) -> Tuple[List[GridPair], List[np.ndarray], EpisodeView]:
    """Prepare contiguous `int64` copies of support demonstrations and query grids."""
    clean_demos = [
        GridPair(
            inp=np.ascontiguousarray(d.inp, dtype=np.int64),
            out=None if d.out is None else np.ascontiguousarray(d.out, dtype=np.int64),
        )
        for d in demos
    ]
    clean_queries = [np.ascontiguousarray(q, dtype=np.int64) for q in query_inputs]
    return clean_demos, clean_queries, EpisodeView()


def restore_grid_prediction(pred_grid: np.ndarray, view: EpisodeView) -> np.ndarray:
    """Map a predicted grid from `view` coordinates back to original puzzle space."""
    _ = view
    clipped = np.clip(np.asarray(pred_grid, dtype=np.int64), 0, NUM_COLORS - 1)
    return np.ascontiguousarray(clipped, dtype=np.int64)
