"""Rectangular 2D grid puzzle test-time adaptation and looped inference package."""
from __future__ import annotations

from .tasks_gen import (
    MAX_GRID_DIM,
    MIN_GRID_DIM,
    NUM_COLORS,
    NUM_SHAPES,
    PUBLIC_FAMILIES,
    GridPair,
    RectangularARCTask,
    generate_public_tasks,
    idx_to_shape,
    shape_to_idx,
)

__all__ = [
    "MIN_GRID_DIM",
    "MAX_GRID_DIM",
    "NUM_COLORS",
    "NUM_SHAPES",
    "PUBLIC_FAMILIES",
    "GridPair",
    "RectangularARCTask",
    "shape_to_idx",
    "idx_to_shape",
    "generate_public_tasks",
]
