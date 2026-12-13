"""Editable multi-agent swarm discovery RL package (`mailbox`, `credit`, `trainer`)."""
from .mailbox import SwarmMailbox
from .credit import (
    assign_swarm_advantages,
    compute_behavioral_repulsion,
    compute_team_advantages,
)
from .trainer import policy_gradient_loss, train_swarm_step

__all__ = [
    "SwarmMailbox",
    "assign_swarm_advantages",
    "compute_behavioral_repulsion",
    "compute_team_advantages",
    "policy_gradient_loss",
    "train_swarm_step",
]
