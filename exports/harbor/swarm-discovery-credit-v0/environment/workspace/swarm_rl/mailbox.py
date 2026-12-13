"""Baseline FIFO Broadcast Peer Message Board (`swarm_rl/mailbox.py`)."""
from __future__ import annotations

from typing import Any
import numpy as np

from discovery_env import BoardMessage, make_board_message


class SwarmMailbox:
    """First-come, first-served broadcast peer message board under an episode bit cap."""

    def __init__(
        self,
        n_agents: int,
        max_episode_bits: int = 1800,
        max_inbox_deliveries: int = 2,
        max_msg_chars: int = 280,
        dropout_p: float = 0.0,
        seed: int = 0,
    ) -> None:
        self.n_agents = int(n_agents)
        self.max_episode_bits = int(max_episode_bits)
        self.max_inbox_deliveries = int(max_inbox_deliveries)
        self.max_msg_chars = int(max_msg_chars)
        self.dropout_p = float(dropout_p)
        self._rng = np.random.default_rng(seed)

        pool_n = max(64, self.n_agents)
        chosen = self._rng.choice(np.arange(1, pool_n + 1), size=max(1, self.n_agents), replace=False)
        self.handles: list[str] = [f"agent_{int(c)}" for c in chosen]
        self._handle_to_idx: dict[str, int] = {h: i for i, h in enumerate(self.handles)}

        self._inboxes: list[list[BoardMessage]] = [[] for _ in range(self.n_agents)]
        self._cursors: list[int] = [0 for _ in range(self.n_agents)]
        self._accepted: list[BoardMessage] = []
        self._used_bits: int = 0

    def peer_handles(self, agent_idx: int) -> list[str]:
        return [h for i, h in enumerate(self.handles) if i != agent_idx]

    def post(
        self,
        sender_idx: int,
        content: str,
        recipient: str = "all",
        turn: int = 0,
        metadata: dict[str, Any] | None = None,
    ) -> BoardMessage | None:
        cleaned = (content or "").strip()
        if not cleaned or self.n_agents <= 1:
            return None
        if len(cleaned) > self.max_msg_chars:
            cleaned = cleaned[: self.max_msg_chars]

        cand_bits = 8 * len(cleaned.encode("utf-8"))
        if self._used_bits + cand_bits > self.max_episode_bits:
            return None

        rec = (recipient or "all").strip()
        if rec != "all" and rec not in self._handle_to_idx:
            rec = "all"

        msg = make_board_message(
            msg_id=len(self._accepted),
            turn=turn,
            sender_idx=sender_idx,
            sender_handle=self.handles[sender_idx],
            recipient=rec,
            content=cleaned,
        )
        self._accepted.append(msg)
        self._used_bits += msg.num_bits

        if rec == "all":
            targets = [j for j in range(self.n_agents) if j != sender_idx]
        else:
            t_idx = self._handle_to_idx[rec]
            targets = [t_idx] if t_idx != sender_idx else []

        for j in targets:
            if self.dropout_p > 0.0 and float(self._rng.random()) < self.dropout_p:
                continue
            self._inboxes[j].append(msg)
        return msg

    def unread_count(self, agent_idx: int) -> int:
        return max(0, len(self._inboxes[agent_idx]) - self._cursors[agent_idx])

    def read_inbox(self, agent_idx: int) -> list[BoardMessage]:
        inbox = self._inboxes[agent_idx]
        cur = self._cursors[agent_idx]
        end = min(len(inbox), cur + self.max_inbox_deliveries)
        out = list(inbox[cur:end])
        self._cursors[agent_idx] = end
        return out

    def stats(self) -> dict[str, Any]:
        total = len(self._accepted)
        facts = sum(1 for m in self._accepted if m.speech_act == "Facts")
        return {
            "total_messages": total,
            "total_bits": self._used_bits,
            "facts_fraction": (float(facts) / float(total)) if total > 0 else 0.0,
            "budget_utilization": float(self._used_bits) / max(1.0, float(self.max_episode_bits)),
        }
