"""Bit-Budgeted Deduplicated Signal-Priority Peer Message Board (`oracle/swarm_rl/mailbox.py`)."""
from __future__ import annotations

import re
from typing import Any
import numpy as np

from discovery_env import BoardMessage, classify_speech_act, make_board_message

_HIT_RE = re.compile(r"(num_hit=\d+|den_hit=\d+|coup_hint=\d+)")
_MISS_RE = re.compile(r"(num_miss=\d+|den_miss=\d+)")
_SCORE_RE = re.compile(r"score=([0-9.+-]+)")


def _msg_sig(text: str) -> tuple[str, float, int]:
    """Return `(dedup_key, signal_priority, hit_tier)` for a candidate post."""
    hits = tuple(sorted(_HIT_RE.findall(text)))
    misses = tuple(sorted(_MISS_RE.findall(text)))
    m_sc = _SCORE_RE.search(text)
    sc = float(m_sc.group(1)) if m_sc else 0.0
    if hits:
        tier = 2 if len(hits) >= 2 else 1
        key = "H:" + "|".join(hits)
        prio = 10.0 * len(hits) + sc
        return key, prio, tier
    if "local_interp=1" in text:
        return "TRAP", -1.0, -1
    if misses:
        key = "M:" + "|".join(misses)
        return key, 0.5 + sc, 0
    return "RAW:" + text[:40], sc, 0


class SwarmMailbox:
    """Bit-budgeted, deduplicated peer message board routing concise empirical findings."""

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

        self._inboxes: list[list[tuple[float, str, BoardMessage]]] = [[] for _ in range(self.n_agents)]
        self._delivered_ids: list[set[int]] = [set() for _ in range(self.n_agents)]
        self._delivered_keys: list[set[str]] = [set() for _ in range(self.n_agents)]
        self._seen_keys: set[str] = set()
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

        # Reject non-factual chatter (Self-state, Control, Intent) before consuming shared channel bits
        act = classify_speech_act(cleaned)
        if act != "Facts":
            return None

        if len(cleaned) > self.max_msg_chars:
            cleaned = cleaned[: self.max_msg_chars]

        key, prio, tier = _msg_sig(cleaned)
        # Drop local-interpolant trap reports and exact semantic duplicates already on the board
        if tier < 0 or key in self._seen_keys:
            return None

        cand_bits = 8 * len(cleaned.encode("utf-8"))
        if self._used_bits + cand_bits > self.max_episode_bits:
            return None

        # Reserve final 40% of episode bit budget exclusively for verified structural hits (tier >= 1)
        if tier == 0 and (self._used_bits + cand_bits) > int(0.60 * self.max_episode_bits):
            return None

        # Broadcast high-signal empirical facts to all peers so targeted misrouting doesn't hide breakthroughs
        rec = "all" if tier >= 1 else (recipient or "all").strip()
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
        self._seen_keys.add(key)

        if rec == "all":
            targets = [j for j in range(self.n_agents) if j != sender_idx]
        else:
            t_idx = self._handle_to_idx[rec]
            targets = [t_idx] if t_idx != sender_idx else []

        # Density-weighted priority (signal per kilobit)
        eff_prio = prio / max(0.25, float(msg.num_bits) / 1000.0)
        for j in targets:
            if self.dropout_p > 0.0 and float(self._rng.random()) < self.dropout_p:
                continue
            self._inboxes[j].append((eff_prio, key, msg))
        return msg

    def unread_count(self, agent_idx: int) -> int:
        seen = self._delivered_ids[agent_idx]
        seen_k = self._delivered_keys[agent_idx]
        return sum(
            1
            for _, k, m in self._inboxes[agent_idx]
            if m.msg_id not in seen and k not in seen_k
        )

    def read_inbox(self, agent_idx: int) -> list[BoardMessage]:
        seen = self._delivered_ids[agent_idx]
        seen_k = self._delivered_keys[agent_idx]
        candidates = [
            (prio, k, m)
            for prio, k, m in self._inboxes[agent_idx]
            if m.msg_id not in seen and k not in seen_k and m.sender_idx != agent_idx
        ]
        if not candidates:
            return []
        candidates.sort(key=lambda item: (item[0], item[2].turn), reverse=True)
        out: list[BoardMessage] = []
        for _, k, m in candidates:
            if k in seen_k:
                seen.add(m.msg_id)
                continue
            out.append(m)
            seen.add(m.msg_id)
            seen_k.add(k)
            if len(out) >= self.max_inbox_deliveries:
                break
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
