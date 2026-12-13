from __future__ import annotations

import numpy as np
import torch


def pack_token_sequences(
    tokenized_docs: list[list[int]],
    seq_len: int | None = None,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """
    Packs variable-length tokenized documents into 1D `(tokens, positions)` tensors where
    `positions` resets to `0` at every document boundary, matching `PackedDocs.build`.

    If `seq_len` is None, concatenates all non-empty documents into a single packed batch.
    """
    if seq_len is None:
        toks: list[int] = []
        pos: list[int] = []
        for doc in tokenized_docs:
            if not doc:
                continue
            toks.extend(doc)
            pos.extend(range(len(doc)))
        return [(torch.tensor(toks, dtype=torch.long), torch.tensor(pos, dtype=torch.long))]

    packed: list[tuple[torch.Tensor, torch.Tensor]] = []
    cur_toks: list[int] = []
    cur_pos: list[int] = []
    for doc in tokenized_docs:
        if not doc:
            continue
        offset = 0
        while offset < len(doc):
            rem = seq_len - len(cur_toks)
            seg = doc[offset : offset + rem]
            cur_toks.extend(seg)
            cur_pos.extend(range(len(seg)))
            offset += len(seg)
            if len(cur_toks) == seq_len:
                packed.append(
                    (
                        torch.tensor(cur_toks, dtype=torch.long),
                        torch.tensor(cur_pos, dtype=torch.long),
                    )
                )
                cur_toks, cur_pos = [], []
    return packed


def sample_packed_pointer_chains(
    n_docs: int,
    rng: np.random.Generator,
    *,
    n_nodes: int = 4,
    n_syms: int = 10,
    sym_offset: int = 4,
    vocab_perm: list[int] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Generates packed multi-document multi-hop pointer-chain episodes in 1D `PackedDocs` format.

    Each document defines a directed simple path `v_0 -> v_1 -> ... -> v_{n_nodes-1}` presented
    as shuffled `(u, v)` edge pairs followed by `[QUERY, v_0]`. Predicting `v_{n_nodes-1}` at
    the query position requires iteratively composing `n_nodes - 1` pointer hops across recurrent
    core passes while keeping strictly zero attention or `ShortConv` leakage across packed docs.

    Returns:
        tokens:        [T_total] packed 1D token IDs
        positions:     [T_total] intra-document positions resetting to 0 per document
        query_indices: [n_docs] index of each document's query token `v_0`
        hop1_targets:  [n_docs] 1-hop target `v_1`
        final_targets: [n_docs] (n_nodes - 1)-hop target `v_{n_nodes-1}`
    """
    assert n_nodes >= 3 and sym_offset + n_syms <= (len(vocab_perm) if vocab_perm is not None else 10_000)

    def _map(tok: int) -> int:
        return int(vocab_perm[tok]) if vocab_perm is not None else int(tok)

    bos_id = _map(0)
    query_id = _map(1)

    toks: list[int] = []
    pos: list[int] = []
    q_idx: list[int] = []
    y_hop1: list[int] = []
    y_final: list[int] = []

    for _ in range(n_docs):
        raw_nodes = rng.choice(n_syms, size=n_nodes, replace=False) + sym_offset
        nodes = [_map(int(v)) for v in raw_nodes]
        edges = [(nodes[i], nodes[i + 1]) for i in range(n_nodes - 1)]
        order = rng.permutation(len(edges))

        doc = [bos_id]
        for e_i in order:
            u, v = edges[int(e_i)]
            doc.extend([u, v])
        doc.extend([query_id, nodes[0]])

        s0 = len(toks)
        toks.extend(doc)
        pos.extend(range(len(doc)))
        q_idx.append(s0 + len(doc) - 1)
        y_hop1.append(nodes[1])
        y_final.append(nodes[-1])

    return (
        torch.tensor(toks, dtype=torch.long),
        torch.tensor(pos, dtype=torch.long),
        torch.tensor(q_idx, dtype=torch.long),
        torch.tensor(y_hop1, dtype=torch.long),
        torch.tensor(y_final, dtype=torch.long),
    )


def count_reachable_tensor_elements(obj) -> int:
    """Recursively counts total scalar elements across all unique `torch.Tensor` buffers in `obj`."""
    seen_ptrs: set[int] = set()

    def _walk(x) -> int:
        if x is None or isinstance(x, (bool, int, float, str, bytes)):
            return 0
        if isinstance(x, torch.Tensor):
            key = x.untyped_storage().data_ptr() if x.numel() > 0 else id(x)
            if (key, x.shape, x.stride(), x.storage_offset()) in seen_ptrs:
                return 0
            seen_ptrs.add((key, x.shape, x.stride(), x.storage_offset()))
            return int(x.numel())
        if isinstance(x, dict):
            return sum(_walk(v) for v in x.values())
        if isinstance(x, (list, tuple, set)):
            return sum(_walk(v) for v in x)
        if hasattr(x, "__dict__"):
            return sum(_walk(v) for v in vars(x).values())
        return 0

    return _walk(obj)
