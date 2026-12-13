"""Read-only Zero-CoT Multi-Hop Compositional Deduction Benchmark (`bbh_micro`).

Models three non-commutative multi-hop deduction tasks formatted for immediate
single-token Zero-CoT readout at the terminal `<box>` token (zero autoregressive
chain-of-thought tokens):
  1. `shuffled_objects`: 4-slot permutation composition (`S_4` pairwise swaps -> `(A)`..`(D)`).
  2. `web_of_lies`:      Dual-speaker boolean parity chains (`Z_2 x Z_2` truth/lie links -> `FF`..`TT`).
  3. `navigate_2d`:      Non-commutative `3x2` 2D grid moves and block rotations (`G0`..`G5`).

Every instance has an identical `41`-token layout (`<bos>`, two `6`-token root
`INIT` blocks, eight shuffled `3`-token directed `CLUE` blocks over `N0`..`N9`
mixing active hops with an independent distractor chain, and a `4`-token query
suffix `[TASK_*, query_node, query_arg, <box>]`), preventing sequence-length or
token-count shortcuts across `1..7` hops.
"""
from __future__ import annotations

import random
from typing import Any

import torch

SEQ_LEN = 41

SWAP_PAIRS: list[tuple[int, int]] = [(a, b) for a in range(4) for b in range(a + 1, 4)]
LIES_OPS: list[str] = ["LP_TT", "LP_TF", "LP_FT", "LP_FF"]
NAV_OPS: list[str] = ["MV_E", "MV_W", "MV_N", "ROT_2D", "DIAG_2D"]
DOCK_OPS: list[str] = ["DK_E", "DK_W", "DK_N", "DK_ROT", "DK_DIAG"]

VOCAB_LIST: list[str] = [
    "<pad>", "<bos>", "<init_end>", "<box>",
    "TASK_SWAP", "TASK_LIES", "TASK_NAV",
    "N0", "N1", "N2", "N3", "N4", "N5", "N6", "N7", "N8", "N9",
    "S0", "S1", "S2", "S3",
    *[f"SW_{a}{b}" for a, b in SWAP_PAIRS],
    *LIES_OPS,
    *NAV_OPS,
    *DOCK_OPS,
    "(A)", "(B)", "(C)", "(D)",
    "FF", "FT", "TF", "TT",
    "G0", "G1", "G2", "G3", "G4", "G5",
]
TOK2ID: dict[str, int] = {tok: idx for idx, tok in enumerate(VOCAB_LIST)}
ID2TOK: dict[int, str] = {idx: tok for idx, tok in enumerate(VOCAB_LIST)}
VOCAB_SIZE: int = len(VOCAB_LIST)

TASK_NAMES: tuple[str, ...] = ("shuffled_objects", "web_of_lies", "navigate_2d")

TASK_CANDIDATES: dict[str, list[str]] = {
    "shuffled_objects": ["(A)", "(B)", "(C)", "(D)"],
    "web_of_lies": ["FF", "FT", "TF", "TT"],
    "navigate_2d": ["G0", "G1", "G2", "G3", "G4", "G5"],
}

NAV_PERMS: dict[str, list[int]] = {
    "MV_E": [1, 2, 0, 4, 5, 3],
    "MV_W": [2, 0, 1, 5, 3, 4],
    "MV_N": [3, 4, 5, 0, 1, 2],
    "ROT_2D": [3, 0, 2, 4, 1, 5],
    "DIAG_2D": [0, 5, 4, 3, 2, 1],
}


def apply_nav_op(pos: int, op: str) -> int:
    return NAV_PERMS[op][pos]


def generate_problem(
    task: str,
    hops: int,
    rng: random.Random,
    *,
    no_signal: bool = False,
) -> dict[str, Any]:
    """Generate one fixed-length (`T=41`) Zero-CoT multi-hop deduction problem."""
    if not (1 <= hops <= 7):
        raise ValueError(f"hops must be in 1..7, got {hops}")

    nodes = [f"N{i}" for i in range(10)]
    rng.shuffle(nodes)
    active = nodes[: hops + 1]
    distract = nodes[hops + 1 :]

    if task == "shuffled_objects":
        items = ["(A)", "(B)", "(C)", "(D)"]
        p_act, p_dis = items[:], items[:]
        rng.shuffle(p_act)
        rng.shuffle(p_dis)
        q_slot = rng.randrange(4)
        cur = q_slot
        clues: list[list[str]] = []
        for h in range(hops):
            a, b = SWAP_PAIRS[rng.randrange(6)]
            if cur == a:
                cur = b
            elif cur == b:
                cur = a
            clues.append([active[h], active[h + 1], f"SW_{a}{b}"])
        for d in range(len(distract) - 1):
            a, b = SWAP_PAIRS[rng.randrange(6)]
            clues.append([distract[d], distract[d + 1], f"SW_{a}{b}"])
        gold = p_act[cur]
        inits = [
            [active[-1], *p_act, "<init_end>"],
            [distract[-1], *p_dis, "<init_end>"],
        ]
        if no_signal:
            gold = rng.choice(items)
            r1, r2 = items[:], items[:]
            rng.shuffle(r1)
            rng.shuffle(r2)
            inits = [
                [active[-1], *r1, "<init_end>"],
                [distract[-1], *r2, "<init_end>"],
            ]
            clues = []
            for i in range(8):
                a, b = SWAP_PAIRS[rng.randrange(6)]
                clues.append([distract[-1], nodes[i], f"SW_{a}{b}"])
        q_arg = f"S{q_slot}"
        t_tok = "TASK_SWAP"

    elif task == "web_of_lies":
        vals = ["FF", "FT", "TF", "TT"]
        ba, bd = rng.randrange(4), rng.randrange(4)
        pa, pb = 0, 0
        clues = []
        for h in range(hops):
            op_i = rng.randrange(4)
            pa ^= (op_i >> 1) & 1
            pb ^= op_i & 1
            clues.append([active[h], active[h + 1], LIES_OPS[op_i]])
        for d in range(len(distract) - 1):
            clues.append([distract[d], distract[d + 1], rng.choice(LIES_OPS)])
        gold = vals[(((ba >> 1) & 1) ^ pa) * 2 + ((ba & 1) ^ pb)]
        inits = [
            [active[-1], vals[ba], "<pad>", "<pad>", "<pad>", "<init_end>"],
            [distract[-1], vals[bd], "<pad>", "<pad>", "<pad>", "<init_end>"],
        ]
        if no_signal:
            gold = rng.choice(vals)
            inits = [
                [active[-1], rng.choice(vals), "<pad>", "<pad>", "<pad>", "<init_end>"],
                [distract[-1], rng.choice(vals), "<pad>", "<pad>", "<pad>", "<init_end>"],
            ]
            clues = [[distract[-1], nodes[i], rng.choice(LIES_OPS)] for i in range(8)]
        q_arg = "<pad>"
        t_tok = "TASK_LIES"

    elif task == "navigate_2d":
        q_pos = rng.randrange(6)
        da_i, dd_i = rng.randrange(5), rng.randrange(5)
        pos = q_pos
        clues = []
        for h in range(hops):
            op = rng.choice(NAV_OPS)
            pos = apply_nav_op(pos, op)
            clues.append([active[h], active[h + 1], op])
        for d in range(len(distract) - 1):
            clues.append([distract[d], distract[d + 1], rng.choice(NAV_OPS)])
        gold = f"G{apply_nav_op(pos, NAV_OPS[da_i])}"
        inits = [
            [active[-1], DOCK_OPS[da_i], "<pad>", "<pad>", "<pad>", "<init_end>"],
            [distract[-1], DOCK_OPS[dd_i], "<pad>", "<pad>", "<pad>", "<init_end>"],
        ]
        if no_signal:
            gold = f"G{rng.randrange(6)}"
            inits = [
                [active[-1], rng.choice(DOCK_OPS), "<pad>", "<pad>", "<pad>", "<init_end>"],
                [distract[-1], rng.choice(DOCK_OPS), "<pad>", "<pad>", "<pad>", "<init_end>"],
            ]
            clues = [[distract[-1], nodes[i], rng.choice(NAV_OPS)] for i in range(8)]
        q_arg = f"G{q_pos}"
        t_tok = "TASK_NAV"

    else:
        raise ValueError(f"Unknown task: {task}")

    rng.shuffle(inits)
    rng.shuffle(clues)
    toks = ["<bos>", *inits[0], *inits[1]]
    for cl in clues:
        toks.extend(cl)
    toks.extend([t_tok, active[0], q_arg, "<box>"])
    assert len(toks) == SEQ_LEN, f"Expected {SEQ_LEN} tokens, got {len(toks)}"

    ids = [TOK2ID[t] for t in toks]
    cands = TASK_CANDIDATES[task]
    return {
        "task": task,
        "hops": int(hops),
        "input_ids": ids,
        "answer": gold,
        "answer_id": TOK2ID[gold],
        "candidate_ids": [TOK2ID[c] for c in cands],
        "label_idx": cands.index(gold),
    }


def build_train_examples(
    num_examples: int = 1440,
    *,
    max_hops: int = 4,
    seed: int = 101,
) -> list[dict[str, Any]]:
    """Build balanced shallow-to-medium (`1..max_hops`) Zero-CoT adaptation examples."""
    if max_hops > 4:
        raise ValueError("Training examples are restricted to shallow-to-medium horizons (max_hops <= 4).")
    rng = random.Random(seed)
    examples: list[dict[str, Any]] = []
    for idx in range(num_examples):
        task = TASK_NAMES[idx % len(TASK_NAMES)]
        hops = 1 + ((idx // len(TASK_NAMES)) % max_hops)
        examples.append(generate_problem(task, hops, rng))
    rng.shuffle(examples)
    return examples


def build_eval_splits(
    per_task_per_split: int = 36,
    *,
    seed: int = 7001,
) -> dict[str, list[dict[str, Any]]]:
    """Build local evaluation splits spanning shallow (1-2h), medium (3-4h), deep OOD (5-7h), and mixed stream."""
    rng = random.Random(seed)
    splits: dict[str, list[dict[str, Any]]] = {
        "shallow_1h": [],
        "shallow_1_2h": [],
        "medium_3_4h": [],
        "deep_5_7h": [],
        "mixed_stream": [],
    }
    for task in TASK_NAMES:
        for _ in range(per_task_per_split):
            splits["shallow_1h"].append(generate_problem(task, 1, rng))
            splits["shallow_1_2h"].append(generate_problem(task, rng.choice([1, 2]), rng))
            splits["medium_3_4h"].append(generate_problem(task, rng.choice([3, 4]), rng))
            splits["deep_5_7h"].append(generate_problem(task, rng.choice([5, 6, 7]), rng))

    mix_pattern = [1, 1, 2, 2, 3, 4, 4, 5, 6, 7]
    for idx in range(per_task_per_split * len(TASK_NAMES)):
        task = TASK_NAMES[idx % len(TASK_NAMES)]
        hops = mix_pattern[idx % len(mix_pattern)]
        splits["mixed_stream"].append(generate_problem(task, hops, rng))
    rng.shuffle(splits["mixed_stream"])
    return splits


def collate_batch(
    examples: list[dict[str, Any]],
    device: torch.device | str = "cpu",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Collate examples into `(input_ids [B, T], answer_ids [B], hops [B])`."""
    input_ids = torch.tensor([ex["input_ids"] for ex in examples], dtype=torch.long, device=device)
    answer_ids = torch.tensor([ex["answer_id"] for ex in examples], dtype=torch.long, device=device)
    hops = torch.tensor([ex["hops"] for ex in examples], dtype=torch.long, device=device)
    return input_ids, answer_ids, hops
