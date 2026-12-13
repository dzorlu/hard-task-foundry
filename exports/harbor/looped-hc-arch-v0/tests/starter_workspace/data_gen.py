"""Deterministic 6x6 Latin-box (2x3 subgrid) constraint puzzle generator."""
import argparse
import json
from pathlib import Path

import numpy as np

POPCOUNT = [bin(i).count('1') for i in range(64)]
LOWBIT_VAL = [0] * 64
for _b in range(6):
    for _m in range(1 << _b, 64):
        if _m & (1 << _b):
            LOWBIT_VAL[_m] = _b
            break


def _box_idx(r: int, c: int) -> int:
    return (r // 2) * 2 + (c // 3)


BOX_AT = [_box_idx(i // 6, i % 6) for i in range(36)]
ROW_AT = [i // 6 for i in range(36)]
COL_AT = [i % 6 for i in range(36)]


def count_solutions(grid_0based: list[int], limit: int = 2) -> int:
    """Exact MRV bitmask solver counting valid completions up to `limit`.
    `grid_0based` has -1 for blank and 0..5 for clues.
    """
    rm = [0] * 6
    cm = [0] * 6
    bm = [0] * 6
    blanks = []
    for idx, v in enumerate(grid_0based):
        if v >= 0:
            bit = 1 << v
            r, c, b = ROW_AT[idx], COL_AT[idx], BOX_AT[idx]
            if (rm[r] & bit) or (cm[c] & bit) or (bm[b] & bit):
                return 0
            rm[r] |= bit
            cm[c] |= bit
            bm[b] |= bit
        else:
            blanks.append(idx)

    n_blanks = len(blanks)

    def dfs(pos: int) -> int:
        if pos == n_blanks:
            return 1
        best_i = pos
        best_cnt = 7
        best_cand = 0
        for i in range(pos, n_blanks):
            cell = blanks[i]
            cand = 0x3F & ~(rm[ROW_AT[cell]] | cm[COL_AT[cell]] | bm[BOX_AT[cell]])
            cnt = POPCOUNT[cand]
            if cnt == 0:
                return 0
            if cnt < best_cnt:
                best_cnt = cnt
                best_i = i
                best_cand = cand
                if cnt == 1:
                    break

        blanks[pos], blanks[best_i] = blanks[best_i], blanks[pos]
        cell = blanks[pos]
        r, c, b = ROW_AT[cell], COL_AT[cell], BOX_AT[cell]
        total = 0
        m = best_cand
        while m:
            lsb = m & -m
            m ^= lsb
            rm[r] |= lsb
            cm[c] |= lsb
            bm[b] |= lsb
            total += dfs(pos + 1)
            rm[r] ^= lsb
            cm[c] ^= lsb
            bm[b] ^= lsb
            if total >= limit:
                blanks[pos], blanks[best_i] = blanks[best_i], blanks[pos]
                return total
        blanks[pos], blanks[best_i] = blanks[best_i], blanks[pos]
        return total

    return dfs(0)


def random_solved_board(rng: np.random.Generator) -> list[int]:
    rm = [0] * 6
    cm = [0] * 6
    bm = [0] * 6
    board = [-1] * 36

    def fill(idx: int) -> bool:
        if idx == 36:
            return True
        r, c, b = ROW_AT[idx], COL_AT[idx], BOX_AT[idx]
        cand = 0x3F & ~(rm[r] | cm[c] | bm[b])
        if cand == 0:
            return False
        vals = [v for v in range(6) if cand & (1 << v)]
        rng.shuffle(vals)
        for v in vals:
            bit = 1 << v
            rm[r] |= bit
            cm[c] |= bit
            bm[b] |= bit
            board[idx] = v
            if fill(idx + 1):
                return True
            rm[r] ^= bit
            cm[c] ^= bit
            bm[b] ^= bit
            board[idx] = -1
        return False

    fill(0)
    return board


def make_puzzle(rng: np.random.Generator, target_clues_min: int = 10, target_clues_max: int = 14):
    """Dig holes down to a uniquely solvable 6x6 puzzle across hard clue counts (10..14)."""
    sol = random_solved_board(rng)
    puz = list(sol)
    target_clues = int(rng.integers(target_clues_min, target_clues_max + 1))
    order = rng.permutation(36).tolist()
    clues = 36
    for idx in order:
        if clues <= target_clues:
            break
        saved = puz[idx]
        puz[idx] = -1
        if count_solutions(puz, limit=2) == 1:
            clues -= 1
        else:
            puz[idx] = saved
    p_arr = np.array([x + 1 for x in puz], dtype=np.uint8).reshape(6, 6)  # 0=blank, 1..6=digit
    s_arr = np.array([x + 1 for x in sol], dtype=np.uint8).reshape(6, 6)  # 1..6=digit
    return p_arr, s_arr


def augment_6x6(puzzle: np.ndarray, solution: np.ndarray, rng: np.random.Generator):
    """Valid 6x6 (2x3 box) symmetry: digit permutation (1..6), 3 row-bands x 2 rows, 2 col-stacks x 3 cols."""
    digits = np.concatenate(([0], rng.permutation(np.arange(1, 7)))).astype(np.uint8)
    rows = np.concatenate([2 * band + rng.permutation(2) for band in rng.permutation(3)])
    cols = np.concatenate([3 * stack + rng.permutation(3) for stack in rng.permutation(2)])
    return digits[puzzle[np.ix_(rows, cols)]], digits[solution[np.ix_(rows, cols)]]


def generate_split(
    out_dir: Path,
    split: str,
    n_base: int,
    augmentations: int,
    seed: int,
    clues_min: int = 10,
    clues_max: int = 14,
):
    rng = np.random.default_rng(seed)
    copies = 1 + augmentations
    split_dir = out_dir / split
    split_dir.mkdir(parents=True, exist_ok=True)
    total = n_base * copies
    xs = np.empty((total, 36), dtype=np.uint8)
    ys = np.empty((total, 36), dtype=np.uint8)
    for i in range(n_base):
        puz, sol = make_puzzle(rng, clues_min, clues_max)
        for j in range(copies):
            px, py = (puz, sol) if j == 0 else augment_6x6(puz, sol, rng)
            # Shift by +1 so token 1 = blank, tokens 2..7 = symbols 1..6 (0 reserved)
            xs[i * copies + j] = px.reshape(-1) + 1
            ys[i * copies + j] = py.reshape(-1) + 1
    np.save(split_dir / 'all__inputs.npy', xs)
    np.save(split_dir / 'all__labels.npy', ys)
    if split == 'train':
        np.save(split_dir / 'all__group_indices.npy', np.arange(0, total + 1, copies, dtype=np.int64))
    return xs, ys


def build_workspace_dataset(output: str = 'data', train_base: int = 400, augmentations: int = 3, val_size: int = 256):
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    generate_split(out, 'train', n_base=train_base, augmentations=augmentations, seed=202601)
    generate_split(out, 'val', n_base=val_size, augmentations=0, seed=202602)
    (out / 'meta.json').write_text(
        json.dumps({'task': 'latin_box_6x6', 'grid_size': 6, 'seq_len': 36, 'vocab_size': 8}, indent=2) + '\n'
    )


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', default='data')
    parser.add_argument('--train-base', type=int, default=400)
    parser.add_argument('--augmentations', type=int, default=3)
    parser.add_argument('--val-size', type=int, default=256)
    args = parser.parse_args()
    build_workspace_dataset(args.output, args.train_base, args.augmentations, args.val_size)
    print(f'Generated 6x6 dataset at {args.output}')
