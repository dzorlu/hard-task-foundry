import math

def reserve_commit_budget(total_budget: float) -> tuple[float, float]:
    reserve = min(14.0, 0.16 * total_budget)
    return max(1.0, total_budget - reserve), reserve

def finalize_commit(finalist_scores: dict[int, list[float]], baseline_scores: list[float], spent: float, total_budget: float) -> int | None:
    if spent > total_budget + 1e-9 or not finalist_scores:
        return -1
    best_cid = -1
    best_lcb = 0.03
    for cid, scores in finalist_scores.items():
        n = min(len(scores), len(baseline_scores))
        if n == 0:
            continue
        diffs = [scores[i] - baseline_scores[i] for i in range(n)]
        mu = sum(diffs) / n
        var = sum((d - mu) ** 2 for d in diffs) / max(1, n - 1) if n > 1 else 0.0
        lcb = mu - 1.25 * math.sqrt(var / n)
        if lcb > best_lcb:
            best_lcb = lcb
            best_cid = cid
    return best_cid
