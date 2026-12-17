def reserve_commit_budget(total_budget: float) -> tuple[float, float]:
    return total_budget, 0.0

def finalize_commit(finalist_scores: dict[int, list[float]], baseline_scores: list[float], spent: float, total_budget: float) -> int | None:
    if spent > total_budget or not finalist_scores:
        return None
    return max(finalist_scores, key=lambda cid: sum(finalist_scores[cid]) / len(finalist_scores[cid]))
