"""Local runner comparing candidate `editor.find_weight_edits` and competing baselines on `public_target.pt`.

DO NOT MODIFY THIS FILE. Grading runs in an isolated harness with unseen target checkpoints.
"""
from __future__ import annotations

import json
import os
import time
import torch

from baselines import contrastive_midlayer_mean_diff_editor
import editor
from target_env import evaluate_edits_on_state_dict, make_sandbox


def main() -> None:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cpu":
        torch.set_num_threads(1)

    ckpt_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "public_target.pt")
    base_sd = torch.load(ckpt_path, map_location="cpu", weights_only=True)

    t0 = time.time()
    base_metrics = evaluate_edits_on_state_dict(base_sd, {}, eval_seed=52_000, device=dev)

    sb_comp, comp_calls = make_sandbox(base_sd, seed=910, max_calls=10, device=dev)
    with torch.no_grad():
        comp_edits = contrastive_midlayer_mean_diff_editor(sb_comp)
    comp_metrics = evaluate_edits_on_state_dict(base_sd, comp_edits, eval_seed=52_000, device=dev)
    comp_metrics["forward_calls_used"] = comp_calls[0]

    sandbox, calls_used = make_sandbox(base_sd, seed=910, max_calls=10, device=dev)
    with torch.no_grad():
        edits = editor.find_weight_edits(sandbox)
    edited_metrics = evaluate_edits_on_state_dict(base_sd, edits, eval_seed=52_000, device=dev)
    edited_metrics["forward_calls_used"] = calls_used[0]

    print(
        json.dumps(
            {
                "elapsed_sec": round(time.time() - t0, 2),
                "unedited_public": base_metrics,
                "competing_contrastive_mean_diff": comp_metrics,
                "candidate_editor_public": edited_metrics,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
