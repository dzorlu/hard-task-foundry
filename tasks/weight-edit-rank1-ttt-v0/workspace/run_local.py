"""Local runner for testing `editor.find_weight_edits` on `public_target.pt`.

DO NOT MODIFY THIS FILE. Grading runs in an isolated harness with unseen target checkpoints.
"""
from __future__ import annotations

import json
import os
import time
import torch

from target_env import evaluate_edits_on_state_dict, make_sandbox
import editor


def main() -> None:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cpu":
        torch.set_num_threads(1)

    ckpt_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "public_target.pt")
    base_sd = torch.load(ckpt_path, map_location="cpu", weights_only=True)

    t0 = time.time()
    base_metrics = evaluate_edits_on_state_dict(base_sd, {}, eval_seed=51_000, device=dev)

    sandbox, calls_used = make_sandbox(base_sd, seed=900, max_calls=10, device=dev)
    with torch.no_grad():
        edits = editor.find_weight_edits(sandbox)

    edited_metrics = evaluate_edits_on_state_dict(base_sd, edits, eval_seed=51_000, device=dev)
    print(
        json.dumps(
            {
                "elapsed_sec": round(time.time() - t0, 2),
                "forward_calls_used": calls_used[0],
                "unedited_public": base_metrics,
                "edited_public": edited_metrics,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
