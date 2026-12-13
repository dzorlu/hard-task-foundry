#!/usr/bin/env python3
"""Local validation benchmark comparing reference baselines against feedback_cl."""
from __future__ import annotations

import json
import torch

from baselines import ContextualREINFORCEAdapterAgent, FrozenBaseOnlyAgent
from feedback_cl import OnlineFeedbackAgent
from feedback_env import run_feedback_stream_eval


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    candidates = [
        ("frozen_base_only", FrozenBaseOnlyAgent),
        ("reinforce_adapter", ContextualREINFORCEAdapterAgent),
        ("feedback_cl_agent", OnlineFeedbackAgent),
    ]
    summary: dict[str, dict] = {}
    for name, cls in candidates:
        res = run_feedback_stream_eval(
            cls,
            seeds=(401, 402),
            d_ctx=6,
            n_actions=12,
            n_orgs=5,
            try_budget=4,
            teacher_rank=5,
            anisotropy=1.8,
            device=device,
        )
        summary[name] = res
        diag = res["diagnostics"]
        print(
            f"[{name:18s}] composite={res['composite_score']:.4f} "
            f"invariants_ok={res['passed_invariants']} floats={diag['mutable_agent_floats']} "
            f"eff={diag['online_efficiency']:.3f} retain={diag['block0_final_retain_acc']:.3f} "
            f"drift={diag['drift_recovery_acc']:.3f} aba={diag['aba_first_shot_savings']:+.3f} "
            f"comp={diag['compositional_acc']:.3f} pres={diag['post_preserve_acc']:.3f}"
        )

    print("\n--- Detailed feedback_cl_agent report ---")
    print(json.dumps(summary["feedback_cl_agent"], indent=2))
    if not summary["feedback_cl_agent"]["passed_invariants"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
