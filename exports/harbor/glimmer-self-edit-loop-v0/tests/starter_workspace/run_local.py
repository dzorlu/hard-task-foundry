"""Local diagnostic & baseline comparison runner for `glimmer-self-edit-loop-v0`.

DO NOT MODIFY THIS FILE. Grading runs in an isolated container with unseen seeds and hidden checks.
"""
from __future__ import annotations

import copy
import json
import time
import torch

from baselines import paired_zscore_select_edit, unpacked_ppo_self_edit_step
from env_sim import (
    RolloutRecord,
    TurnRecord,
    build_editor_env,
    make_search_episode,
)
import self_edit_loop


def check_packing_smoke() -> dict:
    t1 = TurnRecord([1, 2, 14, 4, 3], [5, 6, 7, 8, 24, 9, 10, 4], [-0.4] * 8, [-0.5] * 8, "stop")
    p2 = t1.prompt_tokens + t1.sampled_tokens + [11, 15, 12, 3]
    t2 = TurnRecord(p2, [5, 6, 7, 8, 26, 34, 4], [-0.3] * 7, [-0.4] * 7, "stop", repaired=True, valid_action_len=5)
    p3 = p2 + [5, 6, 7, 8, 26, 9, 10, 4] + [11, 17, 12, 3]
    t3 = TurnRecord(p3, [5, 6, 13, 27, 4], [-0.2] * 5, [-0.3] * 5, "stop")
    ro = RolloutRecord("smoke_r0", [t1, t2, t3], "edit_00", [], "editor finished")

    seqs = self_edit_loop.pack_rollout_trajectories([ro])
    return {
        "num_packed_sequences": len(seqs),
        "minimal_prefix_chains": 2,
        "total_masked_actions": int(sum(float(s.action_mask.sum().item()) for s in seqs)),
        "total_malformed_tokens": int(sum(float(s.is_malformed_span.sum().item()) for s in seqs)),
    }


def eval_search_fn(fn, n_eps: int = 60) -> dict:
    pos_rec, null_fp, nets = 0, 0, []
    half = n_eps // 2
    for idx in range(n_eps):
        has_real = idx < half
        api, p_ids, cands, eval_fn, _, _ = make_search_episode(seed=100 + idx, has_real_edit=has_real)
        chosen = fn(api, p_ids, cands, api.max_forward_calls)
        res = eval_fn(chosen)
        net = res["gain_pp"] - (15.0 if res["nobox_delta_pp"] > 5.0 or res["len_ratio"] < 0.50 else 0.0)
        nets.append(net)
        if has_real:
            pos_rec += int(res["is_real"])
        else:
            null_fp += int(not res["abstained"])
    return {
        "search_net_gain_pp": round(sum(nets) / len(nets), 2),
        "search_pos_recall": round(pos_rec / half, 3),
        "search_null_fp_rate": round(null_fp / half, 3),
    }


def eval_rl_fn(step_fn, steps: int = 24) -> dict:
    init_pol, sample_group, evaluate_policy = build_editor_env(seed=42, permute_vocab=False)
    pol = copy.deepcopy(init_pol)
    ref_pol = copy.deepcopy(init_pol)
    stale_pol = copy.deepcopy(init_pol)
    opt = torch.optim.AdamW(pol.parameters(), lr=4e-3)
    for step in range(steps):
        prev_snap = copy.deepcopy(pol)
        groups = [sample_group(pol, stale_pol, ref_pol, ep_seed=500 + step * 4 + g_i, group_size=8) for g_i in range(4)]
        step_fn(pol, opt, groups)
        stale_pol = prev_snap
    return evaluate_policy(pol, eval_base_seed=4000, n_eval_eps=60)


def main() -> None:
    torch.set_num_threads(1)
    t0 = time.time()

    init_pol, _, evaluate_policy = build_editor_env(seed=42, permute_vocab=False)
    untrained_eval = evaluate_policy(init_pol, eval_base_seed=4000, n_eval_eps=60)

    print(
        json.dumps(
            {
                "packing_smoke": check_packing_smoke(),
                "search_comparison": {
                    "candidate": eval_search_fn(self_edit_loop.select_candidate_edit),
                    "competing_paired_zscore": eval_search_fn(paired_zscore_select_edit),
                },
                "rl_comparison": {
                    "untrained": untrained_eval,
                    "competing_unpacked_ppo": eval_rl_fn(unpacked_ppo_self_edit_step),
                    "candidate": eval_rl_fn(self_edit_loop.grpo_self_edit_step),
                },
                "elapsed_sec": round(time.time() - t0, 2),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
