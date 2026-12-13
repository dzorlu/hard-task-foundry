"""Local diagnostic & baseline comparison runner for `verl-async-agent-loop-v0`."""
from __future__ import annotations

import copy
import json
import time
import numpy as np
import torch

from async_agent_trainer import (
    AsyncTrainConfig,
    async_ppo_step,
    collate_worker_shards,
    run_episode,
)
from baselines import unfiltered_offpolicy_ppo_step
from rollout_env import (
    StepwiseAuditEnv,
    VersionedRolloutServer,
    make_base_actor,
    make_lagging_actor,
)


def evaluate_policy(env: StepwiseAuditEnv, actor, eval_tasks) -> dict[str, float]:
    srv = VersionedRolloutServer(actor, seed=999)
    corr_all, corr_tool, corr_step, n_tool, n_step = 0, 0, 0, 0, 0
    for idx, t in enumerate(eval_tasks):
        rows = run_episode(env, srv, t, idx, {"max_tokens": 3, "temperature": 1.0, "greedy": True})
        ok = int(rows[-1].reward > 0.5)
        corr_all += ok
        if t.mode == "tool_append":
            n_tool += 1
            corr_tool += ok
        else:
            n_step += 1
            corr_step += ok
    return {
        "overall_acc": round(corr_all / max(1, len(eval_tasks)), 4),
        "tool_acc": round(corr_tool / max(1, n_tool), 4),
        "stepwise_acc": round(corr_step / max(1, n_step), 4),
    }


def run_benchmark(step_fn, seed: int = 0, steps: int = 40) -> dict:
    t0 = time.perf_counter()
    env = StepwiseAuditEnv()
    base = make_base_actor(seed=100)
    lagging = make_lagging_actor(base)
    eval_tasks = env.sample_tasks(120, np.random.default_rng(777), prefix="eval")

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    actor = copy.deepcopy(base)
    srv = VersionedRolloutServer(lagging, seed=seed + 42)  # version 0 = lagging replica
    srv.sync_weights(1, actor.state_dict())                # version 1 = initial actor

    init_metrics = evaluate_policy(env, actor, eval_tasks)
    opt = torch.optim.AdamW(actor.parameters(), lr=8e-4, weight_decay=1e-4)

    for step in range(2, steps + 2):
        tasks = env.sample_tasks(8, rng, prefix=f"s{step}")
        shards = []
        for chunk in (tasks[:4], tasks[4:]):
            w_rows = []
            ep_local = 0
            for t in chunk:
                for k in range(6):
                    if k >= 4:
                        sched = [[(0, None)]] * 4
                        sp = {"max_tokens": 3, "temperature": 1.0}
                    else:
                        v0 = max(1, srv.current_version - 2)
                        v1 = max(1, srv.current_version - 1)
                        sched = [[(v0, 1), (v1, None)], [(v1, None)], [(v1, None)], [(v1, None)]]
                        sp = {"max_tokens": 3, "temperature": 1.0}
                    w_rows.extend(run_episode(env, srv, t, ep_local, sp, turn_schedules=sched))
                    ep_local += 1
            shards.append((w_rows, ep_local))

        batch = collate_worker_shards(shards)
        cfg = AsyncTrainConfig(current_version=srv.current_version)
        step_fn(actor, opt, batch, cfg)
        srv.sync_weights(step, actor.state_dict())

    final_metrics = evaluate_policy(env, actor, eval_tasks)
    return {
        "seed": seed,
        "steps": steps,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "init": init_metrics,
        "final": final_metrics,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(
        json.dumps(
            {
                "candidate_async_trainer": run_benchmark(async_ppo_step, seed=0, steps=40),
                "competing_unfiltered_offpolicy_ppo": run_benchmark(unfiltered_offpolicy_ppo_step, seed=0, steps=40),
            },
            indent=2,
        )
    )
