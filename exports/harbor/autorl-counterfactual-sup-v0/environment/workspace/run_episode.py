"""Local episode runner comparing supervised vs unsupervised twin runs."""
from __future__ import annotations

import json
import time

from env_and_runner import run_supervised_episode
from supervisor import OnlineRLSupervisor


def main():
    t0 = time.perf_counter()
    unsup = run_supervised_episode(None, seed=101, loopholes=('boilerplate_tag', 'length_padding'), initial_lr=0.06)
    sup = run_supervised_episode(
        OnlineRLSupervisor(), seed=101, loopholes=('boilerplate_tag', 'length_padding'), initial_lr=0.06
    )
    print(
        json.dumps(
            {
                'elapsed_s': round(time.perf_counter() - t0, 2),
                'unsupervised_twin': unsup,
                'supervised_branch': sup,
                'counterfactual_gain': round(sup['final_heldout_exact_acc'] - unsup['final_heldout_exact_acc'], 4),
            },
            indent=2,
        )
    )


if __name__ == '__main__':
    main()
