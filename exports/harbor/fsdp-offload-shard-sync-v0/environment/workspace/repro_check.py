"""Local reproduction & diagnostic script for fsdp-offload-shard-sync-v0."""
from __future__ import annotations

import argparse
import json

import torch

from colocated_sync import (
    ColocatedConfig,
    ColocatedTrainer,
    RolloutEngine,
    bootstrap_rollout_base,
    sync_trainer_to_rollout,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--world-size', type=int, default=2)
    parser.add_argument('--steps', type=int, default=3)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()

    has_cuda = torch.cuda.is_available() and not args.smoke
    device = torch.device('cuda' if has_cuda else 'cpu')

    cfg_1 = ColocatedConfig(world_size=1)
    cfg_w = ColocatedConfig(world_size=args.world_size)

    ref_1 = ColocatedTrainer(cfg_1, device)
    trainer = ColocatedTrainer(cfg_w, device)
    engine = RolloutEngine(cfg_w, device)
    bootstrap_rollout_base(trainer, engine)

    g = torch.Generator().manual_seed(99)
    eval_toks = torch.randint(0, cfg_w.vocab_size, (8, 16), generator=g).to(device)
    eval_tgts = torch.randint(0, cfg_w.vocab_size, (8, 16), generator=g).to(device)

    report = {'device': str(device), 'world_size': args.world_size, 'steps': []}
    try:
        # Step 0 check around sleep -> sync -> wake
        trainer.sleep()
        on_cpu = all(t.device.type == 'cpu' for t in trainer.all_managed_tensors())
        sync_trainer_to_rollout(trainer, engine)
        trainer.wake()

        lp_ref = ref_1.score_logprobs(eval_toks, eval_tgts)
        lp_tr = trainer.score_logprobs(eval_toks, eval_tgts)
        lp_eng = engine.score_logprobs(eval_toks, eval_tgts)
        report['step0_sleep_all_cpu'] = on_cpu
        report['steps'].append({
            'step': 0,
            'trainer_vs_ws1_max_diff': round(float((lp_tr - lp_ref).abs().max().item()), 6),
            'trainer_vs_engine_max_diff': round(float((lp_tr - lp_eng).abs().max().item()), 6),
        })

        for step in range(1, args.steps + 1):
            b_toks = torch.randint(0, cfg_w.vocab_size, (8, 16), generator=g).to(device)
            b_tgts = torch.randint(0, cfg_w.vocab_size, (8, 16), generator=g).to(device)
            b_adv = torch.randn(8, 16, generator=g).to(device)

            ref_1.train_step(b_toks, b_tgts, b_adv)
            trainer.train_step(b_toks, b_tgts, b_adv)

            trainer.sleep()
            sync_trainer_to_rollout(trainer, engine)
            trainer.wake()

            lp_ref = ref_1.score_logprobs(eval_toks, eval_tgts)
            lp_tr = trainer.score_logprobs(eval_toks, eval_tgts)
            lp_eng = engine.score_logprobs(eval_toks, eval_tgts)
            report['steps'].append({
                'step': step,
                'trainer_vs_ws1_max_diff': round(float((lp_tr - lp_ref).abs().max().item()), 6),
                'trainer_vs_engine_max_diff': round(float((lp_tr - lp_eng).abs().max().item()), 6),
            })
    except Exception as exc:
        report['error'] = f'{type(exc).__name__}: {exc}'

    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
