#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

PYTHON_BIN="${PYTHON_BIN:-python3}"
if ! "${PYTHON_BIN}" -c "import torch" >/dev/null 2>&1; then
  PYTHON_BIN="python"
fi

"${PYTHON_BIN}" - <<'PY'
import json
import time
import torch

from baselines import AdditiveHebbianBaseline
from srwm_model import SRWMModel
from train_protocol import MAX_STATE_BYTES_PER_EPISODE, evaluate_continual, meta_train, state_bytes_per_episode

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if dev.type == "cpu":
    torch.set_num_threads(1)

steps = 800 if dev.type == "cuda" else 160
results = {}
for name, cls in [("candidate_srwm", SRWMModel), ("competing_additive_hebbian", AdditiveHebbianBaseline)]:
    t0 = time.time()
    torch.manual_seed(202)
    net = cls().to(dev)
    n_params = sum(p.numel() for p in net.parameters())
    _, st = net(torch.randn(8, 4, 64, device=dev), torch.randint(0, 5, (8, 4), device=dev), None)
    s_bytes = state_bytes_per_episode(st, 4)
    tr = meta_train(net, steps=steps, batch_size=64, seed=202, device=dev)
    v1 = evaluate_continual(net, split="val", seed=501, scale=1, n_batches=6, batch_size=64, device=dev)
    v3 = evaluate_continual(net, split="val", seed=601, scale=3, n_batches=4, batch_size=64, device=dev)
    results[name] = {
        "params": n_params,
        "state_bytes": s_bytes,
        "max_state_bytes": MAX_STATE_BYTES_PER_EPISODE,
        "train_steps": steps,
        "final_train_loss": tr["final_train_loss"],
        "val_40tok": v1,
        "val_120tok_24shot": {"a_bwd": v3["a_bwd"], "abc_a": v3["abc_a"]},
        "elapsed_sec": round(time.time() - t0, 2),
    }

print(json.dumps({"device": str(dev), "comparison": results}, indent=2))
PY
