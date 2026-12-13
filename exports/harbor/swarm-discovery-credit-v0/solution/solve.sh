#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p "/workspace/swarm_rl"
cp "${SCRIPT_DIR}/files/swarm_rl/mailbox.py" "/workspace/swarm_rl/mailbox.py"
mkdir -p "/workspace/swarm_rl"
cp "${SCRIPT_DIR}/files/swarm_rl/credit.py" "/workspace/swarm_rl/credit.py"
mkdir -p "/workspace/swarm_rl"
cp "${SCRIPT_DIR}/files/swarm_rl/trainer.py" "/workspace/swarm_rl/trainer.py"
