# Hard-Task Foundry (`htf`)

Model-agnostic CLI, Stdio **MCP** server, and native **Antigravity (`agy`)** & **Claude Code (`claude`)** plugins for harvesting, composing, calibrating, and probing hard multi-file agent benchmarks quietly in the background.

- **Writeup (Draft):** <https://tinkerings.dev/drafts/hard-task-foundry/>
- **Interactive Suite & Trace Explorer (29 Tasks):** <https://tinkerings.dev/drafts/hard-task-foundry/explorer.html>

Both **Tier 1** (your target model under study) and **Tier 2** (stronger escalation validator when Tier 1 scores `< 50%`) run through the **exact same harness**: identical system prompt, 5 tools (`bash`, `read_file`, `write_file`, `edit_file`, `submit`), offline GPU container, turn/time countdowns, and clean-room verifier.

---

## 1. Put Your Tokens & Choose Any Models (One-Time Setup)

Drop provider keys in plain single-line files (`~/<provider>.txt` or `./<provider>.txt`), or use standard env vars:

- **Anthropic (`anthropic:<model>`):** `~/claude.txt` (or `ANTHROPIC_API_KEY`)
- **OpenAI (`openai:<model>`):** `~/openai.txt` (or `OPENAI_API_KEY`)
- **Gemini (`gemini:<model>`):** `~/gemini.txt` (or `GEMINI_API_KEY`)
- **OpenRouter (`openrouter:<model>`):** `~/openrouter.txt` (or `OPENROUTER_API_KEY`)
- **Local vLLM / SGLang (`vllm:<model>`, `sglang:<model>`):** no key needed (`--tier1-base-url http://localhost:8000/v1`)
- **Tinker (`tinker:<model>`):** Modal `tinker-proxy` (`:peft:65536:free` is `$0.00`)

Configure any Tier-1 and Tier-2 model pair (persisted in `state/foundry_config.json`):

```bash
# Example A: OpenAI mini -> Claude Opus escalation
./htf config --tier1 openai:gpt-5-mini --tier2 anthropic:claude-opus-5-5

# Example B: Local vLLM checkpoint -> OpenAI o3 escalation
./htf config --tier1 vllm:my-coder-32b --tier1-base-url http://localhost:8000/v1 --tier2 openai:o3

# Example C: Current workspace default (Free Tinker SKU -> Claude Opus)
./htf config --tier1 tinker:thinkingmachines/Inkling-2-Mini:peft:65536:free --tier2 anthropic:claude-opus-5-5

./htf doctor
```

---

## 2. Run Non-Intrusively in the Background & Monitor

```bash
./htf start            # detached background worker (nice +10) + local web UI
./htf monitor          # instant snapshot (active rollout turns, Tier-1/Tier-2 solve rates)
./htf monitor --watch  # live auto-refreshing dashboard (Ctrl-C exits monitor ONLY)
./htf logs -f          # stream background logs (Ctrl-C detaches safely)
./htf stop             # pause/stop the background worker cleanly
```

Browser dashboard: **`http://127.0.0.1:8787`**

---

## 3. Plug Into `agy`, `claude`, or Any MCP CLI

```bash
./htf install                  # workspace (.agents/plugins/ + .claude/ + .mcp.json)
./htf install --scope global   # machine-wide (~/.gemini/config/plugins/ + ~/.claude/)
```

---

## 4. Task Authoring & Export Commands

```bash
./htf mine                                                       # mine user corrections, commits, & blocked shortcuts
./htf init my-task-v0 --editable pkg/a.py,pkg/b.py,pkg/c.py      # scaffold a 3-file composite task
./htf check-composability my-task-v0                             # verify nop=0, oracle=1, and 2-of-3 ablations=0
./htf calibrate --tasks my-task-v0                               # fresh Modal L4 dual calibration
./htf export                                                     # export 7/7 Harbor benchmark packages
```

## Tests

```bash
python3 -W error -m unittest discover -s tests -v
```
