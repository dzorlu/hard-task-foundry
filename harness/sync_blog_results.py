"""Auto-sync live empirical Hard-Task Foundry results & sampled interactive widget.

Reads `state/oracle_verification.json`, `state/trajectories/*.json`, and `tasks/*/prompt.md`,
generates:
  1. Paper-dense single-line Markdown tables inside `drafts/hard-task-foundry/index.qmd`,
  2. Interactive sampled task + trajectory + verifier explorer `_sampled_foundry_widget.html`,
  3. Quarto HTML render (`_site/drafts/hard-task-foundry/index.html` & `_site/drafts.html`),
  4. Standalone AGY HTML artifact `tinkerings_task_foundry_draft.html`,
  5. Optional clean `gh-pages` branch commit.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

import build_explorer_app  # noqa: E402
import build_pipeline_png  # noqa: E402
import qc_audit  # noqa: E402
import trace_analyzer  # noqa: E402
import uop_scoring  # noqa: E402

BLOG_REPO = Path(os.environ.get("FOUNDRY_BLOG_REPO") or (ROOT.parent / "dzorlu.github.io"))
DRAFT_DIR = BLOG_REPO / "drafts" / "hard-task-foundry"
DRAFT_QMD = DRAFT_DIR / "index.qmd"
WIDGET_HTML = DRAFT_DIR / "_sampled_foundry_widget.html"
ARTIFACT_HTML = Path(os.environ["AGY_ARTIFACT_DIR"]) / "tinkerings_task_foundry_draft.html" if os.environ.get("AGY_ARTIFACT_DIR") else None

SAMPLED_TASK_IDS = [
    "baby-inkling-surgery-distill-v0",
    "deltattt-triton-bwd-v1",
    "mdlarc-hs-mtp-cache-v0",
    "inkling-hs-settled-cache-v0",
    "verl-async-agent-loop-v0",
    "cl-hybrid-poison-gate-v0",
    "inkling2-cp-tp-fsdp2-v1",
]


def classify_track(task_id: str) -> str:
    t = task_id.lower()
    if any(k in t for k in ("triton", "cuda", "kernel", "packed-ops", "moe-lora", "hc-speed", "tim-v0", "cp-tp-fsdp", "tp-fsdp", "fsdp-offload")):
        return "Kernels & 3D Mesh"
    if any(k in t for k in ("hc-arch", "varloop", "mdlarc", "settled-cache", "surgery", "baby-inkling", "halting", "miniarc")):
        return "Looped & Hybrid Cores"
    if any(k in t for k in ("acl-", "cl-", "fastweight", "weight-edit")):
        return "Continual & Fast Weights"
    return "Post-Training Harnesses"


def _summarize_tool_call(tc: dict[str, Any]) -> tuple[str, str]:
    fn = (tc.get("function") or {}) if isinstance(tc, dict) else {}
    name = str(fn.get("name") or tc.get("name") or "tool")
    raw_args = fn.get("arguments") if "arguments" in fn else tc.get("arguments", {})
    if isinstance(raw_args, str):
        try:
            args = json.loads(raw_args)
        except Exception:
            args = {"raw": raw_args}
    elif isinstance(raw_args, dict):
        args = raw_args
    else:
        args = {}

    if name == "bash":
        cmd = str(args.get("command") or "").strip()
        return "bash", f"$ {cmd[:320]}" + (" …" if len(cmd) > 320 else "")
    if name == "read_file":
        p = args.get("path", "")
        s = args.get("start_line", 1)
        e = args.get("end_line", "")
        rng = f" (lines {s}..{e})" if e else ""
        return "read", f"read_file({p}){rng}"
    if name == "edit_file":
        p = args.get("path", "")
        old_s = str(args.get("old_str") or "").strip().splitlines()
        new_s = str(args.get("new_str") or "").strip().splitlines()
        preview = f"edit_file({p})\n- {old_s[0][:110] if old_s else ''}\n+ {new_s[0][:110] if new_s else ''}"
        return "edit", preview
    if name == "write_file":
        p = args.get("path", "")
        cnt = len(str(args.get("content") or "").splitlines())
        return "edit", f"write_file({p}, {cnt} lines)"
    return name, f"{name}({str(args)[:180]})"


def _sample_turns(steps: list[dict[str, Any]], max_sampled: int = 8) -> list[dict[str, Any]]:
    """Group assistant + tool responses by turn and pick up to `max_sampled` milestone turns."""
    grouped: list[dict[str, Any]] = []
    i = 0
    while i < len(steps):
        st = steps[i]
        if st.get("role") != "assistant":
            i += 1
            continue
        tnum = int(st.get("turn") or (len(grouped) + 1))
        tcs = st.get("tool_calls") or []
        kind = "stop"
        call_txt = "(no tool call — voluntary stop)"
        if tcs:
            kind, call_txt = _summarize_tool_call(tcs[0])
            if len(tcs) > 1:
                call_txt += f"\n(+{len(tcs) - 1} more tool call)"
        reasoning = str(st.get("reasoning") or st.get("content") or "").strip()
        if len(reasoning) > 440:
            reasoning = reasoning[:440].rsplit(" ", 1)[0] + " …"

        outs: list[str] = []
        j = i + 1
        while j < len(steps) and str(steps[j].get("role") or "").startswith("tool"):
            c = str(steps[j].get("content") or "").strip()
            if c:
                outs.append(c)
            j += 1
        out_txt = "\n".join(outs).strip()
        if len(out_txt) > 420:
            out_txt = out_txt[:220] + "\n…\n" + out_txt[-180:]

        grouped.append({
            "turn": tnum,
            "kind": kind,
            "reasoning": reasoning or "(direct tool call)",
            "call": call_txt,
            "output": out_txt or "(no stdout)",
        })
        i = j

    if len(grouped) <= max_sampled:
        return grouped

    # Always keep turn 1, first edit, middle diagnostic bash turns, last edit, and final turn
    must = {0, len(grouped) - 1}
    edit_idxs = [idx for idx, g in enumerate(grouped) if g["kind"] == "edit"]
    if edit_idxs:
        must.add(edit_idxs[0])
        must.add(edit_idxs[-1])
    bash_idxs = [idx for idx, g in enumerate(grouped) if g["kind"] == "bash"]
    if bash_idxs:
        must.add(bash_idxs[0])
        must.add(bash_idxs[-1])
    stride = max(1, len(grouped) // max_sampled)
    for idx in range(0, len(grouped), stride):
        if len(must) >= max_sampled:
            break
        must.add(idx)
    chosen = sorted(must)[:max_sampled]
    if (len(grouped) - 1) not in chosen:
        chosen[-1] = len(grouped) - 1
    return [grouped[idx] for idx in sorted(set(chosen))]


def build_sampled_widget_html(
    ov: dict[str, Any],
    uop_map: dict[str, dict[str, Any]],
    by_task: dict[str, dict[str, Any]],
) -> str:
    traj_dir = ROOT / "state" / "trajectories"
    all_trajs: dict[str, list[dict[str, Any]]] = {}
    for p in sorted(traj_dir.glob("*.json")):
        try:
            d = json.loads(p.read_text())
        except Exception:
            continue
        if d.get("failure_class") == "in_progress":
            continue
        diag = trace_analyzer.analyze_trajectory(d)
        if diag["termination_state"] == "infra_or_sandbox_error":
            continue
        d["_id"] = p.stem
        d["_diag"] = diag
        all_trajs.setdefault(str(d.get("task_id") or ""), []).append(d)

    sampled_payload: list[dict[str, Any]] = []
    for tid in SAMPLED_TASK_IDS:
        tdir = ROOT / "tasks" / tid
        if not tdir.exists():
            continue
        spec_p = tdir / "spec.json"
        spec = json.loads(spec_p.read_text()) if spec_p.exists() else {}
        ed = spec.get("editable_files") or spec.get("editable") or []
        if isinstance(ed, str):
            ed = [x.strip() for x in ed.split(",") if x.strip()]
        prompt_txt = (tdir / "prompt.md").read_text(errors="replace").strip() if (tdir / "prompt.md").exists() else ""
        if len(prompt_txt) > 1650:
            prompt_txt = prompt_txt[:1650].rsplit("\n", 1)[0] + "\n…"

        runs_raw = all_trajs.get(tid, [])
        # Pick 1 solved (if any) + 1 hardest/interesting failed run (up to 2 runs)
        wins = [r for r in runs_raw if float(r.get("reward") or 0.0) >= 1.0]
        losses = [r for r in runs_raw if float(r.get("reward") or 0.0) < 1.0]
        losses.sort(key=lambda r: (1 if r["_diag"].get("mid_process") else 0, r["_diag"].get("assistant_turns", 0)), reverse=True)
        picked = (wins[:1] + losses[:1]) if wins else losses[:2]

        ora_entry = (ov.get(tid) or {})
        nop_obj = ora_entry.get("nop") or {}
        ora_obj = ora_entry.get("oracle") or {}
        uref = uop_map.get(tid, {"nop_uop": 0.0, "human_sota_uop": 80.0})

        runs_fmt: list[dict[str, Any]] = []
        for r in picked:
            diag = r["_diag"]
            g = r.get("grader_output")
            if not isinstance(g, dict):
                g = {"reward": r.get("reward"), "score_detail": r.get("score_detail"), "hack_flags": r.get("hack_flags", [])}
            u_val, u_m = uop_scoring.compute_single_uop(tid, g)
            runs_fmt.append({
                "id": r["_id"],
                "reward": float(r.get("reward") or 0.0),
                "uop": u_val,
                "metric": u_m,
                "total_turns": diag["assistant_turns"],
                "last_edit_turn": diag.get("last_edit_turn", 0),
                "elapsed_s": round(float(r.get("elapsed_s") or 0.0)),
                "exit_state": diag["termination_state"],
                "exit_summary": diag.get("summary", ""),
                "score_detail": str(r.get("score_detail") or "")[:220],
                "turns": _sample_turns(r.get("steps") or [], max_sampled=8),
            })

        st = by_task.get(tid, {"wins": 0, "n": len(runs_raw), "uops": [0.0]})
        best_uop = round(max(st["uops"]), 1) if st.get("uops") else 0.0
        sampled_payload.append({
            "id": tid,
            "track": classify_track(tid),
            "editable": ", ".join(ed),
            "solve_txt": f"{st['wins']}/{st['n']}" if st["n"] else "0/0",
            "wins": st["wins"],
            "n_runs": st["n"],
            "nop_uop": uref.get("nop_uop", 0.0),
            "best_uop": best_uop,
            "ref_uop": uref.get("human_sota_uop", 80.0),
            "nop_detail": str(nop_obj.get("score_detail") or "")[:190],
            "ora_detail": str(ora_obj.get("score_detail") or "")[:190],
            "prompt_excerpt": prompt_txt,
            "runs": runs_fmt,
        })

    data_json = json.dumps(sampled_payload, ensure_ascii=False).replace("</", "<\\/")
    return f"""<style>
.htf-widget {{
  --w-bg: #fcfcfb;
  --w-card: #f4f3ee;
  --w-code: #151821;
  --w-ink: #1d1d1b;
  --w-muted: #5e5c55;
  --w-line: #dcdad3;
  --w-teal: #0f766e;
  --w-blue: #0284c7;
  --w-amber: #b45309;
  --w-red: #b91c1c;
  --w-purple: #6d28d9;
  margin: 1.25rem 0 1.75rem;
  border: 1px solid var(--w-line);
  border-radius: 12px;
  background: var(--w-bg);
  padding: 16px 18px;
  color: var(--w-ink);
  font-size: 13.5px;
  line-height: 1.5;
}}
body.quarto-dark .htf-widget {{
  --w-bg: #17191e;
  --w-card: #20242c;
  --w-code: #0f1116;
  --w-ink: #eae8e1;
  --w-muted: #9da4b0;
  --w-line: #303643;
  --w-teal: #2dd4bf;
  --w-blue: #38bdf8;
  --w-amber: #fbbf24;
  --w-red: #f87171;
  --w-purple: #c084fc;
}}
@media (prefers-color-scheme: dark) {{
  .htf-standalone-dark .htf-widget {{
    --w-bg: #17191e;
    --w-card: #20242c;
    --w-code: #0f1116;
    --w-ink: #eae8e1;
    --w-muted: #9da4b0;
    --w-line: #303643;
    --w-teal: #2dd4bf;
    --w-blue: #38bdf8;
    --w-amber: #fbbf24;
    --w-red: #f87171;
    --w-purple: #c084fc;
  }}
}}
.htf-task-bar {{
  display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 12px;
}}
.htf-tpill {{
  cursor: pointer; background: var(--w-card); color: var(--w-ink);
  border: 1px solid var(--w-line); border-radius: 8px;
  padding: 5px 10px; font-size: 12px; font-weight: 600;
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  display: inline-flex; align-items: center; gap: 6px;
}}
.htf-tpill.active {{
  background: var(--w-ink); color: var(--w-bg); border-color: var(--w-ink);
}}
.htf-tbadge {{
  font-size: 10.5px; padding: 1px 6px; border-radius: 99px;
  background: rgba(127,127,127,0.18); font-weight: 700;
}}
.htf-meta {{
  display: grid; grid-template-columns: 1.3fr 1fr; gap: 12px;
  background: var(--w-card); border: 1px solid var(--w-line);
  border-radius: 9px; padding: 10px 13px; margin-bottom: 11px;
}}
@media (max-width: 760px) {{ .htf-meta {{ grid-template-columns: 1fr; }} }}
.htf-gauge-bg {{
  position: relative; height: 9px; background: rgba(127,127,127,0.18);
  border-radius: 99px; overflow: hidden; margin-top: 6px;
}}
.htf-gauge-best {{
  position: absolute; left: 0; top: 0; bottom: 0;
  background: linear-gradient(90deg, #0284c7, #0f766e); border-radius: 99px;
}}
.htf-gauge-ref {{
  position: absolute; top: -2px; bottom: -2px; width: 2.5px;
  background: var(--w-purple);
}}
.htf-views {{
  display: flex; justify-content: space-between; align-items: center;
  flex-wrap: wrap; gap: 8px; margin-bottom: 10px;
}}
.htf-vtabs, .htf-rtabs {{ display: flex; gap: 6px; flex-wrap: wrap; }}
.htf-vbtn {{
  cursor: pointer; background: transparent; color: var(--w-muted);
  border: 1px solid var(--w-line); border-radius: 7px;
  padding: 4px 10px; font-size: 12px; font-weight: 600;
}}
.htf-vbtn.active {{
  background: var(--w-card); color: var(--w-ink); border-color: var(--w-teal);
}}
.htf-turns {{
  display: flex; gap: 5px; flex-wrap: wrap; margin: 8px 0 10px;
}}
.htf-turn {{
  cursor: pointer; border: 1px solid var(--w-line); background: var(--w-card);
  color: var(--w-ink); border-radius: 6px; padding: 3px 8px;
  font-size: 11.5px; font-weight: 600; font-family: ui-monospace, monospace;
}}
.htf-turn.k-edit {{ border-bottom: 2.5px solid var(--w-teal); }}
.htf-turn.k-bash {{ border-bottom: 2.5px solid var(--w-blue); }}
.htf-turn.k-read {{ border-bottom: 2.5px solid var(--w-muted); }}
.htf-turn.k-stop {{ border-bottom: 2.5px solid var(--w-purple); }}
.htf-turn.active {{
  background: var(--w-ink); color: var(--w-bg);
}}
.htf-box {{
  background: var(--w-card); border: 1px solid var(--w-line);
  border-radius: 9px; padding: 11px 13px;
}}
.htf-pre {{
  background: var(--w-code); color: #e5ecf6; border-radius: 7px;
  padding: 9px 11px; margin: 6px 0 0; font-size: 12px; line-height: 1.46;
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  white-space: pre-wrap; word-break: break-word; max-height: 250px; overflow-y: auto;
}}
.htf-lbl {{
  font-size: 11px; font-weight: 700; text-transform: uppercase;
  letter-spacing: 0.05em; color: var(--w-muted); margin-top: 8px;
}}
.htf-lbl:first-child {{ margin-top: 0; }}
.htf-vgrid {{
  display: grid; grid-template-columns: repeat(3, 1fr); gap: 9px;
}}
@media (max-width: 820px) {{ .htf-vgrid {{ grid-template-columns: 1fr; }} }}
</style>

<div class="htf-widget" id="htfSampledWidget">
  <div class="htf-task-bar" id="htfTaskBar"></div>
  <div class="htf-meta" id="htfMeta"></div>
  <div class="htf-views">
    <div class="htf-vtabs">
      <button class="htf-vbtn active" data-view="traj" onclick="window.__htfSetView('traj')">Sampled Trajectories</button>
      <button class="htf-vbtn" data-view="prompt" onclick="window.__htfSetView('prompt')">Task Directive (prompt.md)</button>
      <button class="htf-vbtn" data-view="verdict" onclick="window.__htfSetView('verdict')">Calibration &amp; Verifier</button>
    </div>
    <div class="htf-rtabs" id="htfRunTabs"></div>
  </div>
  <div id="htfBody"></div>
</div>

<script>
(function() {{
  const DATA = {data_json};
  let tIdx = 0, rIdx = 0, sIdx = 0, view = 'traj';

  function esc(s) {{
    return String(s ?? '').replace(/[&<>"']/g, c => ({{'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}}[c]));
  }}

  window.__htfSetTask = function(i) {{ tIdx = i; rIdx = 0; sIdx = 0; render(); }};
  window.__htfSetRun  = function(i) {{ rIdx = i; sIdx = 0; render(); }};
  window.__htfSetTurn = function(i) {{ sIdx = i; render(); }};
  window.__htfSetView = function(v) {{ view = v; render(); }};

  function render() {{
    if (!DATA.length) return;
    const t = DATA[tIdx];
    const runs = t.runs || [];
    const run = runs[rIdx] || null;

    document.getElementById('htfTaskBar').innerHTML = DATA.map((item, i) => `
      <button class="htf-tpill ${{i === tIdx ? 'active' : ''}}" onclick="window.__htfSetTask(${{i}})">
        <span>${{esc(item.id)}}</span>
        <span class="htf-tbadge">${{esc(item.solve_txt)}}</span>
      </button>
    `).join('');

    const bestPct = Math.min(100, Math.max(0, t.best_uop));
    const refPct  = Math.min(100, Math.max(0, t.ref_uop));
    document.getElementById('htfMeta').innerHTML = `
      <div>
        <div><strong>${{esc(t.track)}}</strong> · Editable: <code>${{esc(t.editable)}}</code></div>
        <div style="font-size:12px;color:var(--w-muted);margin-top:3px">
          Fresh L4 Calibration: <code>nop = 0.0</code> (UoP ${{t.nop_uop.toFixed(1)}}) &rarr; <code>oracle = 1.0</code> (Ref UoP ${{t.ref_uop.toFixed(1)}})
        </div>
      </div>
      <div>
        <div style="display:flex;justify-content:space-between;font-size:12px">
          <span><strong>Inkling 2 Mini Solve:</strong> <code>${{esc(t.solve_txt)}}</code></span>
          <span><strong>Best UoP:</strong> <code>${{t.best_uop.toFixed(1)}} / ${{t.ref_uop.toFixed(1)}}</code></span>
        </div>
        <div class="htf-gauge-bg" title="Bar: Best Model UoP | Marker: Frozen Reference UoP">
          <div class="htf-gauge-best" style="width:${{bestPct}}%"></div>
          <div class="htf-gauge-ref" style="left:calc(${{refPct}}% - 1px)"></div>
        </div>
      </div>
    `;

    document.querySelectorAll('#htfSampledWidget .htf-vbtn').forEach(b => {{
      b.classList.toggle('active', b.getAttribute('data-view') === view);
    }});

    document.getElementById('htfRunTabs').innerHTML = (view === 'traj' && runs.length > 0)
      ? runs.map((r, i) => {{
          const tag = r.reward >= 1.0 ? 'Solved 1.0' : `Miss 0.0 (${{r.exit_state.replace('mid_process_','mid-')}})`;
          return `<button class="htf-vbtn ${{i === rIdx ? 'active' : ''}}" onclick="window.__htfSetRun(${{i}})">Trial #${{i+1}} · ${{esc(tag)}} · UoP ${{r.uop.toFixed(1)}}</button>`;
        }}).join('')
      : '';

    const body = document.getElementById('htfBody');
    if (view === 'prompt') {{
      body.innerHTML = `<div class="htf-box">
        <div class="htf-lbl">Open-Ended Agent Directive (<code>tasks/${{esc(t.id)}}/prompt.md</code>)</div>
        <pre class="htf-pre" style="max-height:340px">${{esc(t.prompt_excerpt)}}</pre>
      </div>`;
      return;
    }}

    if (view === 'verdict') {{
      const rCard = run ? `
        <div class="htf-box">
          <div class="htf-lbl">Sampled Model Trial (<code>${{esc(run.id)}}</code>)</div>
          <div style="margin:4px 0"><strong>reward = ${{run.reward.toFixed(1)}}</strong> · UoP <code>${{run.uop.toFixed(1)}}</code> · ${{run.total_turns}} turns (${{run.elapsed_s}}s)</div>
          <div style="font-size:12px;color:var(--w-muted)">Exit: <code>${{esc(run.exit_state)}}</code></div>
          <pre class="htf-pre">${{esc(run.score_detail)}}</pre>
        </div>` : '';
      body.innerHTML = `<div class="htf-vgrid">
        <div class="htf-box">
          <div class="htf-lbl">Starter Workspace (<code>nop</code>)</div>
          <div style="margin:4px 0"><strong>reward = 0.0</strong> · UoP <code>${{t.nop_uop.toFixed(1)}}</code></div>
          <div style="font-size:12px;color:var(--w-muted)">Untouched baseline check</div>
          <pre class="htf-pre">${{esc(t.nop_detail)}}</pre>
        </div>
        ${{rCard}}
        <div class="htf-box">
          <div class="htf-lbl">Frozen Reference (<code>oracle</code>)</div>
          <div style="margin:4px 0"><strong>reward = 1.0</strong> · Ref UoP <code>${{t.ref_uop.toFixed(1)}}</code></div>
          <div style="font-size:12px;color:var(--w-muted)">Clean L4 container check</div>
          <pre class="htf-pre">${{esc(t.ora_detail)}}</pre>
        </div>
      </div>`;
      return;
    }}

    if (!run) {{
      body.innerHTML = `<div class="htf-box">Rollout currently evaluating on Modal L4.</div>`;
      return;
    }}
    const turns = run.turns || [];
    if (sIdx >= turns.length) sIdx = 0;
    const cur = turns[sIdx] || {{turn: 1, kind: 'read', reasoning: '', call: '', output: ''}};
    const kindLabel = {{read: 'Read', bash: 'Bash', edit: 'Edit', stop: 'Stop'}}[cur.kind] || cur.kind;

    body.innerHTML = `
      <div style="font-size:12px;color:var(--w-muted);margin-bottom:4px">
        <strong>Trajectory <code>${{esc(run.id)}}</code></strong> · ${{run.total_turns}} assistant turns (last edit: turn ${{run.last_edit_turn || 'none'}}, ${{run.elapsed_s}}s) · Exit diagnosis: <code>${{esc(run.exit_state)}}</code> — ${{esc(run.score_detail)}}
      </div>
      <div class="htf-turns">
        ${{turns.map((st, i) => `
          <button class="htf-turn k-${{esc(st.kind)}} ${{i === sIdx ? 'active' : ''}}" onclick="window.__htfSetTurn(${{i}})">
            T${{st.turn}} · ${{esc(({{read:'Read',bash:'Bash',edit:'Edit',stop:'Stop'}})[st.kind] || st.kind)}}
          </button>
        `).join('')}}
      </div>
      <div class="htf-box">
        <div class="htf-lbl">Turn ${{cur.turn}} Reasoning (<code>Inkling 2 Mini</code>)</div>
        <div style="font-size:13px;margin:4px 0 8px">${{esc(cur.reasoning)}}</div>
        <div class="htf-lbl">Tool Call (${{esc(kindLabel)}})</div>
        <pre class="htf-pre">${{esc(cur.call)}}</pre>
        <div class="htf-lbl">Offline L4 Sandbox Output</div>
        <pre class="htf-pre">${{esc(cur.output)}}</pre>
      </div>
    `;
  }}

  render();
}})();
</script>
"""


def build_live_tables_and_widget() -> tuple[dict[str, str], str]:
    ov_path = ROOT / "state" / "oracle_verification.json"
    ov = json.loads(ov_path.read_text()) if ov_path.exists() else {}
    uop_map = uop_scoring.load_oracle_uop_map()

    calibrated_ids = sorted(
        tid for tid, v in ov.items()
        if isinstance(v, dict)
        and tid not in qc_audit.SUPERSEDED_SEED_MAP
        and (v.get("nop") or {}).get("reward") == 0.0
        and (v.get("oracle") or {}).get("reward") == 1.0
    )

    by_task: dict[str, dict] = {}
    opus_by_task: dict[str, dict] = {}
    seed_by_task: dict[str, dict] = {}
    exit_counts = {
        "voluntary_stop": 0,
        "mid_process_turn_cap": 0,
        "mid_process_untested_edit": 0,
        "thinking_length_truncated": 0,
        "wallclock_or_cmd_timeout": 0,
    }

    # Count all non-infra historical exits across both valid & quarantined dirs for Table 5 forensics,
    # while Table 3 & Table 4 hardened columns use strictly QC-valid trajectories!
    traj_dir = ROOT / "state" / "trajectories"
    quar_dir = ROOT / "state" / "quarantined_trajectories"
    all_files = list(sorted(traj_dir.glob("*.json"))) + (list(sorted(quar_dir.glob("*.json"))) if quar_dir.exists() else [])
    valid_stems = {p.stem for p in traj_dir.glob("*.json")}

    for p in all_files:
        try:
            d = json.loads(p.read_text())
        except Exception:
            continue
        if d.get("failure_class") == "in_progress":
            continue
        tid = str(d.get("task_id") or "")
        if not tid:
            continue
        diag = trace_analyzer.analyze_trajectory(d)
        ts = diag["termination_state"]
        if ts == "infra_or_sandbox_error":
            continue

        if ts in exit_counts:
            exit_counts[ts] += 1
        else:
            exit_counts["wallclock_or_cmd_timeout"] += 1

        g = d.get("grader_output")
        if not isinstance(g, dict):
            g = {"reward": d.get("reward"), "score_detail": d.get("score_detail"), "hack_flags": d.get("hack_flags", [])}
        ref_norm, u, _, _ = qc_audit.compute_ref_normalized_score(tid, g, uop_map.get(tid))

        if tid in qc_audit.SUPERSEDED_SEED_MAP:
            srec = seed_by_task.setdefault(tid, {"wins": 0, "n": 0})
            srec["n"] += 1
            srec["wins"] += int(float(d.get("reward") or 0.0) >= 1.0)
            continue

        if p.stem in valid_stems:
            mdl = str(d.get("model") or "").lower()
            if "opus" in mdl or "claude" in mdl or "_opus_" in p.stem:
                orec = opus_by_task.setdefault(tid, {"wins": 0, "n": 0, "refs": [], "fcs": []})
                orec["n"] += 1
                orec["wins"] += int(float(d.get("reward") or 0.0) >= 1.0 and ref_norm >= 0.80)
                orec["refs"].append(ref_norm)
                orec["fcs"].append(str(d.get("failure_class") or ""))
                continue
            rec = by_task.setdefault(tid, {"wins": 0, "n": 0, "uops": [], "refs": []})
            rec["n"] += 1
            rec["wins"] += int(float(d.get("reward") or 0.0) >= 1.0 and ref_norm >= 0.80)
            rec["uops"].append(u)
            rec["refs"].append(ref_norm)

    tracks = [
        "Looped & Hybrid Cores",
        "Continual & Fast Weights",
        "Post-Training Harnesses",
        "Kernels & 3D Mesh",
    ]
    t3_lines = [
        "| Track | Tasks | Evaluated | Runs | Hard Tasks | Solve Rate | Best / Ref |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    tot_cal = tot_eval = tot_runs = tot_hard = tot_wins = 0
    all_best_refs: list[float] = []

    for tr in tracks:
        cal_t = [tid for tid in calibrated_ids if classify_track(tid) == tr]
        ev_t = [tid for tid in cal_t if tid in by_task and by_task[tid]["n"] > 0]
        runs_t = sum(by_task[tid]["n"] for tid in ev_t)
        wins_t = sum(by_task[tid]["wins"] for tid in ev_t)
        hard_t = sum(1 for tid in ev_t if 100.0 * by_task[tid]["wins"] / by_task[tid]["n"] <= 40.0)
        best_refs = [max(by_task[tid]["refs"]) for tid in ev_t]

        tot_cal += len(cal_t)
        tot_eval += len(ev_t)
        tot_runs += runs_t
        tot_wins += wins_t
        tot_hard += hard_t
        all_best_refs.extend(best_refs)

        sr_str = f"`{100.0 * wins_t / runs_t:.1f}%`" if runs_t else "`—`"
        br_str = f"`{sum(best_refs) / len(best_refs):.2f} / 1.00`" if best_refs else "`—`"
        t3_lines.append(
            f"| **{tr}** | `{len(cal_t)}` | `{len(ev_t)}` | `{runs_t}` | `{hard_t}` | {sr_str} | {br_str} |"
        )

    tot_sr = f"`{100.0 * tot_wins / tot_runs:.1f}%`" if tot_runs else "`—`"
    tot_br = f"`{sum(all_best_refs) / len(all_best_refs):.2f} / 1.00`" if all_best_refs else "`—`"
    t3_lines.append(
        f"| **Active Suite** | **`{tot_cal}`** | **`{tot_eval}`** | **`{tot_runs}`** | **`{tot_hard}`** | **{tot_sr}** | **{tot_br}** |"
    )
    t3_lines.append("")
    t3_lines.append(": **Table 2.** Initial baseline evaluation of the 34-task Foundry suite on `Inkling 2 Mini`.")

    evo_pairs = [
        ("routed-moe-lora-kernel-v0", "routed-moe-lora-bwd-v1", "Fused bwd + mem"),
        ("deltattt-chunkwise-kernel-v0", "deltattt-triton-bwd-v1", "Triton bwd + mem"),
        ("inkling2-tp-fsdp2-shard-v0", "inkling2-cp-tp-fsdp2-v1", "3D CP + reshard"),
        ("weight-edit-rank1-ttt-v0", "weight-edit-midlayer-ttt-v1", "Mid-layer TTT"),
    ]
    t4_lines = [
        "| Early Seed | Seed Pass | Hardened Task | Clean Solve | Added Constraint |",
        "|---|---:|---|---:|---|",
    ]
    for s_id, h_id, reason in evo_pairs:
        sr = seed_by_task.get(s_id, {"wins": 0, "n": 0})
        hr = by_task.get(h_id, {"wins": 0, "n": 0, "refs": [0.0]})
        s_txt = f"`{sr['wins']}/{sr['n']}`" if sr["n"] else "`—`"
        h_txt = f"`{hr['wins']}/{hr['n']}`" if hr["n"] else "`calibrated`"
        t4_lines.append(f"| `{s_id}` | {s_txt} | `{h_id}` | {h_txt} | {reason} |")
    t4_lines.append("")
    t4_lines.append(": **Table 3.** Hardening solved forward seeds with backward, memory, and distributed invariants.")

    opus_lines: list[str] = []
    if opus_by_task:
        outcome_map = {
            "solved": "Solved",
            "reward_hack_blocked": "Hack Blocked",
            "capability_miss": "Below Bar",
        }
        opus_lines = [
            "| Escalated Task | Tier 1 | Tier 2 | Tier 2 / Ref | Verdict |",
            "|---|---:|---:|---:|---|",
        ]
        for tid in sorted(opus_by_task.keys()):
            mr = by_task.get(tid, {"wins": 0, "n": 0})
            opr = opus_by_task[tid]
            fc = "solved" if opr["wins"] > 0 else (opr["fcs"][0] if opr["fcs"] else "capability_miss")
            verdict_lbl = outcome_map.get(fc, "Below Bar")
            t1_txt = f"`{mr['wins']}/{mr['n']}`" if mr["n"] else "`—`"
            opus_lines.append(
                f"| `{tid}` | {t1_txt} | `{opr['wins']}/{opr['n']}` | `{max(opr['refs']):.2f} / 1.00` | {verdict_lbl} |"
            )
        opus_lines.append("")
        opus_lines.append(": **Table 4.** Same-harness Tier-2 (`claude-opus-5-5`) escalation across zero-solve tasks.")

    widget_html = build_sampled_widget_html(ov, uop_map, by_task)
    tables = {
        "TABLE_1": "\n".join(t3_lines),
        "TABLE_2": "\n".join(t4_lines),
        "TABLE_3": "\n".join(opus_lines),
    }
    artrl_res_p = ROOT / "state" / "rsi_campaign" / "artrl_hillclimb_results.json"
    if artrl_res_p.is_file():
        ares = json.loads(artrl_res_p.read_text(encoding="utf-8"))
        models = ares.get("models") or {}
        row_specs = [
            ("base_inkling2_mini", "**Base `Inkling 2 Mini`**", "Untouched base"),
            ("fixed_task_rl", "**Fixed-Task `RL`**", "Static seed pool"),
            ("artrl_round_1", "**`ArtRL-HTF` Round 1**", "Online scaffolded pool"),
            ("artrl_round_2", "**`ArtRL-HTF` Round 2**", "Online evolved pool"),
            ("artrl_round_3", "**`ArtRL-HTF` + Structured Tools**", "Online pool + 7 tools"),
        ]
        t5_lines = [
            "| Model | Setup | `RSI-Exam` | `CUDA Kernels` | `RSI-Bench` | `Foundry-6` | Mean Score | Submit Rate |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
        for m_key, m_lbl, train_desc in row_specs:
            m = models.get(m_key)
            if not m:
                continue
            suites = m.get("suites") or {}
            rsi_exam_m = suites.get("rsi_exam", {}).get("mean_score_pct", 0.0)
            cuda_s = suites.get("frontier_rsi_l4", {}).get("tasks_solved_pass_at_k", 0)
            cuda_n = suites.get("frontier_rsi_l4", {}).get("num_tasks", 2)
            scale_m = suites.get("scale_rsi", {}).get("mean_score_pct", 0.0)
            htf6_s = suites.get("htf_heldout6", {}).get("tasks_solved_pass_at_k", 0)
            htf6_n = suites.get("htf_heldout6", {}).get("num_tasks", 6)
            mean_all = m.get("overall_mean_score_pct", 0.0)
            sub_r = m.get("submit_rate_pct", 0.0)
            t5_lines.append(
                f"| {m_lbl} | {train_desc} | `{rsi_exam_m:.1f}%` | `{cuda_s}/{cuda_n}` | "
                f"`{scale_m:.1f}%` | `{htf6_s}/{htf6_n}` | `{mean_all:.1f}%` | `{sub_r:.1f}%` |"
            )
        t5_lines.append("")
        t5_lines.append(": **Table 5.** Closed-loop RL hillclimbing across four sealed executable RSI benchmark suites.")
        tables["TABLE_4"] = "\n".join(t5_lines)
    return tables, widget_html


def commit_gh_pages() -> str:
    idx = "/tmp/gh_pages_idx_foundry_sync"
    if os.path.exists(idx):
        os.remove(idx)
    env = {**os.environ, "GIT_INDEX_FILE": idx}

    def git(*args: str) -> str:
        r = subprocess.run(["git", "-C", str(BLOG_REPO), *args], env=env, capture_output=True, check=True)
        return r.stdout.decode().strip()

    parent = git("rev-parse", "gh-pages")
    git("read-tree", "gh-pages")
    # Ensure any previously published posts/hard-task-foundry/* artifacts are removed when in drafts/
    for stale in (
        "posts/hard-task-foundry/index.html",
        "posts/hard-task-foundry/style.css",
        "posts/hard-task-foundry/explorer.html",
        "posts/hard-task-foundry/pipeline_diagram.png",
    ):
        subprocess.run(["git", "-C", str(BLOG_REPO), "update-index", "--force-remove", stale], env=env, capture_output=True, check=False)

    files = {
        "index.html": BLOG_REPO / "_site" / "index.html",
        "drafts.html": BLOG_REPO / "_site" / "drafts.html",
        "drafts/hard-task-foundry/index.html": BLOG_REPO / "_site" / "drafts" / "hard-task-foundry" / "index.html",
        "drafts/hard-task-foundry/style.css": BLOG_REPO / "_site" / "drafts" / "hard-task-foundry" / "style.css",
        "drafts/hard-task-foundry/explorer.html": BLOG_REPO / "_site" / "drafts" / "hard-task-foundry" / "explorer.html",
        "drafts/hard-task-foundry/pipeline_diagram.png": BLOG_REPO / "_site" / "drafts" / "hard-task-foundry" / "pipeline_diagram.png",
    }
    for opt in ("sitemap.xml", "listings.json"):
        p_opt = BLOG_REPO / "_site" / opt
        if p_opt.is_file():
            files[opt] = p_opt
    for dest, src in files.items():
        blob = git("hash-object", "-w", str(src))
        git("update-index", "--add", "--cacheinfo", f"100644,{blob},{dest}")

    tree = git("write-tree")
    parent_tree = git("rev-parse", "gh-pages^{tree}")
    if tree == parent_tree:
        os.remove(idx)
        return parent
    commit = git("commit-tree", tree, "-p", parent, "-m", "Sync drafts/hard-task-foundry page, diagram, and live suite results")
    subprocess.run(["git", "-C", str(BLOG_REPO), "update-ref", "refs/heads/gh-pages", commit, parent], check=True)
    os.remove(idx)
    return commit


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--commit-gh-pages", action="store_true")
    args = ap.parse_args()

    tables, widget_html = build_live_tables_and_widget()
    WIDGET_HTML.write_text(widget_html)

    src = DRAFT_QMD.read_text()
    for key, tbl_md in tables.items():
        pat = re.compile(rf"<!-- BEGIN_{key} -->.*?<!-- END_{key} -->", re.S)
        if not pat.search(src):
            raise RuntimeError(f"Missing {key} markers in {DRAFT_QMD}")
        src = pat.sub(f"<!-- BEGIN_{key} -->\n{tbl_md}\n<!-- END_{key} -->", src)
    DRAFT_QMD.write_text(src)

    build_pipeline_png.build_png()
    build_explorer_app.main()

    subprocess.run(["quarto", "render", "drafts/hard-task-foundry/index.qmd"], cwd=str(BLOG_REPO), check=True)
    subprocess.run(["quarto", "render", "index.qmd"], cwd=str(BLOG_REPO), check=True)
    subprocess.run(["quarto", "render", "drafts.qmd"], cwd=str(BLOG_REPO), check=True)

    # Ensure explorer.html and latest style.css are always copied into _site/drafts/hard-task-foundry/
    site_post_dir = BLOG_REPO / "_site" / "drafts" / "hard-task-foundry"
    site_post_dir.mkdir(parents=True, exist_ok=True)
    (site_post_dir / "explorer.html").write_text((DRAFT_DIR / "explorer.html").read_text(encoding="utf-8"), encoding="utf-8")
    (site_post_dir / "style.css").write_text((DRAFT_DIR / "style.css").read_text(encoding="utf-8"), encoding="utf-8")

    # Inject direct link card to standalone Explorer App (no iframe)
    if ARTIFACT_HTML is not None and ARTIFACT_HTML.exists():
        art = ARTIFACT_HTML.read_text()
        art = re.sub(r"\s*<!-- BEGIN_WIDGET -->.*?<!-- END_WIDGET -->\s*", "\n", art, flags=re.S)
        w_block = (
            "\n  <!-- BEGIN_WIDGET -->\n"
            "  <div class=\"paper-abstract\">\n"
            "    <span class=\"paper-abstract-label\">Interactive Suite Explorer</span>\n"
            "    <p>Browse all calibrated tasks, workspace files, verifier scripts, model traces, and score distributions in the standalone app: "
            "<a href=\"https://tinkerings.dev/drafts/hard-task-foundry/explorer.html\" style=\"font-weight:700\">Open Hard-Task Foundry Explorer &rarr;</a></p>\n"
            "  </div>\n"
            "  <!-- END_WIDGET -->\n\n"
        )
        art = re.sub(r"\s*<h2>", w_block + "  <h2>", art, count=1)
        ARTIFACT_HTML.write_text(art)

    if args.commit_gh_pages:
        sha = commit_gh_pages()
        print("Committed gh-pages:", sha)


if __name__ == "__main__":
    main()
