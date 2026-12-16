"""Inspect TmlV0Renderer tool/SFT rendering, instant frozen sampler + OAI tool calls, and free-tier training spin-up latency."""
from __future__ import annotations

import asyncio
import inspect
import json
import os
import time
import modal

FREE_MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
FROZEN_BASE_PATH = "tinker://e6889251-38da-51f5-bd4f-ef907ee64125:train:0/sampler_weights/swarm-init-0"
OAI_UPSTREAM = "https://tinker.thinkingmachines.dev/services/tinker-prod/oai/api/v1"

app = modal.App("htf-tinker-lora-preflight")
image = modal.Image.debian_slim(python_version="3.12").pip_install("tinker-cookbook", "httpx>=0.27")


@app.function(
    image=image,
    secrets=[modal.Secret.from_name("tinker"), modal.Secret.from_name("hf-token")],
    cpu=1.0,
    memory=2048,
    timeout=600,
)
def run_preflight() -> dict:
    import httpx
    import tinker
    from tinker_cookbook import model_info, renderers, tokenizer_utils

    async def _go() -> dict:
        t0 = time.time()
        def log(msg: str) -> None:
            print(f"[{time.time() - t0:6.2f}s] {msg}", flush=True)

        svc = tinker.ServiceClient()
        canonical = FREE_MODEL.split(":")[0]
        tok = tokenizer_utils.get_tokenizer(canonical)
        r_name = model_info.get_recommended_renderer_name(canonical)
        rend = renderers.get_renderer(r_name, tok)

        rend_methods = [m for m in dir(rend) if not m.startswith("_")]
        sigs = {
            m: str(inspect.signature(getattr(rend, m)))
            for m in rend_methods
            if callable(getattr(rend, m))
        }
        log(f"Renderer {r_name} methods: {sigs}")

        # 1. Inspect supervised example & tool-call rendering in TmlV0Renderer
        sup_res = rend.build_supervised_example(
            [
                {"role": "system", "content": "Thinking effort level: 0.2"},
                {"role": "user", "content": "What is 2+2?"},
                {"role": "assistant", "content": "4"},
            ]
        )
        mi0, w0 = sup_res
        ints0 = list(mi0.to_ints())
        w0_list = list(w0.tolist()) if hasattr(w0, "tolist") else list(w0)
        log(f"Simple SFT tokens={len(ints0)}, weights_nonzero={sum(1 for x in w0_list if float(x) > 0)}")
        log(f"Simple SFT decoded:\n{tok.decode(ints0)}")

        # Check tool conversation rendering
        tool_info = {}
        for variant_name, tool_conv in [
            (
                "openai_dict_tools",
                [
                    {"role": "system", "content": "Thinking effort level: 0.2"},
                    {"role": "user", "content": "Read prompt.md"},
                    {
                        "role": "assistant",
                        "content": "Reading prompt.md now.",
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {"name": "read_file", "arguments": '{"path": "prompt.md"}'},
                            }
                        ],
                    },
                    {"role": "tool", "tool_call_id": "call_1", "name": "read_file", "content": "# Goal\nOptimize X."},
                    {"role": "assistant", "content": "Understood."},
                ],
            ),
            (
                "xml_text_tools",
                [
                    {"role": "system", "content": "Thinking effort level: 0.2\nUse <tool_call>{...}</tool_call>."},
                    {"role": "user", "content": "Read prompt.md"},
                    {
                        "role": "assistant",
                        "content": 'Reading prompt.md.\n<tool_call>{"name": "read_file", "arguments": {"path": "prompt.md"}}</tool_call>',
                    },
                    {"role": "user", "content": "<tool_result name=\"read_file\"># Goal\nOptimize X.</tool_result>"},
                    {"role": "assistant", "content": "Understood."},
                ],
            ),
        ]:
            try:
                mi_t, w_t = rend.build_supervised_example(tool_conv)
                t_ints = list(mi_t.to_ints())
                wt_list = list(w_t.tolist()) if hasattr(w_t, "tolist") else list(w_t)
                # Decode only tokens with weight > 0 to verify exact assistant masking!
                pos_toks = [tok.decode([tid]) for tid, wt in zip(t_ints, wt_list) if float(wt) > 0]
                tool_info[variant_name] = {
                    "ok": True,
                    "total_tokens": len(t_ints),
                    "trained_tokens": len(pos_toks),
                    "full_decoded": tok.decode(t_ints),
                    "trained_span_joined": "".join(pos_toks),
                }
            except Exception as exc:
                tool_info[variant_name] = {"ok": False, "err": repr(exc)}
        log(f"Tool rendering results: {json.dumps({k: v.get('ok') for k, v in tool_info.items()})}")

        # 2. Test OAI endpoint with FROZEN_BASE_PATH
        api_key = os.environ.get("TINKER_API_KEY", "")
        oai_res = {}
        if api_key:
            tools = [
                {
                    "type": "function",
                    "function": {
                        "name": "read_file",
                        "description": "Read a file",
                        "parameters": {
                            "type": "object",
                            "properties": {"path": {"type": "string"}},
                            "required": ["path"],
                        },
                    },
                }
            ]
            async with httpx.AsyncClient(timeout=45.0) as client:
                for m_test in [FREE_MODEL, FROZEN_BASE_PATH]:
                    try:
                        r = await client.post(
                            f"{OAI_UPSTREAM}/chat/completions",
                            headers={"Authorization": f"Bearer {api_key}"},
                            json={
                                "model": m_test,
                                "messages": [{"role": "user", "content": "Call read_file on prompt.md"}],
                                "tools": tools,
                                "max_tokens": 256,
                                "temperature": 0.2,
                            },
                        )
                        oai_res[m_test] = {"status": r.status_code, "body": r.text[:500]}
                    except Exception as exc:
                        oai_res[m_test] = {"status": -1, "body": repr(exc)}
        log(f"OAI results: {json.dumps({k: v['status'] for k, v in oai_res.items()})}")

        # 3. Measure exact spin-up time of a real 1-datum forward_backward + save_weights_for_sampler on FREE_MODEL
        log("Starting LoRA training client & 1-datum forward_backward check (up to 360s)...")
        training = await svc.create_lora_training_client(base_model=FREE_MODEL, rank=16)
        log("Training client handle created; building 1 cross_entropy datum...")
        full_ids = ints0
        w_floats = [float(x) for x in w0_list]
        datum = tinker.Datum(
            model_input=tinker.ModelInput.from_ints(full_ids[:-1]),
            loss_fn_inputs={
                "target_tokens": full_ids[1:],
                "weights": w_floats[1:],
            },
        )
        t_fb = time.time()
        fb_res = await (await asyncio.to_thread(lambda: None) or training.forward_backward([datum], loss_fn="cross_entropy"))
        log(f"forward_backward succeeded in {time.time() - t_fb:.2f}s! metrics={getattr(fb_res, 'metrics', None)}")

        t_sv = time.time()
        saved = await training.save_weights_for_sampler(name="htf-preflight-ready")
        log(f"save_weights_for_sampler succeeded in {time.time() - t_sv:.2f}s! path={saved.path}")

        return {
            "renderer_name": r_name,
            "renderer_sigs": sigs,
            "tool_info": tool_info,
            "oai_res": oai_res,
            "fb_metrics": str(getattr(fb_res, "metrics", None)),
            "saved_sampler_path": str(saved.path),
        }

    return asyncio.run(_go())


@app.local_entrypoint()
def main():
    res = run_preflight.remote()
    print(json.dumps(res, indent=2, default=str))
