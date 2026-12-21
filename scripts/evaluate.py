#!/usr/bin/env python3
"""Benchmark a model served by any OpenAI-compatible endpoint (vLLM: scripts/serve_vllm_eval.sh).

Run base and tuned models with IDENTICAL flags, then compare with scripts/compare_results.py.
"""
import argparse
import asyncio
import json
from pathlib import Path

from qwen4lab.answers import ReasoningFormat
from qwen4lab.evaluation import run_eval, summarize


def make_chat_fn(base_url, api_key, model, effort, temperature, top_p, max_tokens):
    from openai import AsyncOpenAI
    client = AsyncOpenAI(base_url=base_url, api_key=api_key, timeout=3600, max_retries=2)

    async def chat(messages):
        kw = dict(model=model, messages=messages, temperature=temperature, top_p=top_p, max_tokens=max_tokens)
        if effort:  # per the official Qwen4 recipe: chat_template_kwargs.reasoning_effort
            kw["extra_body"] = {"chat_template_kwargs": {"reasoning_effort": effort}}
        r = await client.chat.completions.create(**kw)
        ch = r.choices[0]
        return {"content": ch.message.content or "", "finish_reason": ch.finish_reason,
                "completion_tokens": getattr(r.usage, "completion_tokens", 0) if r.usage else 0}
    return chat


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://localhost:8000/v1")
    ap.add_argument("--api-key", default="EMPTY")
    ap.add_argument("--model", required=True, help="served model name, or a LoRA module name")
    ap.add_argument("--data-dir", default="data/processed")
    ap.add_argument("--sets", nargs="+", default=["gsm8k", "math500", "arc_challenge", "logiqa"])
    ap.add_argument("--reasoning-effort", default="high", choices=["xhigh", "high", "low", "off", ""])
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--max-tokens", type=int, default=16384)
    ap.add_argument("--n-samples", type=int, default=1)
    ap.add_argument("--concurrency", type=int, default=64)
    ap.add_argument("--limit", type=int, default=0, help="first N problems per set (smoke tests)")
    ap.add_argument("--think-open", default="<think>")
    ap.add_argument("--think-close", default="</think>")
    ap.add_argument("--out", required=True, help="output dir, e.g. results/base")
    a = ap.parse_args()

    fmt = ReasoningFormat(a.think_open, a.think_close)
    chat = make_chat_fn(a.base_url, a.api_key, a.model, a.reasoning_effort, a.temperature, a.top_p, a.max_tokens)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    summary = {"args": vars(a), "sets": {}}
    for name in a.sets:
        rows = [json.loads(l) for l in open(Path(a.data_dir) / f"eval_{name}.jsonl", encoding="utf-8")]
        if a.limit:
            rows = rows[: a.limit]
        recs = asyncio.run(run_eval(chat, rows, a.n_samples, a.concurrency, fmt))
        with (out / f"samples_{name}.jsonl").open("w", encoding="utf-8") as f:
            for r in recs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        s = summarize(recs)
        summary["sets"][name] = s
        print(f"{name:14s} acc={s['accuracy']:.4f}  95%CI=[{s['ci95'][0]:.4f},{s['ci95'][1]:.4f}]  "
              f"format={s['format_rate']:.3f}  cutoff={s['length_cutoff_rate']:.3f}  errors={s['request_error_rate']:.3f}")
    (out / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
