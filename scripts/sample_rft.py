#!/usr/bin/env python3
"""Generate verified self-samples for SFT (rejection sampling).  Needs a running vLLM server
launched WITH `--reasoning-parser qwen4` (scripts/serve_vllm_eval.sh) so reasoning is returned
separately from the final answer.
"""
import argparse
import asyncio
import json
from pathlib import Path

from qwen4lab.answers import ReasoningFormat
from qwen4lab.evaluation import score_sample
from qwen4lab.openai_compat import get_reasoning
from qwen4lab.prompts import build_messages
from qwen4lab.rft import select_rft, to_sft_row


async def sample_all(args, rows, fmt):
    # Semaphore(0) never releases, so --concurrency 0 deadlocked the run
    # instead of failing; --k 0 sampled nothing and then overwrote the SFT
    # output with an empty file. Bool is an int subclass (True would mean 1).
    for name in ("k", "concurrency"):
        value = getattr(args, name)
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive int, got {value!r}")
    from openai import AsyncOpenAI
    client = AsyncOpenAI(base_url=args.base_url, api_key=args.api_key, timeout=3600, max_retries=2)
    sem = asyncio.Semaphore(args.concurrency)

    async def one(ex):
        async with sem:
            try:
                r = await client.chat.completions.create(
                    model=args.model, messages=build_messages(ex), temperature=args.temperature,
                    top_p=args.top_p, max_tokens=args.max_tokens,
                    extra_body={"top_k": args.top_k,
                                "chat_template_kwargs": {"reasoning_effort": args.reasoning_effort}})
            except Exception:
                return None
        ch = r.choices[0]
        content, reasoning = ch.message.content or "", get_reasoning(ch.message)
        rec = {"id": ex["id"], "finish_reason": ch.finish_reason, "content": content, "reasoning": reasoning}
        rec.update(score_sample(ex, content, fmt))
        return rec

    results = await asyncio.gather(*(one(ex) for ex in rows for _ in range(args.k)))
    return [r for r in results if r is not None]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://localhost:8000/v1")
    ap.add_argument("--api-key", default="EMPTY")
    ap.add_argument("--model", required=True)
    ap.add_argument("--data-dir", default="data/processed")
    ap.add_argument("--k", type=int, default=4, help="samples per problem")
    ap.add_argument("--max-per-problem", type=int, default=1)
    ap.add_argument("--max-pass-rate", type=float, default=0.9)
    ap.add_argument("--reasoning-effort", default="high", help="how the samples are generated")
    ap.add_argument("--target-mode", choices=["thinking", "off"], default="thinking",
                    help="mode the SFT rows train: off = the verified answer without its thinking")
    # The sampling Qwen recommends for Qwen4: self-samples should come from the policy that is evaluated.
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--concurrency", type=int, default=128)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--think-open", default="<think>")
    ap.add_argument("--think-close", default="</think>")
    a = ap.parse_args()
    for name in ("k", "concurrency"):  # fail before reading data or touching outputs
        if getattr(a, name) < 1:
            ap.error(f"--{name} must be a positive int, got {getattr(a, name)!r}")
    fmt = ReasoningFormat(a.think_open, a.think_close)
    d = Path(a.data_dir)
    for split, out_name in [("train", "sft_rft.jsonl"), ("val", "sft_rft_val.jsonl")]:
        rows = [json.loads(l) for l in open(d / f"{split}.jsonl", encoding="utf-8")]
        if a.limit:
            rows = rows[: a.limit]
        by_id = {r["id"]: r for r in rows}
        samples = asyncio.run(sample_all(a, rows, fmt))
        chosen = select_rft(samples, a.max_per_problem, a.max_pass_rate)
        with (d / out_name).open("w", encoding="utf-8") as f:
            for s in chosen:
                f.write(json.dumps(to_sft_row(by_id[s["id"]], s, a.target_mode == "thinking"), ensure_ascii=False) + "\n")
        solved = len({s["id"] for s in samples if s["correct"]})
        print(f"{split}: {len(samples)} samples, {solved}/{len(rows)} problems solved, kept {len(chosen)} -> {d/out_name}")


if __name__ == "__main__":
    main()
