#!/usr/bin/env python3
"""Benchmark a model served by any OpenAI-compatible endpoint: local vLLM (scripts/serve_vllm_eval.sh)
or a hosted API such as OpenRouter (docs/baseline_api.md).

Run base and tuned models with IDENTICAL flags, then compare with scripts/compare_results.py.
The API key is never written to the output directory: pass it through an environment variable
(--api-key-env OPENROUTER_API_KEY) so results can be committed and published as they are.
"""
import argparse
import asyncio
import datetime as dt
import hashlib
import json
import os
import platform
import subprocess
from collections import Counter
from importlib import metadata
from pathlib import Path
from urllib.parse import urlsplit

from qwen4lab.answers import ReasoningFormat
from qwen4lab.evaluation import is_request_error, run_eval, summarize
from qwen4lab.openai_compat import choice_error, get_reasoning, response_provider


# What Qwen's model card recommends for Qwen4, by mode. A flag given on the command line wins.
SAMPLING = {"thinking": {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "presence_penalty": 0.0},
            "off": {"temperature": 0.7, "top_p": 0.80, "top_k": 20, "presence_penalty": 1.5}}


def make_chat_fn(base_url, api_key, model, effort, temperature, top_p, max_tokens,
                 extra_body=None, max_retries=2, timeout=3600, top_k=0, presence_penalty=0.0):
    from openai import AsyncOpenAI
    client = AsyncOpenAI(base_url=base_url, api_key=api_key, timeout=timeout, max_retries=max_retries)

    async def chat(messages):
        kw = dict(model=model, messages=messages, temperature=temperature, top_p=top_p, max_tokens=max_tokens)
        if presence_penalty:
            kw["presence_penalty"] = presence_penalty
        body = {"top_k": top_k} if top_k else {}
        if effort:  # per the official Qwen4 recipe: chat_template_kwargs.reasoning_effort
            body["chat_template_kwargs"] = {"reasoning_effort": effort}
            if effort == "off":  # the same switch again, for reasoning parsers that only know Qwen3's name for it
                body["chat_template_kwargs"]["enable_thinking"] = False
        body.update(extra_body or {})  # e.g. OpenRouter's {"reasoning": ..., "provider": ...}
        if body:
            kw["extra_body"] = body
        r = await client.chat.completions.create(**kw)
        if not r.choices:
            raise RuntimeError("response has no choices")
        ch = r.choices[0]
        err = choice_error(ch)
        if err:  # a router can report an upstream failure inside an HTTP-200 body
            raise RuntimeError(err)
        return {"content": ch.message.content or "", "reasoning": get_reasoning(ch.message),
                "finish_reason": ch.finish_reason,
                "completion_tokens": getattr(r.usage, "completion_tokens", 0) if r.usage else 0,
                "served_model": r.model, "provider": response_provider(r)}
    return chat


def resolve_api_key(a) -> str:
    if a.api_key:
        return a.api_key
    if a.api_key_env:
        key = os.environ.get(a.api_key_env, "")
        if not key:
            raise SystemExit(f"environment variable {a.api_key_env} is empty or not set")
        return key
    return "EMPTY"  # local vLLM ignores the key


def public_args(a) -> dict:
    """Arguments safe to publish: never the key itself, and no credentials embedded in the URL."""
    d = dict(vars(a))
    d["api_key"] = "<redacted>" if a.api_key else None
    u = urlsplit(a.base_url)
    d["base_url"] = f"{u.scheme}://{u.hostname or ''}{f':{u.port}' if u.port else ''}{u.path}"
    return d


def git_state() -> dict:
    root = Path(__file__).resolve().parents[1]
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True,
                                text=True, timeout=10).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=root,
                                    capture_output=True, text=True, timeout=10).stdout.strip())
        return {"commit": commit or None, "dirty": dirty if commit else None}
    except (OSError, subprocess.SubprocessError):
        return {"commit": None, "dirty": None}


def versions(*names) -> dict:
    out = {}
    for n in names:
        try:
            out[n] = metadata.version(n)
        except metadata.PackageNotFoundError:
            out[n] = None
    return out


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: Path, rows) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(path)


async def evaluate_set(a, chat, fmt, name, rows, out: Path) -> tuple[list[dict], int]:
    """All records of one benchmark, and how many of them an earlier session had already written."""
    path = out / f"samples_{name}.jsonl"
    wanted = [(ex["id"], s) for ex in rows for s in range(a.n_samples)]
    wanted_set = set(wanted)
    done = {}
    if a.resume and path.exists():
        old = load_jsonl(path)
        extra = sum((r["id"], r["sample"]) not in wanted_set for r in old)
        if extra:  # rewriting the file below would throw away answers already paid for
            raise SystemExit(f"{path} holds {extra} answers that this command does not ask for (a smaller --limit or "
                             "--n-samples, or other data): use another --out")
        done = {(r["id"], r["sample"]): r for r in old if not is_request_error(r)}
        print(f"{name}: resuming, {len(done)}/{len(wanted)} samples already done")
    write_jsonl(path, done.values())  # drop stale/errored records before appending new ones
    kept = len(done)

    with path.open("a", encoding="utf-8") as f:
        def append(rec):  # incremental, so an interrupted run loses nothing already paid for
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
        new = await run_eval(chat, rows, a.n_samples, a.concurrency, fmt, skip=set(done),
                             on_record=append, keep_reasoning=a.save_reasoning)
    for r in new:
        done[(r["id"], r["sample"])] = r
    recs = [done[k] for k in wanted if k in done]
    write_jsonl(path, recs)  # final file in canonical (problem, sample) order
    return recs, kept


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://localhost:8000/v1")
    ap.add_argument("--api-key", default=None,
                    help="literal key (avoid: prefer --api-key-env). Never written to the output.")
    ap.add_argument("--api-key-env", default="",
                    help="read the key from this environment variable, e.g. OPENROUTER_API_KEY")
    ap.add_argument("--model", required=True, help="served model name, or a LoRA module name")
    ap.add_argument("--data-dir", default="data/processed")
    ap.add_argument("--sets", nargs="+", default=["gsm8k", "math500", "arc_challenge", "logiqa"])
    ap.add_argument("--reasoning-effort", default="high", choices=["xhigh", "high", "low", "off", ""],
                    help="sent as chat_template_kwargs (vLLM). Use '' for hosted APIs and set their "
                         "own knob through --extra-body instead")
    ap.add_argument("--extra-body", default="",
                    help='JSON object merged into the request body, e.g. \'{"reasoning": {"effort": "high"}}\'')
    for flag, kind in (("--temperature", float), ("--top-p", float), ("--top-k", int), ("--presence-penalty", float)):
        ap.add_argument(flag, type=kind, default=None, help="default: Qwen's recommendation for the mode (SAMPLING)")
    ap.add_argument("--max-tokens", type=int, default=16384)
    ap.add_argument("--n-samples", type=int, default=1)
    ap.add_argument("--concurrency", type=int, default=64)
    ap.add_argument("--max-retries", type=int, default=2, help="client retries with backoff (429/5xx)")
    ap.add_argument("--timeout", type=float, default=3600, help="seconds per request")
    ap.add_argument("--limit", type=int, default=0, help="first N problems per set (smoke tests)")
    ap.add_argument("--resume", action="store_true",
                    help="keep finished samples in --out and only request missing or failed ones")
    ap.add_argument("--save-reasoning", action="store_true",
                    help="also store the separately returned thinking text (large files)")
    ap.add_argument("--think-open", default="<think>")
    ap.add_argument("--think-close", default="</think>")
    ap.add_argument("--out", required=True, help="output dir, e.g. results/base")
    a = ap.parse_args()
    for name, value in SAMPLING["off" if a.reasoning_effort == "off" else "thinking"].items():
        if getattr(a, name) is None:
            setattr(a, name, value)
    for name in ("n_samples", "concurrency"):  # fail before touching outputs
        if getattr(a, name) < 1:
            ap.error(f"--{name.replace('_', '-')} must be a positive int, got {getattr(a, name)!r}")
    if a.max_retries < 0 or a.limit < 0 or a.top_k < 0:
        ap.error("--max-retries, --limit and --top-k must be non-negative")
    try:
        extra_body = json.loads(a.extra_body) if a.extra_body else {}
    except json.JSONDecodeError as e:
        ap.error(f"--extra-body is not valid JSON: {e}")
    if not isinstance(extra_body, dict):
        ap.error("--extra-body must be a JSON object")

    fmt = ReasoningFormat(a.think_open, a.think_close)
    chat = make_chat_fn(a.base_url, resolve_api_key(a), a.model, a.reasoning_effort, a.temperature, a.top_p,
                        a.max_tokens, extra_body, a.max_retries, a.timeout, a.top_k, a.presence_penalty)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    summary = {"args": public_args(a), "sets": {},
               "provenance": {"started_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                              "git": git_state(), "python": platform.python_version(),
                              "packages": versions("qwen4lab", "openai", "math-verify", "numpy"),
                              "answers_from_earlier_sessions": 0, "data_sha256": {}}}
    asyncio.run(run_all(a, chat, fmt, out, summary))
    summary["provenance"]["finished_utc"] = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    (out / "summary.json").write_text(json.dumps(summary, indent=2))


async def run_all(a, chat, fmt, out: Path, summary: dict) -> None:
    # ONE event loop for every benchmark: the HTTP client keeps pooled connections bound to the loop
    # that opened them, and a fresh asyncio.run() per benchmark made later benchmarks reuse dead
    # connections -- requests failed and were scored as wrong answers.
    for name in a.sets:
        data_path = Path(a.data_dir) / f"eval_{name}.jsonl"
        summary["provenance"]["data_sha256"][name] = hashlib.sha256(data_path.read_bytes()).hexdigest()
        rows = load_jsonl(data_path)
        if a.limit:
            rows = rows[: a.limit]
        recs, kept = await evaluate_set(a, chat, fmt, name, rows, out)
        summary["provenance"]["answers_from_earlier_sessions"] += kept
        s = summarize(recs)
        for key in ("served_model", "provider"):
            c = Counter(r[key] for r in recs if r.get(key))
            if c:
                s[f"{key}_counts"] = dict(c.most_common())
        summary["sets"][name] = s
        print(f"{name:14s} acc={s['accuracy']:.4f}  95%CI=[{s['ci95'][0]:.4f},{s['ci95'][1]:.4f}]  "
              f"format={s['format_rate']:.3f}  cutoff={s['length_cutoff_rate']:.3f}  errors={s['request_error_rate']:.3f}")
        if s["request_error_rate"] > 0:
            print(f"  WARNING: {name}: some requests failed and are scored as wrong; "
                  f"re-run the same command with --resume to retry only those")


if __name__ == "__main__":
    main()
