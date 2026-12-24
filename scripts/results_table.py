#!/usr/bin/env python3
"""Render one evaluate.py run (its summary.json) as a markdown table for the README / results notes.

    python scripts/results_table.py results/baseline-api --out results/baseline-api/RESULTS.md
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def pct(x):
    return f"{100 * x:.1f}"


def top_k(args: dict) -> str:
    return f", top-k {args['top_k']}" if args.get("top_k") else ""


def hardware_line(env: dict) -> str:
    """One sentence from the environment.json that scripts/gpu_baseline.sh writes, or that describes a run without a GPU."""
    if env.get("hardware"):
        return f"Hardware: {env['hardware']}; checkpoint `{env.get('model')}`; {env.get('server')}."
    gpus = env.get("gpus") or []
    gpu = gpus[0]["name"] if gpus else "unknown GPU"
    pk = env.get("packages") or {}
    parts = [f"Hardware: {env.get('tensor_parallel') or 1}x {gpu}" + (f" (driver {gpus[0]['driver']})" if gpus and gpus[0].get("driver") else ""),
             f"checkpoint `{env.get('model')}`",
             f"vLLM {pk.get('vllm') or '?'}, reasoning parser `{env.get('reasoning_parser')}`, "
             f"KV cache: {env.get('kv_cache_flags')}"]
    secs, tps = env.get("eval_wall_seconds"), env.get("completion_tokens_per_second")
    if secs:
        parts.append(f"evaluation wall time {secs // 3600}h{secs % 3600 // 60:02d}m"
                     + (f", {tps:,.0f} completion tokens/s" if tps else ""))
    if env.get("platform"):
        parts.append(f"platform: {env['platform']}")
    if env.get("lium_pod"):
        parts.append(f"Lium pod `{env['lium_pod']}`")
    return "; ".join(parts) + "."


def render(summary: dict, title: str = "", environment: dict | None = None) -> str:
    a, prov = summary["args"], summary.get("provenance", {})
    effort = a.get("reasoning_effort") or "-"
    extra = a.get("extra_body") or ""
    served = sorted({m for s in summary["sets"].values() for m in s.get("served_model_counts", {})})
    providers = sorted({p for s in summary["sets"].values() for p in s.get("provider_counts", {})})
    git, kept = prov.get("git") or {}, prov.get("answers_from_earlier_sessions")
    lines = []
    if title:
        lines += [f"### {title}", ""]
    lines += [
        f"Model `{a['model']}` via `{a['base_url']}`"
        + (f" (served model: {', '.join(f'`{m}`' for m in served)})" if served else "")
        + (f"; upstream provider(s): {', '.join(providers)}" if providers else "") + ".",
        f"Sampling: temperature {a['temperature']}, top-p {a['top_p']}{top_k(a)}, max {a['max_tokens']} completion tokens, "
        f"{a['n_samples']} sample(s) per problem, reasoning effort `{effort}`"
        + (f", extra body `{extra}`" if extra else "") + ".",
        f"Run {prov.get('started_utc', '?')} -> {prov.get('finished_utc', '?')} at commit "
        f"`{(git.get('commit') or '?')[:12]}`{' (uncommitted changes)' if git.get('dirty') else ''}"
        + (f"; {kept:,} of the answers come from earlier sessions of the same run" if kept else "") + ".",
    ]
    if environment:
        lines.append(hardware_line(environment))
    lines += [
        "",
        "| benchmark | problems | accuracy (%) | 95% CI (%) | format ok (%) | thinking truncated (%) "
        "| hit max tokens (%) | request errors (%) | mean completion tokens |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for name, s in summary["sets"].items():
        if not s.get("n_problems"):
            lines.append(f"| {name} | 0 | - | - | - | - | - | - | - |")
            continue
        lo, hi = s["ci95"]
        lines.append(
            f"| {name} | {s['n_problems']} | {pct(s['accuracy'])} | [{pct(lo)}, {pct(hi)}] | {pct(s['format_rate'])} | "
            f"{pct(s['truncated_thinking_rate'])} | {pct(s['length_cutoff_rate'])} | {pct(s['request_error_rate'])} | "
            f"{s['mean_completion_tokens']:.0f} |")
    lines += ["", "CI: 95% interval over problems (Wilson with one answer per problem, bootstrap with several). Failed requests and truncated thinking are scored as wrong."]
    if a.get("limit"):
        lines.append(f"**Partial run:** only the first {a['limit']} problems of each benchmark (--limit).")
    if any(s.get("request_error_rate") for s in summary["sets"].values()):
        lines.append("**Some requests failed** - re-run evaluate.py with --resume before publishing these numbers.")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", help="directory written by scripts/evaluate.py")
    ap.add_argument("--title", default="")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    run = Path(a.run_dir)
    env_path = run / "environment.json"
    env = json.loads(env_path.read_text()) if env_path.exists() else None
    table = render(json.loads((run / "summary.json").read_text()), a.title, env)
    print(table)
    if a.out:
        Path(a.out).write_text(table + "\n")


if __name__ == "__main__":
    main()
