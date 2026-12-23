#!/usr/bin/env python3
"""Render one evaluate.py run (its summary.json) as a markdown table for the README / results notes.

    python scripts/results_table.py results/baseline-api --out results/baseline-api/RESULTS.md
"""
import argparse
import json
from pathlib import Path


def pct(x):
    return f"{100 * x:.1f}"


def render(summary: dict, title: str = "") -> str:
    a, prov = summary["args"], summary.get("provenance", {})
    effort = a.get("reasoning_effort") or "-"
    extra = a.get("extra_body") or ""
    served = sorted({m for s in summary["sets"].values() for m in s.get("served_model_counts", {})})
    providers = sorted({p for s in summary["sets"].values() for p in s.get("provider_counts", {})})
    git = prov.get("git") or {}
    lines = []
    if title:
        lines += [f"### {title}", ""]
    lines += [
        f"Model `{a['model']}` via `{a['base_url']}`"
        + (f" (served model: {', '.join(f'`{m}`' for m in served)})" if served else "")
        + (f"; upstream provider(s): {', '.join(providers)}" if providers else "") + ".",
        f"Sampling: temperature {a['temperature']}, top-p {a['top_p']}, max {a['max_tokens']} completion tokens, "
        f"{a['n_samples']} sample(s) per problem, reasoning effort `{effort}`"
        + (f", extra body `{extra}`" if extra else "") + ".",
        f"Run {prov.get('started_utc', '?')} -> {prov.get('finished_utc', '?')} at commit "
        f"`{(git.get('commit') or '?')[:12]}`{' (uncommitted changes)' if git.get('dirty') else ''}.",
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
    lines += ["", "CI: 95% bootstrap interval over problems. Failed requests and truncated thinking are scored as wrong."]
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
    table = render(json.loads((Path(a.run_dir) / "summary.json").read_text()), a.title)
    print(table)
    if a.out:
        Path(a.out).write_text(table + "\n")


if __name__ == "__main__":
    main()
