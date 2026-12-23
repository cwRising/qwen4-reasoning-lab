#!/usr/bin/env python3
"""Put a run's headline numbers into README.md, between the results markers. The full table stays in RESULTS.md.

    python scripts/update_readme_results.py results/baseline-gpu
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from results_table import hardware_line, pct

START, END = "<!-- results:start -->", "<!-- results:end -->"
NAMES = {"gsm8k": "GSM8K", "math500": "MATH-500", "arc_challenge": "ARC-Challenge", "logiqa": "LogiQA"}


def block(run_dir: Path, readme_dir: Path) -> str:
    summary = json.loads((run_dir / "summary.json").read_text())
    env_path = run_dir / "environment.json"
    env = json.loads(env_path.read_text()) if env_path.exists() else None
    rel = run_dir.resolve().relative_to(readme_dir.resolve()).as_posix()
    lines = ["| Benchmark | Problems | Accuracy | 95% CI | Format OK | Hit token limit | Mean tokens |",
             "|:--|--:|--:|:-:|--:|--:|--:|"]
    for name, s in summary["sets"].items():
        if not s.get("n_problems"):
            continue
        lo, hi = s["ci95"]
        lines.append(f"| {NAMES.get(name, name)} | {s['n_problems']:,} | **{pct(s['accuracy'])}%** | "
                     f"{pct(lo)} - {pct(hi)} | {pct(s['format_rate'])}% | {pct(s['length_cutoff_rate'])}% | "
                     f"{s['mean_completion_tokens']:,.0f} |")
    a = summary["args"]
    started = (summary.get("provenance") or {}).get("started_utc", "")[:10]
    notes = [f"Base model, one sample per problem, temperature {a['temperature']}, top-p {a['top_p']}, "
             f"max {a['max_tokens']:,} completion tokens, reasoning effort `{a.get('reasoning_effort') or '-'}`"
             + (f", run {started}" if started else "") + "."]
    if env:
        notes.append(hardware_line(env))
    if a.get("limit"):
        notes.append(f"**Partial run:** first {a['limit']} problems of each benchmark.")
    notes.append(f"Every output with its score: [`{rel}/`]({rel}/) · full table: [`RESULTS.md`]({rel}/RESULTS.md)")
    figure = ""
    if (run_dir / "thinking_budget.png").exists():
        figure = (f'<img src="{rel}/thinking_budget.png" width="100%" alt="Accuracy (purple) and answers finished '
                  f'(orange) versus thinking budget, per benchmark">\n\n')
    return "\n".join(lines) + "\n\n" + figure + "  \n".join(notes)


def inject(readme: str, new_block: str) -> str:
    if readme.count(START) != 1 or readme.count(END) != 1 or readme.index(START) > readme.index(END):
        raise SystemExit(f"README needs exactly one {START} ... {END} pair, in that order")
    head, rest = readme.split(START, 1)
    _, tail = rest.split(END, 1)
    return f"{head}{START}\n{new_block.strip()}\n{END}{tail}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", help="directory written by scripts/evaluate.py (and gpu_baseline.sh)")
    ap.add_argument("--readme", default="README.md")
    a = ap.parse_args()
    readme = Path(a.readme)
    readme.write_text(inject(readme.read_text(), block(Path(a.run_dir), readme.parent)))
    print(f"updated {readme} from {a.run_dir}")


if __name__ == "__main__":
    main()
