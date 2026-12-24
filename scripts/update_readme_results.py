#!/usr/bin/env python3
"""Put a finished baseline on the homepage: its table and figure between the results markers, one line of status between the
status markers. Everything else in README.md stays true before and after, so nobody has to edit it by hand.

    python scripts/update_readme_results.py results/baseline-gpu --nothink results/baseline-gpu-nothink
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from compare_results import load
from figure_style import NAMES, picture
from results_table import hardware_line, pct, top_k

from qwen4lab.evaluation import paired_compare

START, END = "<!-- results:start -->", "<!-- results:end -->"
STATUS = ("<!-- status:start -->", "<!-- status:end -->")


def read(run_dir: Path) -> dict:
    return json.loads((run_dir / "summary.json").read_text())


def one_mode_table(sets: dict) -> list[str]:
    lines = ["| Benchmark | Problems | Accuracy | 95% CI | Format OK | Hit token limit | Mean tokens |",
             "|:--|--:|--:|:-:|--:|--:|--:|"]
    for name, s in sets.items():
        lo, hi = s["ci95"]
        lines.append(f"| {NAMES.get(name, name)} | {s['n_problems']:,} | **{pct(s['accuracy'])}%** | "
                     f"{pct(lo)} - {pct(hi)} | {pct(s['format_rate'])}% | {pct(s['length_cutoff_rate'])}% | "
                     f"{s['mean_completion_tokens']:,.0f} |")
    return lines


def two_mode_table(sets: dict, off: dict) -> list[str]:
    lines = ["| Benchmark | Problems | Thinking | 95% CI | Tokens | Direct | 95% CI | Tokens |",
             "|:--|--:|--:|:-:|--:|--:|:-:|--:|"]
    for name, s in sets.items():
        cells = [f"**{pct(m['accuracy'])}%** | {pct(m['ci95'][0])} - {pct(m['ci95'][1])} | {m['mean_completion_tokens']:,.0f}"
                 for m in (s, off[name])]
        lines.append(f"| {NAMES.get(name, name)} | {s['n_problems']:,} | {' | '.join(cells)} |")
    return lines


def thinking_gain(run_dir: Path, nothink_dir: Path, names) -> str:
    base, tuned = ([r for n in names for r in load(d / f"samples_{n}.jsonl")] for d in (nothink_dir, run_dir))
    r = paired_compare(base, tuned)
    lo, hi = r["diff_ci95"]
    p = "< 0.001" if r["p"] < 0.001 else f"= {r['p']:.3f}"
    return (f"**What thinking buys:** {100 * r['diff']:+.1f} points over all {r['n_problems']:,} problems "
            f"(95% CI {100 * lo:+.1f} to {100 * hi:+.1f}, {r['test']} p {p}).")


def block(run_dir: Path, readme_dir: Path, nothink_dir: Path | None = None) -> str:
    summary = read(run_dir)
    sets = {n: s for n, s in summary["sets"].items() if s.get("n_problems")}
    env_path = run_dir / "environment.json"
    env = json.loads(env_path.read_text()) if env_path.exists() else None
    rel = run_dir.resolve().relative_to(readme_dir.resolve()).as_posix()
    a = summary["args"]
    started = (summary.get("provenance") or {}).get("started_utc", "")[:10]
    sampling = f"temperature {a['temperature']}, top-p {a['top_p']}{top_k(a)}"
    links = f"[`{rel}/`]({rel}/) · full table: [`RESULTS.md`]({rel}/RESULTS.md)"
    notes = []
    if nothink_dir:
        off_summary = read(nothink_dir)
        o, off_rel = off_summary["args"], nothink_dir.resolve().relative_to(readme_dir.resolve()).as_posix()
        lines = two_mode_table(sets, off_summary["sets"])
        notes.append(thinking_gain(run_dir, nothink_dir, sets))
        notes.append(f"Base model, one sample per problem, max {a['max_tokens']:,} completion tokens"
                     + (f", run {started}" if started else "") + f". Thinking: reasoning effort `{a.get('reasoning_effort')}`, "
                     f"{sampling}. Direct: effort `{o.get('reasoning_effort')}`, temperature {o['temperature']}, top-p {o['top_p']}{top_k(o)}.")
        links += f" · direct: [`{off_rel}/`]({off_rel}/)"
    else:
        lines = one_mode_table(sets)
        notes.append(f"Base model, one sample per problem, {sampling}, max {a['max_tokens']:,} completion tokens, "
                     f"reasoning effort `{a.get('reasoning_effort') or '-'}`" + (f", run {started}" if started else "") + ".")
    if env:
        notes.append(hardware_line(env))
    if a.get("limit"):
        notes.append(f"**Partial run:** first {a['limit']} problems of each benchmark.")
    notes.append(f"Every output with its score: {links}")
    figure = ""
    if (run_dir / "accuracy_by_tokens-light.svg").exists():
        figure = picture(f"{rel}/accuracy_by_tokens", "Share of problems answered correctly within a token budget, "
                                                      "per benchmark, thinking and direct") + "\n\n"
    if (readme_dir / "results/cpu-smoke/README.md").exists():
        notes.append("The first run of this pipeline on the real model used a 2-bit build on a CPU: [`results/cpu-smoke/`](results/cpu-smoke/)")
    return f"### Baseline on {scope(summary)}\n\n" + "\n".join(lines) + "\n\n" + figure + "\n\n".join(notes)


def scope(summary: dict) -> str:
    limit = summary["args"].get("limit")
    n = sum(s["n_problems"] for s in summary["sets"].values() if s.get("n_problems"))
    return f"the first {limit} problems of each benchmark" if limit else f"all {n:,} problems"


def status(run_dir: Path, both_modes: bool) -> str:
    summary, env_path = read(run_dir), run_dir / "environment.json"
    env = json.loads(env_path.read_text()) if env_path.exists() else {}
    gpus, n = env.get("gpus") or [], env.get("tensor_parallel") or 1
    started = (summary.get("provenance") or {}).get("started_utc", "")[:10]
    return ("> [!NOTE]\n> **Status.** The untouched model is scored on " + scope(summary) + (", thinking and direct" if both_modes else "")
            + (f", on {({1: 'one', 2: 'two', 4: 'four', 8: 'eight'}).get(n, n)} {gpus[0]['name']}" if gpus else "") + (f" ({started})" if started else "")
            + ". Qwen4 has not been trained yet.")


def inject(readme: str, new_block: str, markers: tuple[str, str] = (START, END)) -> str:
    start, end = markers
    if readme.count(start) != 1 or readme.count(end) != 1 or readme.index(start) > readme.index(end):
        raise SystemExit(f"README needs exactly one {start} ... {end} pair, in that order")
    head, rest = readme.split(start, 1)
    _, tail = rest.split(end, 1)
    return f"{head}{start}\n{new_block.strip()}\n{end}{tail}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", help="directory written by scripts/evaluate.py (and gpu_baseline.sh)")
    ap.add_argument("--nothink", default="", help="the same benchmarks with thinking switched off")
    ap.add_argument("--readme", default="README.md")
    a = ap.parse_args()
    readme = Path(a.readme)
    text = inject(readme.read_text(), block(Path(a.run_dir), readme.parent, Path(a.nothink) if a.nothink else None))
    if STATUS[0] in text:
        text = inject(text, status(Path(a.run_dir), bool(a.nothink)), STATUS)
    readme.write_text(text)
    print(f"updated {readme} from {a.run_dir}")


if __name__ == "__main__":
    main()
