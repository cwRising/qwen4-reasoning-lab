#!/usr/bin/env python3
"""Paired base-vs-tuned comparison -> markdown table.

Primary result: all problems pooled. Then one row per benchmark, with p-values Holm-adjusted over the benchmarks, so
looking at four of them does not quadruple the chance of a lucky "improvement" (docs/statistics.md)."""
import argparse
import json
from pathlib import Path

from qwen4lab.evaluation import paired_compare
from qwen4lab.rft import within_caps
from qwen4lab.stats import holm

SETS = ["gsm8k", "math500", "arc_challenge", "logiqa"]


def load(p):
    return [json.loads(line) for line in open(p, encoding="utf-8")]


def row(name, r, p_text):
    lo, hi = r["diff_ci95"]
    return (f"| {name} | {r['n_problems']} | {100*r['base_accuracy']:.1f} | {100*r['tuned_accuracy']:.1f} | "
            f"{100*r['diff']:+.1f} | [{100*lo:+.1f}, {100*hi:+.1f}] | {p_text} |")


def compare(base: Path, tuned: Path, sets=SETS, caps: dict | None = None) -> str:
    results, pooled = {}, ([], [])
    for s in sets:
        files = [d / f"samples_{s}.jsonl" for d in (base, tuned)]
        if all(f.exists() for f in files):
            runs = [within_caps(load(f), caps) if caps else load(f) for f in files]
            results[s] = paired_compare(*runs)
            for side, run in zip(pooled, runs):
                side += run
    adjusted = dict(zip(results, holm([r["p"] for r in results.values()])))
    lines = ["| benchmark | n | base | tuned | diff (pts) | 95% CI (pts) | p |", "|---|---|---|---|---|---|---|"]
    if results:
        r = paired_compare(*pooled)
        lines.append(row("**all (primary)**", r, f"{r['p']:.3f}"))
    for s in sets:
        lines.append(row(s, results[s], f"{adjusted[s]:.3f} (Holm)") if s in results
                     else f"| {s} | - | missing | missing | - | - | - |")
    if results:
        lines += ["", f"Test: {r['test']}, paired by problem; CI: bootstrap over problems."]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="dir written by evaluate.py for the base model")
    ap.add_argument("--tuned", required=True)
    ap.add_argument("--sets", nargs="+", default=SETS)
    ap.add_argument("--caps", default="", help="answer_caps.json of sample_rft.py --shorten: the primary result then counts right "
                                               "answers within these lengths, and plain accuracy follows")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    table = compare(Path(a.base), Path(a.tuned), a.sets)
    if a.caps:
        caps = json.loads(Path(a.caps).read_text())
        table = (f"### Right within the length limits {caps}\n\n{compare(Path(a.base), Path(a.tuned), a.sets, caps)}\n\n"
                 f"### Right at any length\n\n{table}")
    print(table)
    if a.out:
        Path(a.out).write_text(table + "\n")


if __name__ == "__main__":
    main()
