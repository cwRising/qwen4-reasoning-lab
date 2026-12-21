#!/usr/bin/env python3
"""Paired base-vs-tuned comparison with bootstrap CI and exact McNemar test -> markdown table."""
import argparse
import json
from pathlib import Path

from qwen4lab.evaluation import paired_compare


def load(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="dir written by evaluate.py for the base model")
    ap.add_argument("--tuned", required=True)
    ap.add_argument("--sets", nargs="+", default=["gsm8k", "math500", "arc_challenge", "logiqa"])
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    lines = ["| benchmark | n | base | tuned | diff (pts) | 95% CI (pts) | McNemar p |",
             "|---|---|---|---|---|---|---|"]
    for s in a.sets:
        bp, tp = Path(a.base) / f"samples_{s}.jsonl", Path(a.tuned) / f"samples_{s}.jsonl"
        if not (bp.exists() and tp.exists()):
            lines.append(f"| {s} | - | missing | missing | - | - | - |")
            continue
        r = paired_compare(load(bp), load(tp))
        lo, hi = r["diff_ci95"]
        lines.append(f"| {s} | {r['n_problems']} | {100*r['base_accuracy']:.1f} | {100*r['tuned_accuracy']:.1f} | "
                     f"{100*r['diff']:+.1f} | [{100*lo:+.1f}, {100*hi:+.1f}] | {r['mcnemar_p']:.3f} |")
    table = "\n".join(lines)
    print(table)
    if a.out:
        Path(a.out).write_text(table + "\n")


if __name__ == "__main__":
    main()
