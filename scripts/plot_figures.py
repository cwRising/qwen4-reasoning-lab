#!/usr/bin/env python3
"""Figures of a finished run.

  budget    from the two baseline runs, one panel per benchmark: the share of problems answered correctly within x tokens,
            thinking and direct. Where a curve ends is that mode's accuracy; how far right it runs is its price.
            Written next to the first run as accuracy_by_tokens-light.svg and -dark.svg.
  training  from the trainer's own logs, one panel per run: right answers (mean correctness reward, purple, left axis) and
            answer length (orange, right axis) at each update, the pair of curves RL papers on reasoning report.
            Written as <out>-light.svg and <out>-dark.svg.

    python scripts/plot_figures.py budget results/baseline-gpu --nothink results/baseline-gpu-nothink
    python scripts/plot_figures.py training outputs/grpo/trainer_state.json --labels GRPO --out results/grpo/training_curves

Every point comes from a file the pipeline wrote. Nothing is smoothed beyond averaging the updates inside each --bin window.
"""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from figure_style import NAMES, THEMES, pyplot, save, title

ACC_KEYS = ("rewards/correctness_reward/mean", "rewards/correctness_reward", "train/rewards/correctness_reward/mean")
LEN_KEYS = ("completions/mean_length", "completion_length", "train/completions/mean_length")


def accuracy_by_tokens(recs: list[dict]) -> tuple[list[int], list[float]]:
    """Token counts of the correct answers in order, and the share of all answers (%) right by then: exact, no grid."""
    tokens = sorted(max(1, r.get("completion_tokens") or 0) for r in recs if r["correct"])
    return tokens, [100 * (i + 1) / len(recs) for i in range(len(tokens))]


def training_series(state_path: Path, bin_steps: int = 5):
    """Update numbers, right answers (%) and mean answer length (tokens), averaged over bins of `bin_steps` updates."""
    history = json.loads(Path(state_path).read_text())["log_history"]
    bins: dict[int, list[tuple[float, float]]] = defaultdict(list)
    for h in history:
        acc = next((h[k] for k in ACC_KEYS if k in h), None)
        length = next((h[k] for k in LEN_KEYS if k in h), None)
        if "step" in h and acc is not None and length is not None:
            bins[math.ceil(h["step"] / bin_steps) * bin_steps].append((float(acc), float(length)))
    if not bins:
        raise SystemExit(f"{state_path}: no logged step has both a correctness reward ({ACC_KEYS[0]}) "
                         f"and a completion length ({LEN_KEYS[0]})")
    xs = sorted(bins)
    acc = [100 * float(np.mean([a for a, _ in bins[x]])) for x in xs]
    length = [float(np.mean([n for _, n in bins[x]])) for x in xs]
    return xs, acc, length


def budget_figure(run_dir: Path, nothink_dir: Path | None = None) -> list[Path]:
    args = json.loads((run_dir / "summary.json").read_text())["args"]
    modes = [("thinking", "blue", run_dir)] + ([("direct", "orange", nothink_dir)] if nothink_dir else [])
    runs = {}
    for mode, colour, d in modes:
        for name in NAMES:
            path = d / f"samples_{name}.jsonl"
            if path.exists():
                recs = [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]
                runs.setdefault(name, []).append((mode, colour, recs))
    if not runs:
        raise SystemExit(f"{run_dir}: no samples_*.jsonl to plot")
    plt, written = pyplot(), []
    for theme, c in THEMES.items():
        fig, axes = plt.subplots(1, len(runs), figsize=(9.2, 3.7), sharey=True, squeeze=False)
        fig.subplots_adjust(left=0.055, right=0.985, top=0.665, bottom=0.15, wspace=0.09)
        for ax, (name, curves) in zip(axes[0], runs.items()):
            for i, (mode, colour, recs) in enumerate(curves):
                xs, ys = accuracy_by_tokens(recs)
                if xs:   # the curve stays flat from the longest right answer to the token limit
                    ax.step([xs[0], *xs, args["max_tokens"]], [0, *ys, ys[-1]], where="post", color=c[colour], lw=2,
                            zorder=3 - i, label=mode if ax is axes[0][0] else None)
            ax.text(0, 1.17, NAMES[name], transform=ax.transAxes, color=c["text"], weight="bold", size=11)
            ax.text(0, 1.065, ", ".join(f"{mode} {100 * sum(r['correct'] for r in recs) / len(recs):.1f}%" for mode, _, recs in curves),
                    transform=ax.transAxes, color=c["muted"], size=9.6)
            ax.set_xscale("log")
            ax.set_xlim(8, args["max_tokens"])
            ax.set_ylim(0, 101)
            ax.minorticks_off()
            ax.set_xticks([10, 100, 1000, 10000], ["10", "100", "1K", "10K"], color=c["muted"])
            ax.set_yticks([0, 50, 100], ["0", "50%", "100%"], color=c["muted"])
            ax.grid(color=c["grid"], lw=0.8)
            ax.set_axisbelow(True)
        fig.text(0.52, 0.02, "tokens written, log scale", color=c["muted"], ha="center")
        title(fig, c, "Problems answered correctly within a token budget",
              f"{args['model']}: where a curve ends is the accuracy, how far right it runs is what it costs.", 0.93, 0.865)
        fig.legend(loc="center right", bbox_to_anchor=(0.995, 0.945), ncols=2, frameon=False, labelcolor=c["text"])
        written.append(run_dir / f"accuracy_by_tokens-{theme}.svg")
        save(fig, axes[0], written[-1])
        plt.close(fig)
    return written


def training_figure(states: list[Path], labels: list[str], out: Path, bin_steps: int, heading: str) -> list[Path]:
    from matplotlib.ticker import MaxNLocator
    runs = [training_series(path, bin_steps) for path in states]
    names = [*labels, *(path.parent.name for path in states[len(labels):])]
    longest = 1.2 * max(max(length) for *_, length in runs)
    plt, written = pyplot(), []
    for theme, c in THEMES.items():
        fig, axes = plt.subplots(1, len(runs), figsize=(9.2, 3.5), sharey=True, squeeze=False)
        fig.subplots_adjust(left=0.085, right=0.915, top=0.72, bottom=0.165, wspace=0.09)
        lengths = [ax.twinx() for ax in axes[0]]
        for ax, right, name, (xs, acc, length) in zip(axes[0], lengths, names, runs):
            right.plot(xs, length, color=c["orange"], marker="s", ms=4.5, lw=2, label="answer length")
            ax.plot(xs, acc, color=c["purple"], marker="o", ms=5, lw=2, label="right answers")
            ax.set_zorder(2)                      # purple stays in front of orange
            ax.patch.set_visible(False)
            ax.set_title(name, loc="left", color=c["text"], weight="bold", size=11, pad=10)
            ax.set_xlim(0, xs[-1] * 1.04)
            ax.set_ylim(0, 101)
            right.set_ylim(0, longest)
            ax.xaxis.set_major_locator(MaxNLocator(5, integer=True))
            right.yaxis.set_major_locator(MaxNLocator(4, integer=True))
            ax.set_yticks([0, 25, 50, 75, 100], ["0", "25%", "50%", "75%", "100%"])
            ax.tick_params(axis="x", colors=c["muted"])
            ax.tick_params(axis="y", colors=c["purple_text"])
            right.tick_params(axis="y", colors=c["orange_text"], labelright=right is lengths[-1])
            right.grid(axis="x", color=c["grid"], lw=0.8)          # both grids behind both curves
            right.set_axisbelow(True)
            for percent in (0, 25, 50, 75, 100):
                right.axhline(percent / 101 * longest, color=c["grid"], lw=0.8, zorder=0)
        fig.text(0.5, 0.02, "training update", color=c["muted"], ha="center")
        fig.text(0.012, 0.44, "right answers", rotation=90, va="center", color=c["purple_text"], weight="bold")
        fig.text(0.988, 0.44, "tokens per answer", rotation=270, va="center", ha="right", color=c["orange_text"], weight="bold")
        title(fig, c, heading, top=0.92)
        handles = [axes[0][0].lines[0], lengths[0].lines[0]]
        fig.legend(handles, [h.get_label() for h in handles], loc="center right", bbox_to_anchor=(0.995, 0.935), ncols=2,
                   frameon=False, labelcolor=c["text"])
        written.append(out.with_name(f"{out.name}-{theme}.svg"))
        save(fig, [*axes[0], *lengths], written[-1])
        plt.close(fig)
    return written


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="kind", required=True)
    b = sub.add_parser("budget", help="accuracy against tokens for a run, and for the same run with thinking off")
    b.add_argument("run_dir")
    b.add_argument("--nothink", default="")
    t = sub.add_parser("training", help="right answers and answer length at each update")
    t.add_argument("states", nargs="+", help="trainer_state.json files")
    t.add_argument("--labels", nargs="*", default=[])
    t.add_argument("--bin", type=int, default=5, help="average this many updates per point")
    t.add_argument("--title", default="Right answers and answer length during training")
    t.add_argument("--out", required=True, help="file name without -light.svg / -dark.svg")
    a = ap.parse_args()
    if a.kind == "budget":
        paths = budget_figure(Path(a.run_dir), Path(a.nothink) if a.nothink else None)
    else:
        if a.bin < 1:
            ap.error("--bin must be a positive int")
        paths = training_figure([Path(s) for s in a.states], a.labels, Path(a.out), a.bin, a.title)
    print("wrote", *paths)


if __name__ == "__main__":
    main()
