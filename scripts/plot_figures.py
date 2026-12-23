#!/usr/bin/env python3
"""Figures in one house style: accuracy in purple (left axis), response length in orange (right axis).

  budget    from one evaluate.py run (e.g. results/baseline-gpu), one panel per benchmark: the accuracy the
            model would reach if every answer were cut off at a thinking budget of x tokens, and the share of
            answers that finish within x. Written next to the run as thinking_budget.png.
  training  from TRL trainer_state.json files, one panel per run: training accuracy (mean correctness reward)
            and mean response length per step, the curves RL papers on reasoning report.

    python scripts/plot_figures.py budget results/baseline-gpu
    python scripts/plot_figures.py training outputs/grpo/trainer_state.json --labels GRPO --out results/grpo/training_curves.png

Every point comes from a file the pipeline wrote; nothing is interpolated or smoothed beyond averaging the logged
steps inside each --bin window.
"""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

PURPLE, ORANGE = "#46168f", "#f7931e"
NAMES = {"gsm8k": "GSM8K", "math500": "MATH-500", "arc_challenge": "ARC-Challenge", "logiqa": "LogiQA"}
ACC_KEYS = ("rewards/correctness_reward/mean", "rewards/correctness_reward", "train/rewards/correctness_reward/mean")
LEN_KEYS = ("completions/mean_length", "completion_length", "train/completions/mean_length")


# ---------------------------------------------------------------- data
def budget_series(recs: list[dict], max_tokens: int, points: int = 33):
    """x (K tokens), accuracy (%) if answers were capped at x, answers finished within x (%)."""
    xs = np.linspace(0, max_tokens, points)
    toks = np.array([r.get("completion_tokens") or 0 for r in recs])
    correct = np.array([bool(r.get("correct")) for r in recs])
    finished = np.array([r.get("finish_reason") == "stop" for r in recs])
    acc = [100 * float(np.mean(correct & (toks <= x))) for x in xs]
    fin = [100 * float(np.mean(finished & (toks <= x))) for x in xs]
    return xs / 1000, acc, fin


def training_series(state_path: Path, bin_steps: int = 5):
    """steps, training accuracy (%), mean response length (K), averaged over bins of `bin_steps` logged steps."""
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
    length = [float(np.mean([n for _, n in bins[x]])) / 1000 for x in xs]
    return xs, acc, length


# ---------------------------------------------------------------- drawing
def draw(panels, xlabel: str, left_label: str, right_label: str, legend: tuple[str, str], out: Path, note: str = "",
         same_scale: tuple[float, float] | None = None):
    """panels: list of (title, x, purple_y, orange_y). same_scale puts both axes on one range, so two percentages
    can be compared by eye instead of each curve filling its own axis."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cols = min(4, len(panels))
    rows = math.ceil(len(panels) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(4.4 * cols + 1.2, 3.9 * rows + 1.0), squeeze=False)
    handles = None
    for ax, (title, x, y_left, y_right) in zip(axes.flat, panels):
        ax2 = ax.twinx()
        h1, = ax.plot(x, y_left, color=PURPLE, marker="o", markersize=4, linewidth=2)
        h2, = ax2.plot(x, y_right, color=ORANGE, marker="s", markersize=4, linewidth=2)
        handles = (h1, h2)
        if same_scale:
            ax.set_ylim(*same_scale)
            ax2.set_ylim(*same_scale)
        ax.set_title(title, fontsize=14, fontweight="bold")
        ax.grid(True, linestyle="--", alpha=0.55)
        ax.tick_params(axis="y", colors=PURPLE, labelsize=10)
        ax2.tick_params(axis="y", colors=ORANGE, labelsize=10)
        ax.tick_params(axis="x", labelsize=10)
        ax.set_xlabel(xlabel, fontsize=10)
    for ax in list(axes.flat)[len(panels):]:
        ax.set_visible(False)
    fig.text(0.008, 0.55, left_label, rotation=90, va="center", color=PURPLE, fontsize=15, fontweight="bold")
    fig.text(0.992, 0.55, right_label, rotation=90, va="center", ha="right", color=ORANGE, fontsize=15,
             fontweight="bold")
    fig.legend(handles, legend, loc="lower center", ncol=2, frameon=True, fontsize=11)
    if note:
        fig.text(0.5, 0.995, note, ha="center", va="top", fontsize=9, color="#555555")
    fig.tight_layout(rect=(0.03, 0.08, 0.97, 0.96 if note else 1.0))
    out.parent.mkdir(parents=True, exist_ok=True)
    # No date in SVG metadata: the same data must produce the same file, byte for byte.
    fig.savefig(out, dpi=150, metadata={"Date": None} if out.suffix == ".svg" else None)
    plt.close(fig)
    return out


def budget_figure(run_dir: Path, out: Path | None = None) -> Path:
    summary = json.loads((run_dir / "summary.json").read_text())
    max_tokens = int(summary["args"]["max_tokens"])
    panels = []
    for name in summary["sets"]:
        path = run_dir / f"samples_{name}.jsonl"
        if not path.exists():
            continue
        recs = [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]
        if recs:
            x, acc, fin = budget_series(recs, max_tokens)
            panels.append((NAMES.get(name, name), x, acc, fin))
    if not panels:
        raise SystemExit(f"{run_dir}: no samples_*.jsonl to plot")
    note = f"{summary['args']['model']} · each answer cut off at the budget on the x axis · max {max_tokens:,} tokens"
    return draw(panels, "Thinking budget (K tokens)", "Accuracy (%)", "Finished within budget (%)",
                ("Accuracy", "Finished within budget"), out or run_dir / "thinking_budget.png", note, (0, 102))


def training_figure(states: list[Path], labels: list[str], out: Path, bin_steps: int) -> Path:
    panels = []
    for i, path in enumerate(states):
        x, acc, length = training_series(path, bin_steps)
        panels.append((labels[i] if i < len(labels) else path.parent.name, x, acc, length))
    return draw(panels, "Training step", "Training accuracy (%)", "Response Length (K)",
                ("Accuracy", "Response Length"), out, f"mean over every {bin_steps} logged steps")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="kind", required=True)
    b = sub.add_parser("budget", help="accuracy vs thinking budget for one evaluate.py run")
    b.add_argument("run_dir")
    b.add_argument("--out", default="")
    t = sub.add_parser("training", help="training accuracy and response length per step")
    t.add_argument("states", nargs="+", help="trainer_state.json files")
    t.add_argument("--labels", nargs="*", default=[])
    t.add_argument("--bin", type=int, default=5, help="average this many logged steps per point")
    t.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.kind == "budget":
        path = budget_figure(Path(a.run_dir), Path(a.out) if a.out else None)
    else:
        if a.bin < 1:
            ap.error("--bin must be a positive int")
        path = training_figure([Path(s) for s in a.states], a.labels, Path(a.out), a.bin)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
