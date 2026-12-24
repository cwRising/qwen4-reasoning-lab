#!/usr/bin/env python3
"""Draw the homepage figures from committed data, in a light and a dark version (needs matplotlib).

    python scripts/make_figures.py             # writes assets/figures/*.svg

answers     every answer in results/cpu-smoke and results/cpu-smoke-nothink: tokens written, right or wrong
resolution  smallest gain the test sets can show (qwen4lab.stats), pooled against each benchmark alone
method      the four steps of the experiment
"""
import argparse
import json
import math
from pathlib import Path

from figure_style import NAMES, THEMES, pyplot, save, title

from qwen4lab.stats import TEST_SETS, detectable_gain

ROOT = Path(__file__).resolve().parents[1]
MODES = (("thinking", "cpu-smoke"), ("direct", "cpu-smoke-nothink"))


def load(run: Path) -> dict[str, list[dict]]:
    return {s: [json.loads(line) for line in (run / f"samples_{s}.jsonl").open(encoding="utf-8")] for s in NAMES
            if (run / f"samples_{s}.jsonl").exists()}


def spread(xs: list[float], gaps: list[float]) -> list[int]:
    """Vertical slot of each mark, 0, 1, -1, 2, ...: the nearest slot to the middle where no earlier mark is closer than
    the larger gap of the two."""
    placed: list[tuple[float, float, int]] = []
    out = [0] * len(xs)
    for i in sorted(range(len(xs)), key=lambda i: xs[i]):
        slot = next(s for s in (0, 1, -1, 2, -2, 3, -3, 4, -4)
                    if s == -4 or all(s != t or abs(xs[i] - x) >= max(gaps[i], g) for x, g, t in placed))
        placed.append((xs[i], gaps[i], slot))
        out[i] = slot
    return out


def draw_answers(runs: dict[str, dict[str, list[dict]]], c: dict, path: Path, plt) -> None:
    sets = [s for s in NAMES if any(s in run for run in runs.values())]
    height = 1.55 + 0.84 * len(sets)
    fig, ax = plt.subplots(figsize=(9.2, height))
    fig.subplots_adjust(left=0.235, right=0.785, top=1 - 1.03 / height, bottom=0.56 / height)
    y, ticks = 0.0, []
    for s, name in ((s, NAMES[s]) for s in sets):
        ax.text(-0.394, y + 0.5, name, transform=ax.get_yaxis_transform(), color=c["text"], weight="bold", va="center")
        for mode, _ in MODES:
            recs = runs[mode].get(s, [])
            ticks.append((y, mode))
            ax.axhline(y, color=c["grid"], lw=1, zorder=0)
            if recs:
                xs = [math.log10(max(1, r["completion_tokens"])) for r in recs]
                gaps = [0.042 if r["correct"] else 0.086 for r in recs]   # a cross must not hide a dot
                for x, slot, r in zip(xs, spread(xs, gaps), recs):
                    style = dict(marker="o", s=52, color=c["blue"], edgecolors=c["bg"], linewidths=1) if r["correct"] \
                        else dict(marker="X", s=74, color=c["orange"], edgecolors=c["bg"], linewidths=1)
                    ax.scatter(10 ** x, y + slot * 0.17, zorder=3, clip_on=False, **style)
                right, tokens = sum(r["correct"] for r in recs), sum(r["completion_tokens"] for r in recs) / len(recs)
                ax.text(1.115, y, f"{right}/{len(recs)}", transform=ax.get_yaxis_transform(), color=c["text"], va="center", ha="right")
                ax.text(1.31, y, f"{tokens:,.0f}", transform=ax.get_yaxis_transform(), color=c["text"], va="center", ha="right")
            y += 1
        y += 0.55
    for x, label in ((1.115, "right"), (1.31, "mean tokens")):
        ax.text(x, -0.85, label, transform=ax.get_yaxis_transform(), color=c["muted"], va="center", ha="right", size=9.5)
    ax.set_xscale("log")
    ax.set_xlim(3, 10000)
    ax.set_ylim(y - 0.95, -0.6)
    ax.set_yticks([t for t, _ in ticks], [m for _, m in ticks], color=c["muted"])
    ax.set_xticks([10, 100, 1000, 10000], ["10", "100", "1,000", "10,000"], color=c["muted"])
    ax.set_xlabel("tokens the model wrote, log scale", color=c["muted"])
    ax.minorticks_off()
    ax.grid(axis="x", color=c["grid"], lw=0.8)
    ax.set_axisbelow(True)
    title(fig, c, "One mark per answer", "Qwen4-35B-A3B, 2-bit build on a 4-core CPU. A pipeline check, not the baseline.",
          top=1 - 0.27 / height, below=1 - 0.54 / height)
    ax.scatter([], [], marker="o", s=52, color=c["blue"], label="right")
    ax.scatter([], [], marker="X", s=74, color=c["orange"], label="wrong")
    fig.legend(loc="center right", bbox_to_anchor=(0.985, 1 - 0.21 / height), ncols=2, frameon=False, labelcolor=c["text"],
               handletextpad=0.1, columnspacing=1.0)
    save(fig, [ax], path)
    plt.close(fig)


def draw_resolution(c: dict, path: Path, plt) -> None:
    fig, ax = plt.subplots(figsize=(9.2, 3.9))
    fig.subplots_adjust(left=0.045, right=0.745, top=0.86, bottom=0.145)
    flips = [f / 1000 for f in range(20, 305, 5)]
    pooled = sum(TEST_SETS.values())
    for name, n in {**TEST_SETS, "All four": pooled}.items():
        ys = [100 * detectable_gain(n, f) for f in flips]
        main = n == pooled
        ax.plot([100 * f for f in flips], ys, color=c["blue"] if main else c["gray"], lw=2.6 if main else 1.5, zorder=3 if main else 2,
                solid_capstyle="round")
        nudge = {"GSM8K": -0.13, "ARC-Challenge": 0.13}.get(name, 0)
        for x, ha, label in ((30.5, "left", name), (39, "right", f"{n:,}")):
            ax.text(x, ys[-1] + nudge, label, color=c["text"] if main else c["muted"], weight="bold" if main else "normal",
                    va="center", ha=ha, size=10)
    ax.text(39, 7.62, "problems", color=c["muted"], va="center", ha="right", size=9.5)
    ax.set_xlim(2, 30)
    ax.set_ylim(0, 7.4)
    ax.set_xticks([5, 10, 15, 20, 25, 30], [f"{x}%" for x in (5, 10, 15, 20, 25, 30)], color=c["muted"])
    ax.set_yticks([0, 2, 4, 6], ["0", "2", "4", "6"], color=c["muted"])
    ax.set_xlabel("problems whose verdict flips between the two models", color=c["muted"])
    ax.grid(axis="y", color=c["grid"], lw=0.8)
    title(fig, c, "Smallest gain found with 80% power, in points of accuracy", top=0.935)
    save(fig, [ax], path)
    plt.close(fig)


STEPS = (   # x, y, width, height, number, title, lines
    (0, 0, 196, 208, 1, "Clean", ["Official training splits,", "without the problems", "that overlap a test set.", "",
                                  "9,000 to train on,", "1,000 to validate on"]),
    (238, 0, 196, 208, 2, "Sample", ["The untouched model", "answers every problem", "4 times.", "",
                                     "A program checks each", "answer"]),
    (476, 0, 206, 96, 3, "SFT", ["Learn from the answers", "that were right"]),
    (476, 112, 206, 96, 3, "Async GRPO", ["1 for right, 0 for wrong,", "8 answers per problem"]),
    (724, 0, 196, 208, 4, "Compare", ["Pick the checkpoint on", "validation.", "",
                                      "3,642 test problems,", "each compared with the", "untouched model"]))
ARROWS = ((196, 104, 238, 104), (434, 48, 476, 48), (434, 160, 476, 160), (682, 48, 724, 48), (682, 160, 724, 160))


def draw_method(c: dict, path: Path, plt) -> None:
    from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch
    fig = plt.figure(figsize=(9.2, 2.12))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(-2, 922)
    ax.set_ylim(210, -2)
    ax.set_xticks([])
    ax.set_yticks([])
    for x, y, w, h, number, name, lines in STEPS:
        ax.add_patch(FancyBboxPatch((x + 8, y + 8), w - 16, h - 16, boxstyle="round,pad=8,rounding_size=10", fc=c["box"],
                                    ec=c["edge"], lw=1))
        ax.add_patch(Circle((x + 26, y + 28), 12, fc=c["badge"], ec="none"))
        ax.text(x + 26, y + 28.5, str(number), color="#ffffff", weight="bold", size=10, ha="center", va="center_baseline")
        ax.text(x + 47, y + 28.5, name, color=c["text"], weight="bold", size=12.5, va="center_baseline")
        for i, line in enumerate(lines):
            ax.text(x + 16, y + 57 + 21.5 * i, line, color=c["muted"], size=10.8, va="center_baseline")
    for x0, y0, x1, y1 in ARROWS:
        ax.add_patch(FancyArrowPatch((x0 + 7, y0), (x1 - 6, y1), arrowstyle="-|>,head_length=5,head_width=3.4", color=c["gray"], lw=1.6,
                                     shrinkA=0, shrinkB=0))
    save(fig, [ax], path)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=ROOT / "results")
    ap.add_argument("--out", type=Path, default=ROOT / "assets" / "figures")
    a = ap.parse_args()
    plt = pyplot()
    runs = {mode: load(a.results / d) for mode, d in MODES}
    for theme, c in THEMES.items():
        if any(runs.values()):
            draw_answers(runs, c, a.out / f"answers-{theme}.svg", plt)
        draw_resolution(c, a.out / f"resolution-{theme}.svg", plt)
        draw_method(c, a.out / f"method-{theme}.svg", plt)
    print("written:", *sorted(p.name for p in a.out.glob("*.svg")))


if __name__ == "__main__":
    main()
