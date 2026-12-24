#!/usr/bin/env python3
"""Write the SYNTHETIC demo training-curves figure shown in the README.

    python scripts/make_demo_figure.py            # -> assets/demo_training_curves.svg

No training run has happened yet, so there are no real curves to show. This figure exists to
fix the format in advance — eight panels (four benchmarks x the SFT and GRPO arms), training
accuracy in purple on the left axis, mean response length in orange on the right, the layout
RL-reasoning papers report — using invented, seeded data. It is labelled synthetic in the
image itself and in the README caption, and it will be replaced by
`scripts/plot_figures.py training ...` output from real trainer_state.json files at Gate 3.
Nothing in it is a measurement and no number in it may be quoted as a result.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np

PURPLE, ORANGE = "#46168f", "#f7931e"

# (benchmark, SFT accuracy start/end %, GRPO accuracy start/end %, length start/end in K tokens)
# Starts are calibrated to published third-party scores for this model (GSM8K ~91, ARC-Challenge
# ~95, MATH-500 ~76) so the shape is realistic; every value is still invented demo data.
PLAN = [
    ("GSM8K", (90.8, 94.6), (90.8, 95.6), (1.4, 3.1)),
    ("MATH-500", (75.8, 84.2), (75.8, 87.6), (3.2, 6.8)),
    ("ARC-Challenge", (94.9, 95.8), (94.9, 96.3), (0.6, 1.5)),
    ("LogiQA", (57.0, 64.5), (57.0, 67.0), (1.0, 2.6)),
]
STEPS = np.arange(0, 151, 5)


def draw(panels, xlabel: str, left_label: str, right_label: str, legend: tuple[str, str], out: Path, note: str = ""):
    """panels: list of (title, x, purple_y, orange_y)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cols = min(4, len(panels))
    rows = math.ceil(len(panels) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(4.4 * cols + 1.2, 3.9 * rows + 1.0), squeeze=False)
    handles = None
    for ax, (name, x, y_left, y_right) in zip(axes.flat, panels):
        ax2 = ax.twinx()
        h1, = ax.plot(x, y_left, color=PURPLE, marker="o", markersize=4, linewidth=2)
        h2, = ax2.plot(x, y_right, color=ORANGE, marker="s", markersize=4, linewidth=2)
        handles = (h1, h2)
        ax.set_title(name, fontsize=14, fontweight="bold")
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


def synthetic_series(start: float, end: float, rng: np.random.Generator,
                     noise: float, steps=STEPS) -> list:
    """A seeded logistic rise from `start` to `end` with noise: plausible shape, invented values."""
    x = steps / max(steps[-1], 1)
    curve = start + (end - start) / (1 + np.exp(-9 * (x - 0.32)))
    curve = curve + rng.normal(0, noise, size=len(steps))
    return [float(v) for v in curve]


def demo_panels(seed: int = 20261224) -> list:
    """Eight panels: the four benchmarks under the SFT arm (top row) and the GRPO arm (bottom)."""
    rng = np.random.default_rng(seed)
    panels = []
    for arm_index, arm in enumerate(("SFT", "GRPO")):
        for name, sft_acc, grpo_acc, (len_start, len_end) in PLAN:
            acc_start, acc_end = (sft_acc, grpo_acc)[arm_index]
            acc = [min(100.0, max(0.0, v)) for v in synthetic_series(
                acc_start, acc_end, rng, 0.10 * abs(acc_end - acc_start) + 0.12)]
            length = [max(0.05, v) for v in synthetic_series(
                len_start, len_end * (1.0 + 0.15 * arm_index), rng, 0.035 * len_end)]
            panels.append((f"{name} · {arm}", [int(s) for s in STEPS], acc, length))
    return panels


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="assets/demo_training_curves.svg")
    ap.add_argument("--seed", type=int, default=20261224)
    a = ap.parse_args(argv)
    import matplotlib
    matplotlib.rcParams["svg.hashsalt"] = "qwen4lab-demo-figure"   # reproducible SVG ids
    out = draw(demo_panels(a.seed), "Training step", "Accuracy (%)", "Response Length (K)",
               ("Accuracy", "Response Length"), Path(a.out),
               note="SYNTHETIC DEMO DATA - format illustration only, not training results")
    print(f"wrote {out} (synthetic demo data, not training results)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
