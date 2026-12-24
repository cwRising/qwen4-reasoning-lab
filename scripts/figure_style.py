"""One look for every figure on the homepage, in a light and a dark version that match GitHub's two themes."""
from __future__ import annotations

from pathlib import Path

# GitHub's own text colours; blue and orange are checked for contrast and colour-vision deficiency on each background.
THEMES = {
    "light": {"text": "#1f2328", "muted": "#59636e", "grid": "#e3e7eb", "gray": "#9aa4af", "blue": "#257de0",
              "orange": "#f47230", "bg": "#ffffff", "box": "#f6f8fa", "edge": "#d1d9e0", "badge": "#0969da",
              "purple": "#8250df", "purple_text": "#6639ba", "orange_text": "#bc4c00"},
    "dark": {"text": "#f0f6fc", "muted": "#9198a1", "grid": "#2b323b", "gray": "#6b7580", "blue": "#338ced",
             "orange": "#e76624", "bg": "#0d1117", "box": "#151b23", "edge": "#3d444d", "badge": "#1f6feb",
             "purple": "#a371f7", "purple_text": "#a371f7", "orange_text": "#f0883e"}}
NAMES = {"gsm8k": "GSM8K", "math500": "MATH-500", "arc_challenge": "ARC-Challenge", "logiqa": "LogiQA"}


def pyplot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    installed = {f.name for f in matplotlib.font_manager.fontManager.ttflist}
    plt.rcParams.update({"font.family": next(f for f in ("Inter", "Liberation Sans", "DejaVu Sans") if f in installed),
                         "font.size": 10.5, "svg.hashsalt": "qwen4lab"})
    return plt


def title(fig, c: dict, text: str, subtitle: str = "", top: float = 0.945, below: float = 0.89) -> None:
    fig.text(0.018, top, text, color=c["text"], size=12.5, weight="bold")
    fig.text(0.018, below, subtitle, color=c["muted"], size=10)


def save(fig, axes, path: Path) -> None:
    for ax in axes:
        for side in ax.spines.values():
            side.set_visible(False)
        ax.tick_params(length=0, pad=6)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, transparent=True, metadata={"Date": None})   # no date: same data, same bytes


def picture(prefix: str, alt: str) -> str:
    """Markdown for <prefix>-light.svg / <prefix>-dark.svg that follows the reader's theme."""
    return (f'<p>\n<picture>\n  <source media="(prefers-color-scheme: dark)" srcset="{prefix}-dark.svg">\n'
            f'  <img src="{prefix}-light.svg" width="100%" alt="{alt}">\n</picture>\n</p>')
