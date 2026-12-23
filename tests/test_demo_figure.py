"""scripts/make_demo_figure.py: the synthetic training-curves figure in the README.

The point of these tests is honesty as much as shape: the figure must stay labelled synthetic
in the image and in the README, so invented curves can never be mistaken for training results.
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import make_demo_figure as demo  # noqa: E402


def test_demo_panels_are_eight_deterministic_and_bounded():
    panels = demo.demo_panels()
    assert len(panels) == 8
    assert [t for t, *_ in panels] == [
        "GSM8K · SFT (demo)", "MATH-500 · SFT (demo)", "ARC-Challenge · SFT (demo)",
        "LogiQA · SFT (demo)", "GSM8K · GRPO (demo)", "MATH-500 · GRPO (demo)",
        "ARC-Challenge · GRPO (demo)", "LogiQA · GRPO (demo)"]
    assert demo.demo_panels() == panels                      # seeded: same figure every time
    assert demo.demo_panels(seed=1) != panels
    for title, steps, acc, length in panels:
        assert steps == list(range(0, 151, 5))
        assert len(acc) == len(length) == len(steps)
        assert all(0.0 <= a <= 100.0 for a in acc)
        assert all(n > 0 for n in length)
        assert acc[-1] > acc[0] and length[-1] > length[0]  # the shape being illustrated


def test_cli_writes_a_labelled_svg(tmp_path):
    out = tmp_path / "demo.svg"
    p = subprocess.run([sys.executable, str(ROOT / "scripts/make_demo_figure.py"),
                        "--out", str(out)], capture_output=True, text=True, timeout=120)
    assert p.returncode == 0, p.stderr
    assert "not training results" in p.stdout
    svg = out.read_text(encoding="utf-8")
    assert "SYNTHETIC DEMO DATA" in svg
    assert "Accuracy (%)" in svg and "Response Length (K)" in svg
    for name in ("GSM8K", "MATH-500", "ARC-Challenge", "LogiQA"):
        assert svg.count(name) >= 2                          # SFT and GRPO panels


def test_the_committed_figure_and_readme_stay_labelled_synthetic():
    svg = (ROOT / "assets/demo_training_curves.svg").read_text(encoding="utf-8")
    assert "SYNTHETIC DEMO DATA" in svg
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "assets/demo_training_curves.svg" in readme
    assert "synthetic demo — not results" in readme
    assert "invented data" in readme
