"""scripts/make_demo_figure.py: the synthetic preview of the training curves.

The point of these tests is honesty as much as shape: the figure must stay labelled synthetic in the image and on every
page that shows it, so invented curves can never be mistaken for training results.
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
        "GSM8K · SFT", "MATH-500 · SFT", "ARC-Challenge · SFT",
        "LogiQA · SFT", "GSM8K · GRPO", "MATH-500 · GRPO",
        "ARC-Challenge · GRPO", "LogiQA · GRPO"]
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


def test_the_committed_figure_and_every_page_that_shows_it_say_synthetic():
    svg = (ROOT / "assets/demo_training_curves.svg").read_text(encoding="utf-8")
    assert "SYNTHETIC DEMO DATA" in svg
    pages = [p for p in (ROOT / "README.md", *(ROOT / "docs").glob("*.md"), *(ROOT / "results").rglob("*.md"))
             if "demo_training_curves" in p.read_text(encoding="utf-8")]
    assert pages
    for page in pages:
        text = page.read_text(encoding="utf-8")
        assert "synthetic" in text and "invented data" in text, page
