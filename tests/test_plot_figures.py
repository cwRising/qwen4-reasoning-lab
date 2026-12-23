"""scripts/plot_figures.py: the numbers behind each curve, and that both figures render."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import plot_figures as pf  # noqa: E402


def test_budget_series_is_exact():
    recs = [{"correct": True, "completion_tokens": 100, "finish_reason": "stop"},
            {"correct": True, "completion_tokens": 9000, "finish_reason": "stop"},
            {"correct": False, "completion_tokens": 500, "finish_reason": "stop"},
            {"correct": False, "completion_tokens": 16384, "finish_reason": "length"}]
    x, acc, fin = pf.budget_series(recs, 16384, points=3)        # budgets 0, 8192, 16384
    assert list(x) == [0, 8.192, 16.384]
    assert acc == [0.0, 25.0, 50.0]                               # correct AND finished within the budget
    assert fin == [0.0, 50.0, 75.0]                               # the cut-off answer never "finished"


def test_training_series_bins_and_key_variants(tmp_path):
    hist = [{"step": s, "rewards/correctness_reward/mean": s / 10, "completions/mean_length": 1000 * s}
            for s in range(1, 11)]
    hist.append({"step": 10, "train_runtime": 5.0})               # end-of-training entry without the metrics
    (tmp_path / "a.json").write_text(json.dumps({"log_history": hist}))
    x, acc, length = pf.training_series(tmp_path / "a.json", bin_steps=5)
    assert x == [5, 10]
    assert acc == pytest.approx([30.0, 80.0]) and length == pytest.approx([3.0, 8.0])
    # older TRL key names
    old = [{"step": 1, "rewards/correctness_reward": 0.5, "completion_length": 2000.0}]
    (tmp_path / "b.json").write_text(json.dumps({"log_history": old}))
    assert pf.training_series(tmp_path / "b.json", 1) == ([1], [50.0], [2.0])
    (tmp_path / "c.json").write_text(json.dumps({"log_history": [{"step": 1, "loss": 0.1}]}))
    with pytest.raises(SystemExit, match="correctness reward"):
        pf.training_series(tmp_path / "c.json")


def test_both_figures_render(tmp_path):
    pytest.importorskip("matplotlib")
    run = tmp_path / "run"
    run.mkdir()
    summary = {"args": {"model": "m", "max_tokens": 4096}, "sets": {"gsm8k": {}, "logiqa": {}}}
    (run / "summary.json").write_text(json.dumps(summary))
    for name in ("gsm8k", "logiqa"):
        with (run / f"samples_{name}.jsonl").open("w") as f:
            for i in range(20):
                f.write(json.dumps({"correct": i % 3 == 0, "completion_tokens": 200 * i, "finish_reason": "stop"}) + "\n")
    p = subprocess.run([sys.executable, str(ROOT / "scripts/plot_figures.py"), "budget", str(run)],
                       capture_output=True, text=True, timeout=120)
    assert p.returncode == 0, p.stderr
    png = (run / "thinking_budget.png").read_bytes()
    assert png[:8] == b"\x89PNG\r\n\x1a\n" and len(png) > 20_000

    state = tmp_path / "trainer_state.json"
    state.write_text(json.dumps({"log_history": [
        {"step": s, "rewards/correctness_reward/mean": 0.3 + s / 200, "completions/mean_length": 900 + 5 * s}
        for s in range(1, 51)]}))
    out = tmp_path / "curves.png"
    p = subprocess.run([sys.executable, str(ROOT / "scripts/plot_figures.py"), "training", str(state), str(state),
                        "--labels", "GRPO", "SFT", "--out", str(out)], capture_output=True, text=True, timeout=120)
    assert p.returncode == 0, p.stderr
    assert out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
