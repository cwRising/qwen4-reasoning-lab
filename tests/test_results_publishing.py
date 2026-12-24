"""scripts/update_readme_results.py and the hardware line of scripts/results_table.py."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import update_readme_results as urr  # noqa: E402
from results_table import hardware_line  # noqa: E402

SUMMARY = {
    "args": {"model": "Qwen/Qwen4-35B-A3B-FP8", "base_url": "http://127.0.0.1:8000/v1", "temperature": 0.6,
             "top_p": 0.95, "max_tokens": 16384, "n_samples": 1, "reasoning_effort": "high", "limit": 0},
    "provenance": {"started_utc": "2026-12-24T01:02:03+00:00", "finished_utc": "2026-12-24T03:04:05+00:00",
                   "git": {"commit": "abc123def4567890", "dirty": False}},
    "sets": {
        "gsm8k": {"n_problems": 1319, "n_samples": 1319, "accuracy": 0.9583, "ci95": [0.9469, 0.9689],
                  "format_rate": 0.995, "truncated_thinking_rate": 0.0, "length_cutoff_rate": 0.0015,
                  "request_error_rate": 0.0, "mean_completion_tokens": 1234.5},
        "logiqa": {"n_problems": 651, "n_samples": 651, "accuracy": 0.5, "ci95": [0.46, 0.54],
                   "format_rate": 0.97, "truncated_thinking_rate": 0.01, "length_cutoff_rate": 0.02,
                   "request_error_rate": 0.0, "mean_completion_tokens": 4321.0},
    },
}
ENV = {"gpus": [{"name": "NVIDIA H100 80GB HBM3", "memory_mib": "81559", "driver": "580.65.06"}],
       "model": "Qwen/Qwen4-35B-A3B-FP8", "reasoning_parser": "qwen3", "kv_cache_flags": "vLLM default (model dtype)",
       "packages": {"vllm": "0.35.0"}, "eval_wall_seconds": 5025, "completion_tokens_per_second": 3456.7,
       "lium_pod": "brave-fox-12"}


@pytest.fixture
def repo(tmp_path):
    run = tmp_path / "results" / "baseline-gpu"
    run.mkdir(parents=True)
    (run / "summary.json").write_text(json.dumps(SUMMARY))
    (run / "environment.json").write_text(json.dumps(ENV))
    readme = tmp_path / "README.md"
    readme.write_text("# T\n\nintro\n\n<!-- results:start -->\nplaceholder\n<!-- results:end -->\n\n## Next\n")
    return tmp_path, run, readme


def test_hardware_line():
    line = hardware_line(ENV)
    assert line.startswith("Hardware: 1x NVIDIA H100 80GB HBM3 (driver 580.65.06)")
    assert "vLLM 0.35.0" in line and "1h23m" in line and "3,457 completion tokens/s" in line
    assert "Lium pod `brave-fox-12`" in line


def test_update_readme_replaces_only_the_marked_block(repo):
    tmp, run, readme = repo
    p = subprocess.run([sys.executable, str(ROOT / "scripts/update_readme_results.py"), str(run), "--readme",
                        str(readme)], capture_output=True, text=True, timeout=60)
    assert p.returncode == 0, p.stderr
    text = readme.read_text()
    assert text.startswith("# T\n\nintro\n\n<!-- results:start -->\n") and text.endswith("<!-- results:end -->\n\n## Next\n")
    assert "placeholder" not in text
    assert "| GSM8K | 1,319 | **95.8%** | 94.7 - 96.9 | 99.5% | 0.1% | 1,234 |" in text
    assert "| LogiQA | 651 | **50.0%** |" in text
    assert "Hardware: 1x NVIDIA H100 80GB HBM3" in text and "run 2026-12-24" in text
    assert "[`results/baseline-gpu/`](results/baseline-gpu/)" in text
    assert "accuracy_by_tokens" not in text                  # no figure file, no image tag
    # idempotent: a second run gives the same file
    subprocess.run([sys.executable, str(ROOT / "scripts/update_readme_results.py"), str(run), "--readme", str(readme)],
                   check=True, capture_output=True, timeout=60)
    assert readme.read_text() == text


def test_inject_requires_one_ordered_marker_pair():
    for bad in ("no markers", f"{urr.END}\n{urr.START}", f"{urr.START}{urr.END}{urr.START}{urr.END}"):
        with pytest.raises(SystemExit):
            urr.inject(bad, "x")
    assert urr.inject(f"a{urr.START}old{urr.END}b", "new") == f"a{urr.START}\nnew\n{urr.END}b"


def test_the_real_readme_has_the_markers():
    text = (ROOT / "README.md").read_text()
    assert text.count(urr.START) == 1 and text.count(urr.END) == 1


def test_update_readme_embeds_the_figure_when_present(repo):
    tmp, run, readme = repo
    (run / "accuracy_by_tokens-light.svg").write_text("<svg/>")
    subprocess.run([sys.executable, str(ROOT / "scripts/update_readme_results.py"), str(run), "--readme", str(readme)],
                   check=True, capture_output=True, timeout=60)
    assert '<img src="results/baseline-gpu/accuracy_by_tokens-light.svg"' in readme.read_text()


def publish(readme: Path, run: Path) -> str:
    subprocess.run([sys.executable, str(ROOT / "scripts/update_readme_results.py"), str(run), "--readme", str(readme)],
                   check=True, capture_output=True, timeout=60)
    return " ".join(readme.read_text().split())


def test_the_homepage_stays_true_after_the_gpu_run(repo):
    """The one-click run rewrites the status and the results. No other sentence may still say that the baseline is missing."""
    tmp, run, readme = repo
    readme.write_text((ROOT / "README.md").read_text())
    (tmp / "results/cpu-smoke").mkdir()
    (tmp / "results/cpu-smoke/README.md").write_text("first run")
    text = publish(readme, run)
    for stale in ("aits for a GPU", "one click away", "answers so far", "First run on the real model"):
        assert stale not in text
    assert ("The untouched model is scored on all 1,970 problems, on one NVIDIA H100 80GB HBM3 (2026-12-24). "
            "Qwen4 has not been trained yet.") in text
    assert "### Baseline on all 1,970 problems" in text and "[`results/cpu-smoke/`](results/cpu-smoke/)" in text


def test_the_homepage_shows_what_the_first_run_measured():
    text = " ".join((ROOT / "README.md").read_text().split())
    if "First run on the real model" not in text:
        pytest.skip("the GPU baseline has replaced it")
    runs = {mode: [json.loads(line) for p in (ROOT / "results" / d).glob("samples_*.jsonl") for line in p.open()]
            for mode, d in (("thinking", "cpu-smoke"), ("direct", "cpu-smoke-nothink"))}
    right = {mode: sum(r["correct"] for r in recs) for mode, recs in runs.items()}
    n = len(runs["direct"])
    assert n == len(runs["thinking"]) and f"{2 * n} answers so far" in text
    assert f"{right['thinking']} of {n} right when thinking, {right['direct']} of {n} when answering directly" in text
