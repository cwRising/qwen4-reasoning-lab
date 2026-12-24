"""scripts/modal_baseline.py without Modal: what runs inside the container, with the stand-ins of test_gpu_baseline.py
for nvidia-smi and vLLM. The app definition itself is checked when the modal package is installed."""
import importlib.util
import json
import sys
import tarfile
from pathlib import Path

import pytest

pytest.importorskip("openai")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).parent))


def load():
    spec = importlib.util.spec_from_file_location("modal_baseline", ROOT / "scripts/modal_baseline.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_gpu_names_become_directory_names():
    m = load()
    assert [m.slug(g) for g in ("H100!", "H200", "L40S:2", "A100-80GB", "B200:1")] == ["h100", "h200", "l40s-x2", "a100-80gb", "b200"]


def test_container_run_writes_status_and_results(tmp_path):
    from test_gpu_baseline import make_box
    m = load()
    box, env, _ = make_box(tmp_path)
    commits = []
    s = m.run_in_container(ROOT, tmp_path / "volume/run1/h200", "H200", limit=3, work=tmp_path / "work", base_env=env,
                           commit=lambda: commits.append(1))
    assert s["state"] == "done" and s["exit_code"] == 0 and len(commits) == 2
    assert s["runs"]["baseline-gpu"]["gsm8k"] == {"accuracy": 1.0, "problems": 3, "mean_tokens": 50}
    assert json.loads((tmp_path / "volume/run1/h200/status.json").read_text())["state"] == "done"
    with tarfile.open(tmp_path / "volume/run1/h200/results.tgz") as tar:
        names = set(tar.getnames())
    assert {"results/baseline-gpu/summary.json", "results/baseline-gpu-nothink/samples_logiqa.jsonl",
            "results/baseline-gpu/environment.json", "logs/baseline.log", "logs/vllm.log"} <= names
    envj = json.loads((tmp_path / "work/results/baseline-gpu/environment.json").read_text())
    assert envj["platform"] == "Modal, gpu=H200" and envj["tensor_parallel"] == 1


def test_a_failed_run_still_reports(tmp_path):
    from test_gpu_baseline import make_box
    m = load()
    box, env, _ = make_box(tmp_path)
    env["FAKE_MODE"] = "broken"                              # the smoke test stops the run
    s = m.run_in_container(ROOT, tmp_path / "out", "H100!", work=tmp_path / "work", base_env=env)
    assert s["state"] == "failed" and s["exit_code"] != 0
    with tarfile.open(tmp_path / "out/results.tgz") as tar:
        assert "logs/baseline.log" in tar.getnames()       # the log comes back to explain it


def test_long_server_logs_are_trimmed(tmp_path):
    m = load()
    log = tmp_path / "vllm.log"
    log.write_text("".join(f"line {i}\n" for i in range(10000)))
    text = m.trimmed(log).splitlines()
    assert text[0] == "line 0" and text[-1] == "line 9999" and len(text) == m.VLLM_LOG_HEAD + m.VLLM_LOG_TAIL + 1


@pytest.mark.parametrize("image", ["", "nightly"])
def test_app_defines_the_baseline_function(monkeypatch, image):
    pytest.importorskip("modal")
    monkeypatch.setenv("QWEN4LAB_IMAGE", image)
    m = load()
    assert m.app.name == "qwen4lab-baseline" and callable(m.baseline.spawn)
