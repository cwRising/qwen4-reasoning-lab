"""scripts/gpu_baseline.sh end to end without a GPU: stand-in `nvidia-smi` and `vllm` executables (the latter
serves a fake OpenAI-compatible API) exercise model choice, parser and KV-cache fallback, the health wait, the
smoke-test gate, the baseline run, environment.json / RESULTS.md and the server shutdown."""
import json
import os
import socket
import stat
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("openai")
ROOT = Path(__file__).resolve().parents[1]

NVIDIA_SMI = """#!/bin/sh
case "$*" in
  *"index,name,memory.total,driver_version"*) echo "index, name, memory.total [MiB], driver_version"; echo "0, NVIDIA H100 80GB HBM3, 81559 MiB, 580.65.06";;
  *"memory.total --format=csv,noheader,nounits"*) echo "81559";;
  *"name,memory.total,driver_version --format=csv,noheader,nounits"*) echo "NVIDIA H100 80GB HBM3, 81559, 580.65.06";;
  *) echo "| NVIDIA-SMI 580.65.06    Driver Version: 580.65.06    CUDA Version: 13.0 |";;
esac
"""

FAKE_VLLM = """#!PYTHON
import json, os, sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
args = sys.argv[1:]
port = int(args[args.index("--port") + 1])
model = args[1]
if os.environ.get("FAKE_FAIL_WITHOUT_FP8_KV") and "--kv-cache-dtype" not in args:
    sys.exit("fake vllm: out of memory for the KV cache")
mode = os.environ.get("FAKE_MODE", "good")

class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def _send(self, payload):
        data = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)
    def do_GET(self):
        self._send({"object": "list", "data": [{"id": model, "object": "model"}]})
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        assert body["model"] == model, body["model"]
        prompt = body["messages"][0]["content"]
        ans = "A" if "Select the single best option" in prompt else "7"
        content = f"So the answer is \\\\boxed{{{ans}}}" if mode == "good" else "I am not sure."
        self._send({"id": "x", "object": "chat.completion", "created": 0, "model": model,
                    "choices": [{"index": 0, "finish_reason": "stop",
                                 "message": {"role": "assistant", "content": content, "reasoning_content": "hmm"}}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 50, "total_tokens": 60}})
    def log_message(self, *a):
        pass

ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()
"""


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def write_exe(path: Path, text: str):
    path.write_text(text)
    path.chmod(path.stat().st_mode | stat.S_IEXEC)


@pytest.fixture
def box(tmp_path):
    from qwen4lab.data import make_example, to_training_row
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    write_exe(bin_dir / "nvidia-smi", NVIDIA_SMI)
    write_exe(bin_dir / "vllm", FAKE_VLLM.replace("PYTHON", sys.executable))
    data = tmp_path / "data"
    data.mkdir()
    for name, kind in (("gsm8k", "math"), ("math500", "math"), ("arc_challenge", "choice"), ("logiqa", "choice")):
        with (data / f"eval_{name}.jsonl").open("w") as f:
            for i in range(6):
                ex = make_example(id=f"{name}-{i}", source=name, category="c", difficulty="d", kind=kind,
                                  problem=f"Problem {i}", answer="A" if kind == "choice" else "7",
                                  choices=["x", "y", "z", "w"] if kind == "choice" else None)
                f.write(json.dumps(to_training_row(ex)) + "\n")
    (data / "manifest_eval.json").write_text("{}")
    port = free_port()
    env = dict(os.environ, PATH=f"{bin_dir}:{os.environ['PATH']}", HOME=str(tmp_path), SKIP_INSTALL="1",
               DATA_DIR=str(data), OUT=str(tmp_path / "out"), SMOKE_OUT=str(tmp_path / "smoke"),
               LOGS=str(tmp_path / "logs"), PORT=str(port), HEALTH_TIMEOUT="60", CONCURRENCY="4",
               LIUM_POD="test-pod")
    env.pop("KV_FLAGS", None)
    return tmp_path, env, port


def run(env):
    return subprocess.run(["bash", str(ROOT / "scripts/gpu_baseline.sh")], capture_output=True, text=True,
                          timeout=300, env=env, cwd=ROOT)


def port_closed(port):
    with socket.socket() as s:
        return s.connect_ex(("127.0.0.1", port)) != 0


def test_full_run_on_fake_gpu(box):
    tmp, env, port = box
    p = run(env)
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    out = tmp / "out"
    summary = json.loads((out / "summary.json").read_text())
    assert set(summary["sets"]) == {"gsm8k", "math500", "arc_challenge", "logiqa"}
    assert all(s["accuracy"] == 1.0 and s["request_error_rate"] == 0 for s in summary["sets"].values())
    envj = json.loads((out / "environment.json").read_text())
    assert envj["model"] == "Qwen/Qwen4-35B-A3B-FP8"          # 80 GB GPU -> FP8 checkpoint
    assert envj["reasoning_parser"] == "qwen3"                # no qwen4 parser in the installed vLLM
    assert envj["kv_cache_flags"] == "vLLM default (model dtype)"
    assert envj["gpus"][0]["name"] == "NVIDIA H100 80GB HBM3" and envj["cuda_driver_version"] == "13.0"
    assert envj["completion_tokens_total"] == 24 * 50 and envj["lium_pod"] == "test-pod"
    assert "--reasoning-parser qwen3" in envj["serve_command"] and "nvfp4" not in envj["serve_command"]
    table = (out / "RESULTS.md").read_text()
    assert "Hardware: 1x NVIDIA H100 80GB HBM3" in table and "| gsm8k | 6 | 100.0 |" in table
    try:
        import matplotlib  # noqa: F401
        assert (out / "thinking_budget.png").exists()              # the figure is drawn with the results
    except ImportError:
        pass
    smoke = [json.loads(line) for line in (tmp / "smoke" / "samples_gsm8k.jsonl").open()]
    assert smoke[0]["reasoning"] == "hmm"                     # the smoke test keeps the thinking for inspection
    assert port_closed(port)                                  # the server is stopped on exit


def test_kv_fallback_when_default_kv_cache_does_not_start(box):
    tmp, env, port = box
    env["FAKE_FAIL_WITHOUT_FP8_KV"] = "1"
    p = run(env)
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    envj = json.loads((tmp / "out" / "environment.json").read_text())
    assert envj["kv_cache_flags"] == "--kv-cache-dtype fp8"
    assert "the server did not come up" in p.stdout


def test_smoke_failure_stops_before_the_full_run(box):
    tmp, env, port = box
    env["FAKE_MODE"] = "broken"
    p = run(env)
    assert p.returncode != 0
    assert "smoke test failed" in p.stderr + p.stdout
    assert not (tmp / "out").exists()                         # no money spent on the full run
    assert port_closed(port)


def test_old_driver_is_refused_before_installing(box, tmp_path):
    tmp, env, port = box
    write_exe(tmp / "bin" / "nvidia-smi", NVIDIA_SMI.replace("CUDA Version: 13.0", "CUDA Version: 12.4"))
    env["SKIP_INSTALL"] = "0"
    p = run(env)
    assert p.returncode != 0 and "needs CUDA >= 13.0" in p.stderr
    assert not (tmp / "venv-qwen4lab").exists()


def test_script_is_valid_bash():
    p = subprocess.run(["bash", "-n", str(ROOT / "scripts/gpu_baseline.sh")], capture_output=True, text=True)
    assert p.returncode == 0, p.stderr
