"""End-to-end smoke test of scripts/evaluate.py + scripts/compare_results.py against a fake
OpenAI-compatible server (no GPU, no network). Verifies request shape and file outputs."""
import json
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

pytest.importorskip("openai")
ROOT = Path(__file__).resolve().parents[1]
SEEN = []


def make_handler(correct_every):
    class H(BaseHTTPRequestHandler):
        n = 0

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            SEEN.append(body)
            prompt = body["messages"][0]["content"]
            # the fake model "knows" the answer only for problems whose number is divisible by correct_every
            num = int(prompt.split("Q")[1].split()[0])
            ans = "7" if num % correct_every == 0 else "8"
            content = f"<think>hmm</think>The answer is \\boxed{{{ans}}}"
            payload = {"id": "x", "object": "chat.completion", "created": 0, "model": body["model"],
                       "choices": [{"index": 0, "message": {"role": "assistant", "content": content},
                                    "finish_reason": "stop"}],
                       "usage": {"prompt_tokens": 5, "completion_tokens": 11, "total_tokens": 16}}
            data = json.dumps(payload).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *a):
            pass
    return H


def serve(correct_every):
    srv = HTTPServer(("127.0.0.1", 0), make_handler(correct_every))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def test_evaluate_and_compare_end_to_end(tmp_path):
    from qwen4lab.data import make_example, to_training_row
    data = tmp_path / "data"
    data.mkdir()
    rows = [to_training_row(make_example(id=f"t-{i}", source="gsm8k", category="word_problem",
            difficulty="easy", kind="math", problem=f"Q{i} what is 3+4?", answer="7")) for i in range(40)]
    with (data / "eval_gsm8k.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    results = {}
    for name, every in [("base", 2), ("tuned", 1)]:          # tuned model is better on the odd problems
        srv = serve(every)
        out = tmp_path / name
        cmd = [sys.executable, str(ROOT / "scripts/evaluate.py"), "--base-url", f"http://127.0.0.1:{srv.server_port}/v1",
               "--model", name, "--data-dir", str(data), "--sets", "gsm8k", "--reasoning-effort", "low",
               "--concurrency", "8", "--out", str(out)]
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        srv.shutdown()
        assert p.returncode == 0, p.stderr
        results[name] = json.loads((out / "summary.json").read_text())["sets"]["gsm8k"]

    assert results["base"]["accuracy"] == pytest.approx(0.5)
    assert results["tuned"]["accuracy"] == pytest.approx(1.0)
    assert results["tuned"]["format_rate"] == 1.0
    # the Qwen4 reasoning-effort knob must be sent through chat_template_kwargs
    assert all(b["chat_template_kwargs"] == {"reasoning_effort": "low"} for b in SEEN if "chat_template_kwargs" in b)
    assert any("chat_template_kwargs" in b for b in SEEN)

    p = subprocess.run([sys.executable, str(ROOT / "scripts/compare_results.py"), "--base", str(tmp_path / "base"),
                        "--tuned", str(tmp_path / "tuned"), "--sets", "gsm8k"], capture_output=True, text=True)
    assert p.returncode == 0, p.stderr
    assert "| gsm8k | 40 | 50.0 | 100.0 | +50.0 |" in p.stdout


def test_sample_rft_rejects_nonpositive_k_and_concurrency(tmp_path):
    # --concurrency 0 deadlocked on Semaphore(0); --k 0 overwrote the SFT
    # output with an empty file. Both must fail fast, before reading data
    # (the data dir deliberately does not exist).
    for flag in ("--concurrency", "--k"):
        p = subprocess.run([sys.executable, str(ROOT / "scripts/sample_rft.py"), "--model", "m",
                            "--data-dir", str(tmp_path / "missing"), flag, "0"],
                           capture_output=True, text=True, timeout=30)
        assert p.returncode != 0
        assert "must be a positive int" in p.stderr


def test_sample_rft_end_to_end(tmp_path):
    """Fake vLLM with a reasoning parser: reasoning arrives in `reasoning_content`, answer in `content`."""
    from qwen4lab.data import make_example, to_training_row

    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            num = int(body["messages"][0]["content"].split("Q")[1].split()[0])
            ans = "7" if num % 2 == 0 else "8"          # odd problems are always answered wrong
            msg = {"role": "assistant", "content": f"So \\boxed{{{ans}}}", "reasoning_content": f"thinking about Q{num}"}
            payload = {"id": "x", "object": "chat.completion", "created": 0, "model": "m",
                       "choices": [{"index": 0, "message": msg, "finish_reason": "stop"}],
                       "usage": {"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3}}
            data = json.dumps(payload).encode()
            self.send_response(200); self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data))); self.end_headers(); self.wfile.write(data)

        def log_message(self, *a):
            pass

    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    d = tmp_path / "data"; d.mkdir()
    for split in ("train", "val"):
        with (d / f"{split}.jsonl").open("w") as f:
            for i in range(10):
                ex = make_example(id=f"{split}-{i}", source="gsm8k", category="c", difficulty="e", kind="math",
                                  problem=f"Q{i} what is 3+4?", answer="7")
                f.write(json.dumps(to_training_row(ex)) + "\n")
    p = subprocess.run([sys.executable, str(ROOT / "scripts/sample_rft.py"), "--base-url",
                        f"http://127.0.0.1:{srv.server_port}/v1", "--model", "m", "--data-dir", str(d),
                        "--k", "2", "--max-pass-rate", "1.0", "--concurrency", "4"],
                       capture_output=True, text=True, timeout=120)
    srv.shutdown()
    assert p.returncode == 0, p.stderr
    rows = [json.loads(l) for l in (d / "sft_rft.jsonl").open()]
    assert len(rows) == 5                                # only the 5 even (solvable) problems survive
    assert all(int(r["id"].split("-")[1]) % 2 == 0 for r in rows)
    answer = rows[0]["completion"][0]                    # thinking apart from the answer: the template adds the tags
    assert answer["reasoning_content"].startswith("thinking about Q") and answer["content"].endswith("\\boxed{7}")
    assert "<think>" not in answer["content"]
