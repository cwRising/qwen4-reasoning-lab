"""scripts/evaluate.py against a fake *hosted* OpenAI-compatible API (OpenRouter-like): keep-alive
connections, an API key read from the environment, thinking returned in a separate `reasoning`
field, provider metadata, transient failures and --resume. No GPU, no network."""
import json
import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

pytest.importorskip("openai")
ROOT = Path(__file__).resolve().parents[1]
KEY = "sk-test-not-a-real-key-123"


class FakeHostedAPI:
    """Problem i: answered correctly if i % 3 != 2, wrong if i % 3 == 2; problem 4 runs out of tokens
    while thinking. Problems in `fail_ids` get HTTP 500 until `fail_ids` is cleared."""

    def __init__(self):
        self.requests, self.fail_ids, self.lock = [], set(), threading.Lock()
        api = self

        class H(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"  # keep-alive, like real servers: connections are pooled

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                prompt = body["messages"][0]["content"]
                set_name, num = prompt.split()[0], int(prompt.split()[1])
                with api.lock:
                    api.requests.append({"body": body, "auth": self.headers.get("Authorization"),
                                         "problem": (set_name, num)})
                    fail = (set_name, num) in api.fail_ids
                if self.headers.get("Authorization") != f"Bearer {KEY}":
                    return self._send(401, {"error": {"message": "bad key"}})
                if fail:
                    return self._send(500, {"error": {"message": "upstream overloaded"}})
                if num == 4:
                    msg, finish = {"role": "assistant", "content": None, "reasoning": "long thought " * 50}, "length"
                else:
                    ans = "8" if num % 3 == 2 else "7"
                    msg, finish = {"role": "assistant", "content": f"So \\boxed{{{ans}}}",
                                   "reasoning": f"thinking about {num}"}, "stop"
                self._send(200, {"id": "x", "object": "chat.completion", "created": 0, "model": "qwen/qwen4-35b-a3b",
                                 "provider": "FakeCloud",
                                 "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
                                 "usage": {"prompt_tokens": 5, "completion_tokens": 100, "total_tokens": 105}})

            def _send(self, code, payload):
                data = json.dumps(payload).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *a):
                pass

        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.srv.server_port}/v1"


@pytest.fixture
def api():
    a = FakeHostedAPI()
    yield a
    a.srv.shutdown()


def write_sets(d: Path, n=12):
    from qwen4lab.data import make_example, to_training_row
    d.mkdir()
    for name in ("gsm8k", "math500"):
        with (d / f"eval_{name}.jsonl").open("w") as f:
            for i in range(n):
                ex = make_example(id=f"{name}-{i}", source=name, category="c", difficulty="e", kind="math",
                                  problem=f"{name} {i} what is 3+4?", answer="7")
                f.write(json.dumps(to_training_row(ex)) + "\n")


def run_eval_script(api, data, out, *extra):
    cmd = [sys.executable, str(ROOT / "scripts/evaluate.py"), "--base-url", api.url, "--model", "qwen/qwen4-35b-a3b",
           "--api-key-env", "FAKE_HOSTED_KEY", "--reasoning-effort", "",
           "--extra-body", '{"reasoning": {"effort": "high"}, "provider": {"allow_fallbacks": false}}',
           "--data-dir", str(data), "--sets", "gsm8k", "math500", "--concurrency", "4", "--max-retries", "0",
           "--out", str(out), *extra]
    env = dict(os.environ, FAKE_HOSTED_KEY=KEY)
    return subprocess.run(cmd, capture_output=True, text=True, timeout=120, env=env)


def test_hosted_api_end_to_end(api, tmp_path):
    write_sets(tmp_path / "data")
    out = tmp_path / "out"
    p = run_eval_script(api, tmp_path / "data", out)
    assert p.returncode == 0, p.stderr
    summary = json.loads((out / "summary.json").read_text())

    for name in ("gsm8k", "math500"):  # the second benchmark must not lose requests to dead pooled connections
        s = summary["sets"][name]
        assert s["request_error_rate"] == 0.0
        assert s["n_problems"] == 12
        # correct: i % 3 != 2 and i != 4 -> 12 - 4 (2,5,8,11) - 1 (4) = 7
        assert s["accuracy"] == pytest.approx(7 / 12)
        # problem 4 ran out of tokens while thinking: truncated, not merely a format failure
        assert s["truncated_thinking_rate"] == pytest.approx(1 / 12)
        assert s["length_cutoff_rate"] == pytest.approx(1 / 12)
        assert s["provider_counts"] == {"FakeCloud": 12}
        assert s["served_model_counts"] == {"qwen/qwen4-35b-a3b": 12}

    # request shape: hosted knobs passed through, vLLM-only chat_template_kwargs not sent
    bodies = [r["body"] for r in api.requests]
    assert all(b["reasoning"] == {"effort": "high"} and b["provider"] == {"allow_fallbacks": False} for b in bodies)
    assert not any("chat_template_kwargs" in b for b in bodies)
    assert all(r["auth"] == f"Bearer {KEY}" for r in api.requests)

    # the key must never reach anything that gets committed and published
    for f in out.iterdir():
        assert KEY not in f.read_text(), f
    assert summary["args"]["api_key"] is None and summary["args"]["api_key_env"] == "FAKE_HOSTED_KEY"
    assert set(summary["provenance"]["data_sha256"]) == {"gsm8k", "math500"}

    # samples are in canonical order and do not store the thinking text unless asked
    recs = [json.loads(line) for line in (out / "samples_gsm8k.jsonl").open()]
    assert [r["id"] for r in recs] == [f"gsm8k-{i}" for i in range(12)]
    assert "reasoning" not in recs[0]


def test_resume_retries_only_failed_requests(api, tmp_path):
    write_sets(tmp_path / "data")
    out = tmp_path / "out"
    api.fail_ids = {("gsm8k", 0), ("gsm8k", 3), ("math500", 7)}
    p = run_eval_script(api, tmp_path / "data", out)
    assert p.returncode == 0, p.stderr
    assert "--resume" in p.stdout  # the warning tells the user how to recover
    first = json.loads((out / "summary.json").read_text())
    assert first["sets"]["gsm8k"]["request_error_rate"] == pytest.approx(2 / 12)

    api.fail_ids = set()
    api.requests.clear()
    p = run_eval_script(api, tmp_path / "data", out, "--resume", "--save-reasoning")
    assert p.returncode == 0, p.stderr
    assert sorted(r["problem"] for r in api.requests) == [("gsm8k", 0), ("gsm8k", 3), ("math500", 7)]
    summary = json.loads((out / "summary.json").read_text())
    for name in ("gsm8k", "math500"):
        assert summary["sets"][name]["request_error_rate"] == 0.0
        assert summary["sets"][name]["accuracy"] == pytest.approx(7 / 12)
    recs = [json.loads(line) for line in (out / "samples_gsm8k.jsonl").open()]
    assert [r["id"] for r in recs] == [f"gsm8k-{i}" for i in range(12)]
    assert recs[0]["reasoning"] == "thinking about 0"  # re-requested with --save-reasoning
    kept = [x["provenance"]["answers_from_earlier_sessions"] for x in (first, summary)]
    assert kept == [0, sum(x["n_samples"] for x in summary["sets"].values()) - 3]      # the summary says it was not one session


def test_missing_key_env_fails_before_writing(tmp_path):
    write_sets(tmp_path / "data")
    env = {k: v for k, v in os.environ.items() if k != "NOPE_KEY"}
    p = subprocess.run([sys.executable, str(ROOT / "scripts/evaluate.py"), "--model", "m", "--api-key-env", "NOPE_KEY",
                        "--data-dir", str(tmp_path / "data"), "--out", str(tmp_path / "out")],
                       capture_output=True, text=True, timeout=60, env=env)
    assert p.returncode != 0 and "NOPE_KEY" in p.stderr
    assert not (tmp_path / "out").exists()


def test_bad_extra_body_is_rejected(tmp_path):
    for bad in ("{not json", "[1, 2]"):
        p = subprocess.run([sys.executable, str(ROOT / "scripts/evaluate.py"), "--model", "m", "--extra-body", bad,
                            "--data-dir", str(tmp_path), "--out", str(tmp_path / "out")],
                           capture_output=True, text=True, timeout=60)
        assert p.returncode != 0 and "--extra-body" in p.stderr


def test_results_table(api, tmp_path):
    write_sets(tmp_path / "data")
    out = tmp_path / "out"
    assert run_eval_script(api, tmp_path / "data", out, "--limit", "6").returncode == 0
    p = subprocess.run([sys.executable, str(ROOT / "scripts/results_table.py"), str(out), "--title", "Base",
                        "--out", str(tmp_path / "t.md")], capture_output=True, text=True, timeout=60)
    assert p.returncode == 0, p.stderr
    table = (tmp_path / "t.md").read_text()
    # problems 0-5: correct 0,1,3 (2 and 5 wrong, 4 truncated) -> 50.0
    assert "| gsm8k | 6 | 50.0 |" in table and "| math500 | 6 | 50.0 |" in table
    assert "upstream provider(s): FakeCloud" in table
    assert "Partial run" in table
    assert KEY not in table


def test_sampling_follows_the_mode_unless_given(api, tmp_path):
    write_sets(tmp_path / "data", n=2)
    want = {"high": (1.0, 0.95, 20, None), "off": (0.7, 0.8, 20, 1.5)}           # Qwen4's model card, by mode
    for effort, expected in want.items():
        api.requests.clear()
        assert run_eval_script(api, tmp_path / "data", tmp_path / effort, "--reasoning-effort", effort).returncode == 0
        b = api.requests[0]["body"]
        assert (b["temperature"], b["top_p"], b["top_k"], b.get("presence_penalty")) == expected
        args = json.loads((tmp_path / effort / "summary.json").read_text())["args"]
        assert (args["temperature"], args["top_p"], args["top_k"]) == expected[:3]                  # recorded as used
    api.requests.clear()
    assert run_eval_script(api, tmp_path / "data", tmp_path / "x", "--temperature", "0", "--top-k", "0").returncode == 0
    assert api.requests[0]["body"]["temperature"] == 0 and "top_k" not in api.requests[0]["body"]
