"""Gate 2-3 plumbing against a fake model server: samples -> SFT rows and GRPO prompts -> checkpoint choice."""
import json
import subprocess
import sys
import threading
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from qwen4lab.data import make_example, to_training_row

ROOT = Path(__file__).resolve().parents[1]


class FakeModel(BaseHTTPRequestHandler):
    """Thinking solves every problem but the last. Without thinking: 0-3 always, 4-7 every other time, 8-9 never.
    A served adapter `checkpoint-N` solves the first N problems without thinking."""
    seen, fail, lock = Counter(), set(), threading.Lock()
    tokens = staticmethod(lambda model, nth: 5)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        num = int(body["messages"][0]["content"].split("Q")[1].split()[0])
        off = body["chat_template_kwargs"]["reasoning_effort"] == "off"
        with self.lock:
            nth = self.seen[(body["model"], off, num)] = self.seen[(body["model"], off, num)] + 1
            broken = num in self.fail
        if broken:
            self.send_response(400); self.send_header("Content-Length", "0"); self.end_headers()
            return
        if body["model"].startswith("checkpoint-"):
            right = num < int(body["model"].split("-")[1])
        else:
            right = num < 9 if not off else num < 4 or (num < 8 and nth % 2 == 0)
        msg = {"role": "assistant", "content": f"So \\boxed{{{7 if right else 8}}}"}
        if not off:
            msg["reasoning_content"] = f"thinking about Q{num}"
        data = json.dumps({"id": "x", "object": "chat.completion", "created": 0, "model": body["model"],
                           "choices": [{"index": 0, "message": msg, "finish_reason": "stop"}],
                           "usage": {"prompt_tokens": 1, "completion_tokens": self.tokens(body["model"], nth), "total_tokens": 9}}).encode()
        self.send_response(200); self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data))); self.end_headers(); self.wfile.write(data)

    def log_message(self, *a):
        pass


@pytest.fixture
def server():
    FakeModel.seen, FakeModel.fail, FakeModel.tokens = Counter(), set(), staticmethod(lambda model, nth: 5)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), FakeModel)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_port}/v1"
    srv.shutdown()


@pytest.fixture
def data(tmp_path):
    rows = {s: [make_example(id=f"{s}-{i}", source="gsm8k", category="c", difficulty="e", kind="math",
                             problem=f"Q{i} what is 3+4?", answer="7") for i in range(10)] for s in ("train", "val")}
    for name, exs in (("train", map(to_training_row, rows["train"])), ("val", map(to_training_row, rows["val"])),
                      ("eval_val", rows["val"])):
        (tmp_path / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in exs))
    return tmp_path


def run(script, *args):
    return subprocess.run([sys.executable, str(ROOT / "scripts" / script), *map(str, args)],
                          capture_output=True, text=True, timeout=120)


def numbers(path):
    return [int(json.loads(line)["id"].split("-")[1]) for line in path.open()]


def sample(server, data, *args):
    return run("sample_rft.py", "--base-url", server, "--model", "m", "--data-dir", data, "--samples-dir", data / "samples",
               "--k", 4, "--concurrency", 4, *args)


def test_training_the_mode_without_thinking(server, data):
    p = sample(server, data, "--train-mode", "off")
    assert p.returncode == 0, p.stderr
    assert numbers(data / "grpo_prompts.jsonl") == [4, 5, 6, 7]             # sometimes solved: a signal inside each group
    rows = [json.loads(line) for line in (data / "sft_rft.jsonl").open()]
    assert sorted(int(r["id"].split("-")[1]) for r in rows) == [4, 5, 6, 7, 8]    # 0-3 already known; 9 never solved
    assert all(r["completion"] == [{"role": "assistant", "content": "So \\boxed{7}"}] for r in rows)
    assert all(r["chat_template_kwargs"] == {"reasoning_effort": "off"} for r in rows)
    assert "solves 60.0% of attempts" in p.stdout                          # (4 x 1 + 4 x 1/2) / 10


def test_training_the_thinking_mode_keeps_the_thinking(server, data):
    p = sample(server, data, "--train-mode", "thinking", "--max-pass-rate", 1)
    assert p.returncode == 0, p.stderr
    rows = [json.loads(line) for line in (data / "sft_rft.jsonl").open()]
    assert len(rows) == 9 and rows[0]["completion"][0]["reasoning_content"].startswith("thinking about Q")
    assert numbers(data / "grpo_prompts.jsonl") == []                      # always or never solved: nothing to rank
    assert not any(off for _, off, _ in FakeModel.seen)                    # the other mode is not sampled for nothing


def test_an_interrupted_sampling_run_continues_and_never_mixes_settings(server, data):
    FakeModel.fail = {3}
    p = sample(server, data, "--train-mode", "thinking")
    assert p.returncode != 0 and "8 requests failed" in p.stderr and not (data / "sft_rft.jsonl").exists()
    before, FakeModel.fail = sum(FakeModel.seen.values()), set()
    assert sample(server, data, "--train-mode", "thinking").returncode == 0
    assert sum(FakeModel.seen.values()) - before == 8                      # 4 samples of Q3 in each split, nothing else
    p = sample(server, data, "--train-mode", "thinking", "--max-tokens", 99)
    assert p.returncode != 0 and "other settings" in p.stderr


def test_checkpoint_choice_uses_validation_and_prefers_the_earlier_of_equals(server, data):
    arm = data / "grpo"
    for n in (100, 9, 25):                                                 # solves 10, 9 and 10 of the 10 problems
        (arm / f"checkpoint-{n}").mkdir(parents=True)
        (arm / f"checkpoint-{n}" / "adapter_config.json").write_text("{}")
    (arm / "checkpoint-50").mkdir()                                        # still being written: no adapter yet
    p = run("select_checkpoint.py", arm, "--list")
    assert [m.split("=")[0] for m in p.stdout.split()] == ["checkpoint-9", "checkpoint-25", "checkpoint-100"]
    p = run("select_checkpoint.py", arm, "--base-model", "m", "--base-url", server, "--data-dir", data,
            "--reasoning-effort", "off")
    assert p.returncode == 0, p.stderr
    picked = json.loads((arm / "val" / "selection.json").read_text())
    assert picked["chosen"] == "checkpoint-25" and picked["at_least_base"]
    assert picked["scores"]["checkpoint-9"]["accuracy"] == 0.9
    assert "| checkpoint-25 | 100.0% |" in (arm / "val" / "selection.md").read_text()


def test_when_accuracy_has_no_room_shorter_right_answers_are_trained(server, data):
    FakeModel.tokens = staticmethod(lambda model, nth: 10 * ((nth - 1) % 4 + 1))      # the 4 answers to a problem: 10, 20, 30, 40
    p = sample(server, data, "--train-mode", "off", "--shorten")
    assert p.returncode == 0, p.stderr
    assert json.loads((data / "answer_caps.json").read_text()) == {"gsm8k": 20}       # the median right answer
    rows = [json.loads(line) for line in (data / "grpo_prompts.jsonl").open()]
    assert numbers(data / "grpo_prompts.jsonl") == list(range(8)) and {r["answer_cap"] for r in rows} == {20}
    assert sorted(numbers(data / "sft_rft.jsonl")) == list(range(8))                   # 0-3 are always right, but not always short
    assert all(off for _, off, _ in FakeModel.seen)                                    # the model's own direct answers, nothing else
    assert sample(server, data, "--train-mode", "thinking", "--shorten").returncode != 0

    for n in (9, 25):
        (data / f"grpo/checkpoint-{n}").mkdir(parents=True)
        (data / f"grpo/checkpoint-{n}/adapter_config.json").write_text("{}")
    FakeModel.tokens = staticmethod(lambda model, nth: 10 if model == "checkpoint-9" else 40)
    p = run("select_checkpoint.py", data / "grpo", "--base-model", "m", "--base-url", server, "--data-dir", data,
            "--reasoning-effort", "off", "--caps", data / "answer_caps.json")
    assert p.returncode == 0, p.stderr
    picked = json.loads((data / "grpo/val/selection.json").read_text())
    assert picked["chosen"] == "checkpoint-9"                                          # 25 is right more often, but never short
    assert [picked["scores"][n]["accuracy"] for n in ("base", "checkpoint-9", "checkpoint-25")] == [0.0, 0.9, 0.0]


def test_the_comparison_can_count_short_right_answers_only(tmp_path):
    for name, tokens in (("base", 90), ("tuned", 30)):
        (tmp_path / name).mkdir()
        recs = [{"id": i, "source": "math500", "correct": True, "completion_tokens": tokens} for i in range(20)]
        (tmp_path / name / "samples_math500.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    (tmp_path / "caps.json").write_text('{"math": 50}')
    p = run("compare_results.py", "--base", tmp_path / "base", "--tuned", tmp_path / "tuned", "--caps", tmp_path / "caps.json")
    assert p.returncode == 0, p.stderr
    short, plain = p.stdout.split("### Right at any length")
    assert "| 20 | 0.0 | 100.0 | +100.0 |" in short and "| 20 | 100.0 | 100.0 | +0.0 |" in plain
