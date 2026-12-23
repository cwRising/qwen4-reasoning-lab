"""Parsing of the upstream (non-Hugging Face) test-set files in scripts/fetch_eval_sets.py. No network."""
import importlib.util
import json
from pathlib import Path

import pytest

from qwen4lab.data import norm_arc, norm_logiqa

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("fetch_eval_sets", ROOT / "scripts/fetch_eval_sets.py")
fes = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fes)


@pytest.mark.parametrize("line,letter,want", [
    ("A.Civic Park is north", "A", "Civic Park is north"),
    ("B. spaced", "B", "spaced"),
    ("C 有 白 术", "C", "有 白 术"),
    ("A? Many people", "A", "Many people"),
    ("D：full-width colon", "D", "full-width colon"),
    ("A first", "A", "first"),
    # no prefix for this position: keep the text whole rather than guess
    ("When the land in City A.B was listed", "A", "When the land in City A.B was listed"),
    ("Storehouse B.3", "B", "Storehouse B.3"),
    ("B.text", "A", "B.text"),          # a different letter is not this option's prefix
    ("A.", "A", "A."),                  # nothing after the prefix: keep
])
def test_strip_option_prefix(line, letter, want):
    assert fes.strip_option_prefix(line, letter) == want


def test_logiqa_rows_layout_and_normalisation():
    text = "\nc\nSome context.\nWhich follows?\nA.one\nB.two\nC 三\nD? four\n\na\nCtx2\nQ2\nA.x\nB.y\nC.z\nD.w"
    rows = fes.logiqa_rows(text)
    assert len(rows) == 2
    assert rows[0] == {"context": "Some context.", "query": "Which follows?", "correct_option": 2,
                       "options": ["one", "two", "三", "four"]}
    ex = norm_logiqa(rows[0], 0, "test")
    assert ex["answer"] == "C" and ex["choices"] == ["one", "two", "三", "four"]
    assert ex["problem"] == "Some context.\n\nWhich follows?"


def test_logiqa_rows_rejects_bad_layout():
    with pytest.raises(SystemExit):
        fes.logiqa_rows("\nx\nctx\nq\nA.1\nB.2\nC.3\nD.4")       # answer letter is not a-d
    with pytest.raises(SystemExit):
        fes.logiqa_rows("\na\nctx\nq\nA.1\nB.2\nC.3\nD.4\n\nb\nleftover")


def test_arc_rows_matches_hf_shape():
    line = json.dumps({"id": "Q1", "answerKey": "3", "question": {"stem": "Pick", "choices": [
        {"text": "x", "label": "1"}, {"text": "y", "label": "2"}, {"text": "z", "label": "3"}]}})
    rows = fes.arc_rows(line + "\n")
    assert rows == [{"id": "Q1", "question": "Pick", "answerKey": "3",
                     "choices": {"text": ["x", "y", "z"], "label": ["1", "2", "3"]}}]
    ex = norm_arc(rows[0], 0, "test")
    assert ex["answer"] == "C" and ex["id"] == "arc-test-Q1"


def test_fetch_rejects_sha_mismatch(tmp_path, monkeypatch):
    src = {"url": "https://example.invalid/f", "file": "f.txt", "sha256": "0" * 64}

    class Resp:
        def __init__(self):
            self.done = False

        def read(self, n=-1):
            if self.done:
                return b""
            self.done = True
            return b"tampered"

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(fes.urllib.request, "urlopen", lambda url, timeout: Resp())
    with pytest.raises(SystemExit, match="sha256 mismatch"):
        fes.fetch(src, tmp_path)
    assert not any(tmp_path.iterdir())  # nothing half-written is left behind
