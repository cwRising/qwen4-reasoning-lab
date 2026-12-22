from collections import Counter

import pytest

from qwen4lab.data import (build_train_val, decontaminate, dedupe, norm_arc, norm_gsm8k, norm_logiqa,
                           norm_math, norm_math500, stratified_sample, to_training_row)
from qwen4lab.prompts import build_messages, format_question


def test_norm_gsm8k():
    ex = norm_gsm8k({"question": "Q?", "answer": "steps <<1+1=2>>2\n#### 1,072"}, 3, "train")
    assert ex["answer"] == "1072" and ex["kind"] == "math" and ex["id"] == "gsm8k-train-3"
    assert norm_gsm8k({"question": "Q", "answer": "no marker"}, 0, "train")["answer"] == "no marker"


def test_norm_math_extracts_boxed_gold_and_drops_unparseable():
    row = {"problem": "P", "solution": r"so \boxed{\frac{1}{2}}", "level": "Level 3", "type": "Intermediate Algebra"}
    ex = norm_math(row, 0, "train")
    assert ex["answer"] == r"\frac{1}{2}" and ex["difficulty"] == "level_3" and ex["category"] == "intermediate_algebra"
    assert norm_math({"problem": "P", "solution": "no box"}, 0, "train") is None


def test_norm_math500():
    ex = norm_math500({"problem": "P", "answer": "7", "subject": "Prealgebra", "level": 2, "unique_id": "test/x.json"}, 0)
    assert ex["answer"] == "7" and ex["difficulty"] == "level_2" and ex["id"] == "math500-test/x.json"
    assert norm_math500({"problem": "P", "answer": " "}, 0) is None


def test_norm_arc_numeric_labels_map_to_letters():
    row = {"id": "q1", "question": "Which?", "answerKey": "2",
           "choices": {"label": ["1", "2", "3", "4"], "text": ["a", "b", "c", "d"]}}
    ex = norm_arc(row, 0, "train")
    assert ex["answer"] == "B" and ex["choices"] == ["a", "b", "c", "d"]
    bad = dict(row, answerKey="Z")
    assert norm_arc(bad, 0, "train") is None


def test_norm_arc_rejects_malformed_choices():
    row = {"id": "q1", "question": "Which?", "answerKey": "A",
           "choices": {"label": ["A", "B"], "text": ["a", "b"]}}
    # duplicate labels make the gold ambiguous
    assert norm_arc({**row, "choices": {"label": ["A", "A"], "text": ["a", "b"]}}, 0, "train") is None
    # label/text length mismatch must not map the key past the last choice
    assert norm_arc({**row, "answerKey": "C",
                     "choices": {"label": ["A", "B", "C"], "text": ["a", "b"]}}, 0, "train") is None
    # empty option text
    assert norm_arc({**row, "choices": {"label": ["A", "B"], "text": ["", "b"]}}, 0, "train") is None
    assert norm_arc({**row, "choices": {"label": ["A", "B"], "text": ["a", "  "]}}, 0, "train") is None


def test_norm_logiqa():
    row = {"context": "All A are B.", "query": "Which follows?", "options": ["w", "x", "y", "z"], "correct_option": 2}
    ex = norm_logiqa(row, 0, "test")
    assert ex["answer"] == "C" and ex["problem"].startswith("All A are B.")
    assert norm_logiqa(dict(row, correct_option=9), 0, "test") is None


def test_norm_logiqa_rejects_malformed_rows():
    row = {"context": "c", "query": "q", "options": ["w", "x"], "correct_option": 0}
    # bool is an int subclass: True must not silently become option B
    assert norm_logiqa(dict(row, correct_option=True), 0, "test") is None
    # fewer than 2 options drops the row instead of raising in make_example
    assert norm_logiqa(dict(row, options=["w"]), 0, "test") is None
    assert norm_logiqa(dict(row, options=[]), 0, "test") is None
    # a bare string would be split into per-character options
    assert norm_logiqa(dict(row, options="wx"), 0, "test") is None
    # empty option text
    assert norm_logiqa(dict(row, options=["", "x"]), 0, "test") is None


def test_prompt_formats():
    m = norm_gsm8k({"question": "What is 1+1?", "answer": "#### 2"}, 0, "t")
    assert "\\boxed{}" in format_question(m)
    c = norm_logiqa({"context": "c", "query": "q", "options": ["w", "x", "y", "z"], "correct_option": 0}, 0, "t")
    text = format_question(c)
    assert "A. w" in text and "D. z" in text and "letter" in text
    assert build_messages(m)[0]["role"] == "user"


def _row(i, text, source="gsm8k", cat="c", diff="d"):
    return {"id": f"{source}-{i}", "source": source, "category": cat, "difficulty": diff, "problem": text,
            "kind": "math", "answer": "1", "choices": None, "solution": None, "verified": True}


def test_dedupe_ignores_case_and_punctuation():
    rows = [_row(0, "What is 2+2?"), _row(1, "what is 2 + 2"), _row(2, "Different")]
    kept, dropped = dedupe(rows)
    assert len(kept) == 2 and dropped == 1


def test_decontaminate_exact_and_ngram():
    long_test = "A train leaves the station at noon traveling east at sixty miles per hour while another one leaves later"
    tests = {"gsm8k": [_row(0, "What is the capital of Atlantis?"), _row(1, long_test)]}
    train = [
        _row(10, "What is the capital of Atlantis?"),                                          # exact
        _row(11, "Q: " + long_test + " and then stops."),                                      # 13-gram overlap
        _row(12, "A completely unrelated problem about apples and oranges in a basket today"), # clean
    ]
    kept, dropped = decontaminate(train, tests, n=13)
    assert dropped == 2 and [r["id"] for r in kept] == ["gsm8k-12"]


def test_stratified_sample_proportions_and_determinism():
    rows = [_row(i, f"p{i}", cat="a") for i in range(80)] + [_row(100 + i, f"q{i}", cat="b") for i in range(20)]
    s1 = stratified_sample(rows, 50, key=lambda r: r["category"], seed=1)
    s2 = stratified_sample(rows, 50, key=lambda r: r["category"], seed=1)
    assert [r["id"] for r in s1] == [r["id"] for r in s2]
    assert Counter(r["category"] for r in s1) == {"a": 40, "b": 10}
    assert len(stratified_sample(rows, 500, key=lambda r: r["category"], seed=1)) == 100


def test_build_train_val_no_overlap_and_quota_cap():
    pools = {"gsm8k": [_row(i, f"g{i}", "gsm8k") for i in range(300)],
             "arc": [_row(i, f"a{i}", "arc") for i in range(40)]}
    train, val, report = build_train_val(pools, {"gsm8k": 200, "arc": 100}, val_size=34, seed=0)
    ids_t, ids_v = {r["id"] for r in train}, {r["id"] for r in val}
    assert not ids_t & ids_v
    assert report["arc"]["drawn"] == 40 and report["gsm8k"]["drawn"] == 200   # arc capped by availability
    assert len(train) + len(val) == 240 and abs(len(val) - 34) <= 1


def test_stratified_sample_rejects_bad_k():
    rows = [_row(i, f"p{i}") for i in range(10)]
    # a negative k used to slice from the end and return almost every row
    with pytest.raises(ValueError):
        stratified_sample(rows, -1, key=lambda r: r["category"], seed=0)
    with pytest.raises(ValueError):
        stratified_sample(rows, True, key=lambda r: r["category"], seed=0)
    assert stratified_sample(rows, 0, key=lambda r: r["category"], seed=0) == []


def test_build_train_val_rejects_bad_quotas_and_val_size():
    pools = {"gsm8k": [_row(i, f"g{i}") for i in range(20)]}
    # negative counts used to invert the train/val carve-out silently
    with pytest.raises(ValueError):
        build_train_val(pools, {"gsm8k": -5}, val_size=2, seed=0)
    with pytest.raises(ValueError):
        build_train_val(pools, {"gsm8k": 10}, val_size=-2, seed=0)
    with pytest.raises(ValueError, match="no pool"):
        build_train_val(pools, {"arc": 10}, val_size=2, seed=0)


def test_build_train_val_val_total_is_exact():
    # per-source round() used to drift: 3 sources x 10 drawn, val_size=10 gave 9
    pools = {s: [_row(i, f"{s}{i}", s) for i in range(10)] for s in "abc"}
    train, val, report = build_train_val(pools, {s: 10 for s in "abc"}, val_size=10, seed=0)
    assert len(val) == 10 and len(train) == 20
    assert sorted(r["val"] for r in report.values()) == [3, 3, 4]
    # an oversized val_size still keeps one train row per drawn source
    train, val, _ = build_train_val(pools, {s: 10 for s in "abc"}, val_size=100, seed=0)
    assert len(val) == 27 and len(train) == 3


def test_to_training_row_has_prompt_and_reward_columns():
    r = to_training_row(_row(0, "x"))
    assert r["prompt"][0]["role"] == "user" and r["answer"] == "1" and r["kind"] == "math"
