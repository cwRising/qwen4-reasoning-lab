import asyncio

import pytest

from qwen4lab.evaluation import (bootstrap_ci, mcnemar_exact, paired_compare, per_problem_accuracy,
                                 run_eval, score_response, score_sample, summarize)


def ex(i, ans="6", kind="math", cat="algebra"):
    return {"id": f"p{i}", "source": "s", "category": cat, "difficulty": "easy", "kind": kind,
            "answer": ans, "problem": f"q{i}", "choices": ["a", "b", "c", "d"] if kind == "choice" else None}


def test_score_sample_flags():
    e = ex(0)
    assert score_sample(e, "<think>x</think>\\boxed{6}") == {"correct": True, "format_ok": True, "thinking_truncated": False}
    assert score_sample(e, "<think>x</think>\\boxed{5}")["correct"] is False
    s = score_sample(e, "<think>never ends \\boxed{6}")
    assert s["correct"] is False and s["thinking_truncated"] is True
    assert score_sample(e, "<think>x</think>six")["format_ok"] is False


def test_score_sample_empty_final_is_not_truncated_thinking():
    e = ex(0)
    # Reasoning closed but no final answer: format failure, not truncation.
    s = score_sample(e, "<think>x</think>")
    assert s == {"correct": False, "format_ok": False, "thinking_truncated": False}
    s = score_sample(e, "<think>x</think>   ")
    assert s["thinking_truncated"] is False
    # Empty completion likewise.
    assert score_sample(e, "")["thinking_truncated"] is False
    # Unclosed reasoning block is the only truncation case.
    assert score_sample(e, "<think>still going")["thinking_truncated"] is True


def test_run_eval_with_fake_backend_and_failures():
    examples = [ex(0, "1"), ex(1, "2"), ex(2, "3")]

    async def chat(messages):
        q = messages[0]["content"]
        if "q2" in q:
            raise RuntimeError("boom")
        return {"content": f"<think>t</think>\\boxed{{{'1' if 'q0' in q else '99'}}}",
                "finish_reason": "stop", "completion_tokens": 10}

    recs = asyncio.run(run_eval(chat, examples, n_samples=2, concurrency=4))
    assert len(recs) == 6
    s = summarize(recs)
    assert s["n_problems"] == 3 and abs(s["accuracy"] - 1 / 3) < 1e-9
    assert abs(s["request_error_rate"] - 2 / 6) < 1e-9       # failures are surfaced, not hidden
    assert 0.0 <= s["ci95"][0] <= s["accuracy"] <= s["ci95"][1] <= 1.0


def test_score_response_with_separate_reasoning_field():
    e = ex(0)
    # A reasoning parser strips the tags: content is the final answer only.
    assert score_response(e, {"content": "\\boxed{6}", "reasoning": "t", "finish_reason": "stop"}) == \
        {"correct": True, "format_ok": True, "thinking_truncated": False}
    # Ran out of tokens while still thinking: truncated, even though content has no tags.
    s = score_response(e, {"content": "", "reasoning": "still thinking", "finish_reason": "length"})
    assert s == {"correct": False, "format_ok": False, "thinking_truncated": True}
    s = score_response(e, {"content": None, "reasoning": "still thinking", "finish_reason": "length"})
    assert s["thinking_truncated"] is True
    # Finished thinking but wrote no answer: a format failure, not truncation.
    s = score_response(e, {"content": "", "reasoning": "done", "finish_reason": "stop"})
    assert s["thinking_truncated"] is False
    # Answer written, then cut off: the answer is graded as usual.
    s = score_response(e, {"content": "\\boxed{6} and", "reasoning": "t", "finish_reason": "length"})
    assert s["correct"] is True and s["thinking_truncated"] is False
    # No reasoning field at all: identical to score_sample.
    assert score_response(e, {"content": "<think>x", "finish_reason": "length"}) == score_sample(e, "<think>x")


def test_run_eval_skip_and_on_record():
    examples = [ex(0, "1"), ex(1, "2")]
    seen = []

    async def chat(messages):
        return {"content": "\\boxed{1}", "reasoning": "r", "finish_reason": "stop", "completion_tokens": 3,
                "provider": "P", "served_model": "m"}

    recs = asyncio.run(run_eval(chat, examples, n_samples=2, concurrency=2, skip={("p0", 1), ("p1", 0)},
                                on_record=seen.append, keep_reasoning=True))
    assert sorted((r["id"], r["sample"]) for r in recs) == [("p0", 0), ("p1", 1)]
    assert sorted(id(r) for r in seen) == sorted(id(r) for r in recs)
    assert all(r["reasoning"] == "r" and r["provider"] == "P" and r["served_model"] == "m" for r in recs)
    recs = asyncio.run(run_eval(chat, examples[:1], n_samples=1, concurrency=1))
    assert "reasoning" not in recs[0]


def test_per_problem_accuracy_averages_samples():
    recs = [{"id": "a", "correct": True}, {"id": "a", "correct": False}, {"id": "b", "correct": True}]
    assert per_problem_accuracy(recs) == {"a": 0.5, "b": 1.0}


def test_bootstrap_ci_properties():
    lo, hi = bootstrap_ci([1.0] * 50)
    assert lo == hi == 1.0
    lo, hi = bootstrap_ci([1.0] * 50 + [0.0] * 50)
    assert 0.38 < lo < 0.5 < hi < 0.62
    assert bootstrap_ci([])[0] != bootstrap_ci([])[0]        # NaN for empty input


def test_mcnemar_exact_known_values():
    assert mcnemar_exact(0, 0) == 1.0
    assert mcnemar_exact(5, 5) == 1.0
    assert mcnemar_exact(0, 10) == pytest.approx(2 / 1024)
    assert mcnemar_exact(3, 12) == pytest.approx(0.03516, abs=1e-4)


def test_evaluation_params_reject_invalid_values():
    # Negative discordant counts returned p=0.0 instead of failing.
    for b, c in [(-1, 5), (5, -1), (True, 5), (1.5, 5)]:
        with pytest.raises(ValueError):
            mcnemar_exact(b, c)
    # alpha outside (0, 1) inverted/collapsed the CI; n_boot=0 crashed in numpy.
    for kwargs in [{"alpha": 0}, {"alpha": 1}, {"alpha": 2}, {"alpha": float("nan")},
                   {"alpha": True}, {"n_boot": 0}, {"n_boot": -5}, {"n_boot": True}]:
        with pytest.raises(ValueError):
            bootstrap_ci([0.0, 1.0], **kwargs)
    assert bootstrap_ci([0.0, 1.0], n_boot=1, alpha=0.5)[0] <= bootstrap_ci([0.0, 1.0], n_boot=1, alpha=0.5)[1]

    async def chat(messages):
        return {"content": "", "finish_reason": "stop", "completion_tokens": 0}

    # concurrency=0 deadlocked on Semaphore(0) instead of failing fast.
    for bad in [0, -1, True, 1.5]:
        with pytest.raises(ValueError):
            asyncio.run(run_eval(chat, [ex(0)], concurrency=bad))
    # n_samples<=0 silently returned [] instead of failing fast.
    for bad in [0, -1, True, 1.5]:
        with pytest.raises(ValueError):
            asyncio.run(run_eval(chat, [ex(0)], n_samples=bad))


def _recs(ids_correct):
    return [{"id": i, "category": "c", "correct": c} for i, c in ids_correct.items()]


def test_paired_compare_detects_real_gain_and_noise():
    base = _recs({f"p{i}": i % 10 != 0 for i in range(400)})
    tuned = _recs({f"p{i}": True for i in range(400)})
    r = paired_compare(base, tuned)
    assert r["diff"] == pytest.approx(0.1) and r["tuned_only_correct"] == 40 and r["base_only_correct"] == 0
    assert r["mcnemar_p"] < 1e-6 and r["diff_ci95"][0] > 0

    noisy_t = _recs({f"p{i}": (i % 10 != 0) ^ (i in (3, 7)) for i in range(400)})   # +/-1 problem flips
    n = paired_compare(base, noisy_t)
    assert n["mcnemar_p"] > 0.05 and n["diff_ci95"][0] <= 0 <= n["diff_ci95"][1]


def test_paired_compare_requires_overlap():
    with pytest.raises(ValueError):
        paired_compare(_recs({"a": True}), _recs({"b": True}))
