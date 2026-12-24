import pytest

from qwen4lab.data import make_example
from qwen4lab.rft import answer_caps, grpo_prompt_ids, pass_rates, select_rft, to_sft_row, within_caps


def s(pid, correct=True, fmt=True, trunc=False, finish="stop", reasoning="r"):
    return {"id": pid, "correct": correct, "format_ok": fmt, "thinking_truncated": trunc,
            "finish_reason": finish, "reasoning": reasoning, "output": "\\boxed{1}"}


def test_select_only_verified_complete_samples():
    samples = [s("a"), s("a", correct=False), s("a", fmt=False), s("a", trunc=True), s("a", finish="length"),
               s("a", reasoning=""), s("b", correct=False)]
    chosen = select_rft(samples, max_per_problem=5)
    assert len(chosen) == 1 and chosen[0]["id"] == "a"          # b never solved -> nothing to keep


def test_max_pass_rate_skips_trivial_problems_and_caps_per_problem():
    easy = [s("easy") for _ in range(4)]                          # pass rate 1.0
    hard = [s("hard") for _ in range(2)] + [s("hard", correct=False) for _ in range(2)]   # 0.5
    assert {c["id"] for c in select_rft(easy + hard, max_per_problem=2, max_pass_rate=0.9)} == {"hard"}
    assert len([c for c in select_rft(easy + hard, max_per_problem=2)]) == 4
    assert select_rft(easy + hard, max_per_problem=1, seed=3) == select_rft(easy + hard, max_per_problem=1, seed=3)


def test_the_trained_modes_pass_rates_decide_what_is_kept():
    # Answers come from the thinking mode, which solves everything; the mode being trained solves a always, b sometimes, c never.
    taught = [s(p) for p in "abc" for _ in range(4)]
    trained = [s("a")] * 4 + [s("b"), s("b", correct=False)] * 2 + [s("c", correct=False)] * 4
    rates = pass_rates(trained)
    assert rates == {"a": 1.0, "b": 0.5, "c": 0.0}
    assert [r["id"] for r in select_rft(taught, max_pass_rate=0.9, rates=rates)] == ["b", "c"]
    assert grpo_prompt_ids(rates) == {"b"}                         # equal rewards in a group carry no signal


def test_to_sft_row_keeps_thinking_out_of_the_answer():
    # Qwen4's template writes <think>{reasoning_content}</think>{content}. Thinking inside `content` rendered as
    # <think></think><think>...</think>answer, which would have trained the model on a broken format.
    ex = make_example(id="x", source="gsm8k", category="c", difficulty="d", kind="math", problem="1+1?", answer="2")
    row = to_sft_row(ex, {"reasoning": "\nstep 1\n", "output": "\n\nSo \\boxed{2}"})
    assert row["prompt"][0]["role"] == "user"
    assert row["completion"] == [{"role": "assistant", "reasoning_content": "step 1", "content": "So \\boxed{2}"}]
    assert row["chat_template_kwargs"] == {"reasoning_effort": "high"}
    off = to_sft_row(ex, {"reasoning": "step 1", "output": "So \\boxed{2}"}, think=False)          # the answer alone
    assert off["completion"] == [{"role": "assistant", "content": "So \\boxed{2}"}]
    assert off["chat_template_kwargs"] == {"reasoning_effort": "off"}


def test_select_rft_rejects_invalid_cap_and_pass_rate():
    samples = [s("a") for _ in range(4)]
    # A negative cap used to slice from the end and keep 3 of 4; bool meant 1.
    for bad_cap in (-1, True, 1.5, "2"):
        with pytest.raises(ValueError, match="max_per_problem"):
            select_rft(samples, max_per_problem=bad_cap)
    # NaN silently disabled the trivial-problem skip; out-of-range rates are bugs.
    for bad_rate in (float("nan"), float("inf"), -0.5, 1.5, True, "0.9"):
        with pytest.raises(ValueError, match="max_pass_rate"):
            select_rft(samples, max_pass_rate=bad_rate)
    # The boundaries stay legal: cap 0 keeps nothing, rate 1.0 keeps everything.
    assert select_rft(samples, max_per_problem=0) == []
    assert len(select_rft(samples, max_per_problem=4, max_pass_rate=1.0)) == 4


def test_length_caps_follow_the_right_answers_of_each_source():
    r = lambda source, tokens, correct=True: {"source": source, "completion_tokens": tokens, "correct": correct}
    caps = answer_caps([r("math", 100), r("math", 300), r("math", 900), r("math", 5, correct=False), r("arc", 40)])
    assert caps == {"arc": 40, "math": 300}
    kept = within_caps([r("math500", 300), r("math500", 301), r("arc", 10, correct=False)], caps)      # MATH-500 is a part of MATH
    assert [k["correct"] for k in kept] == [True, False, False]
