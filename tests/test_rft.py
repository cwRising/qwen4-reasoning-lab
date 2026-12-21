from qwen4lab.answers import final_answer_text
from qwen4lab.data import make_example
from qwen4lab.rft import render_completion, select_rft, to_sft_row


def s(pid, correct=True, fmt=True, trunc=False, finish="stop", reasoning="r"):
    return {"id": pid, "correct": correct, "format_ok": fmt, "thinking_truncated": trunc,
            "finish_reason": finish, "reasoning": reasoning, "content": "\\boxed{1}"}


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


def test_rendered_completion_round_trips_through_the_grader():
    text = render_completion("step 1\nstep 2", "So \\boxed{42}")
    assert text.startswith("<think>\n") and "\n</think>\n\n" in text
    assert final_answer_text(text) == "So \\boxed{42}"


def test_to_sft_row_is_prompt_completion():
    ex = make_example(id="x", source="gsm8k", category="c", difficulty="d", kind="math", problem="1+1?", answer="2")
    row = to_sft_row(ex, {"reasoning": "think", "content": "\\boxed{2}"})
    assert row["prompt"][0]["role"] == "user" and row["completion"][0]["role"] == "assistant"
