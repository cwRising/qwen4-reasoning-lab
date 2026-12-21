import pytest

from qwen4lab import verifiers
from qwen4lab.rewards import completion_text, make_rewards
from qwen4lab.verifiers import format_ok, verify, verify_choice, verify_math

correctness_reward, format_reward = make_rewards()


@pytest.mark.parametrize("pred,gold,expected", [
    (r"\boxed{6}", "6", True),
    (r"\boxed{6.0}", "6", True),
    (r"\boxed{\frac{1}{2}}", "0.5", True),
    (r"\boxed{\dfrac12}", r"\frac{1}{2}", True),
    (r"\boxed{17}", "18", False),
    (r"\boxed{1,234}", "1234", True),
    ("The answer is 18", "18", False),                    # no box -> no credit
    (r"\boxed{}", "18", False),
    (r"I tried \boxed{5} then \boxed{18}", "18", True),   # last box wins
    (r"\boxed{18} then \boxed{5}", "18", False),
])
def test_verify_math(pred, gold, expected):
    assert verify_math(pred, gold) is expected


def test_verify_math_symbolic_equivalence_needs_math_verify():
    if not verifiers.HAVE_MATH_VERIFY:
        pytest.skip("math-verify not installed")
    assert verify_math(r"\boxed{x^2+2x+1}", "(x+1)^2")
    assert verify_math(r"\boxed{\sqrt{4}}", "2")
    assert not verify_math(r"\boxed{x^2}", "(x+1)^2")


def test_fallback_path_without_math_verify(monkeypatch):
    monkeypatch.setattr(verifiers, "HAVE_MATH_VERIFY", False)
    assert verify_math(r"\boxed{\frac{3}{4}}", "0.75")
    assert verify_math(r"\boxed{12\%}", "12")
    assert not verify_math(r"\boxed{3}", "4")


def test_verify_choice():
    assert verify_choice(r"\boxed{B}", "B")
    assert verify_choice(r"\boxed{(b)}", "B")
    assert not verify_choice(r"\boxed{A}", "B")
    assert not verify_choice("B", "B")


def test_verify_dispatch_unknown_kind():
    with pytest.raises(ValueError):
        verify("x", "y", kind="essay")


def test_format_ok():
    assert format_ok(r"\boxed{7}")
    assert not format_ok("7")
    assert format_ok(r"\boxed{C}", "choice")
    assert not format_ok(r"\boxed{42}", "choice")


def test_completion_text_variants():
    assert completion_text("abc") == "abc"
    assert completion_text([{"role": "assistant", "content": "hi"}]) == "hi"
    assert completion_text([{"role": "assistant", "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]}]) == "ab"
    assert completion_text([]) == ""


def test_rewards_basic_and_conversational():
    comps = ["<think>t</think>so \\boxed{6}", [{"role": "assistant", "content": "<think>t</think>\\boxed{7}"}]]
    assert correctness_reward(completions=comps, answer=["6", "6"], kind=["math", "math"]) == [1.0, 0.0]
    assert format_reward(completions=comps, kind=["math", "math"]) == [1.0, 1.0]


def test_rewards_truncated_thinking_scores_zero_even_with_boxed_inside():
    comps = ["<think>long ... \\boxed{6}"]       # never closed
    assert correctness_reward(completions=comps, answer=["6"], kind=["math"]) == [0.0]
    assert format_reward(completions=comps, kind=["math"]) == [0.0]


def test_rewards_choice_and_default_kind():
    assert correctness_reward(completions=["\\boxed{B}"], answer=["B"], kind=["choice"]) == [1.0]
    assert correctness_reward(completions=["\\boxed{6}"], answer=["6"]) == [1.0]   # kind omitted -> math
    assert format_reward(completions=["\\boxed{42}"], kind=["choice"]) == [0.0]


def test_rewards_accept_trl_extra_kwargs():
    # TRL forwards every dataset column and trainer_state etc.
    r = correctness_reward(prompts=["p"], completions=["\\boxed{1}"], answer=["1"], kind=["math"],
                           id=["x"], source=["gsm8k"], trainer_state=object())
    assert r == [1.0]
