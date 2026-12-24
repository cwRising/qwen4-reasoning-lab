import pytest

from qwen4lab import verifiers
from qwen4lab.answers import ReasoningFormat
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


@pytest.mark.parametrize("pred,gold,expected", [
    # found by scripts/audit_verifier.py: math-verify rounds to 6 decimal places, so near misses passed
    (r"\boxed{.0000673}", ".0000672", False),
    (r"\boxed{.000067}", ".0000672", False),
    (r"\boxed{0.5000001}", "0.5", False),
    (r"\boxed{0.333333}", r"\frac{1}{3}", False),         # close is not equal
    (r"\boxed{0.0000672}", ".0000672", True),
    (r"\boxed{6.72\times10^{-5}}", ".0000672", True),     # not a plain numeral: math-verify decides
    (r"\boxed{\$1,234.50}", "1234.5", True),
    (r"\boxed{-\frac{3}{4}}", "-0.75", True),
    (r"\boxed{3/4}", r"\frac{3}{4}", True),
    (r"\boxed{50\%}", "50", True),
    (r"\boxed{1,2}", "12", False),                        # a pair, not twelve
    (r"\boxed{52_9}", "52_8", False),                     # wrong base
    (r"\boxed{52_{8}}", "52_8", True),
    (r"\boxed{53_8}", "52_8", False),
])
def test_verify_math_exact_numbers_and_bases(pred, gold, expected):
    assert verify_math(pred, gold) is expected


def test_plain_number():
    from fractions import Fraction
    assert verifiers.plain_number("1,234.5") == Fraction(24690, 20)
    assert verifiers.plain_number(r"\frac{1}{0}") is None
    assert verifiers.plain_number("1,23") is None and verifiers.plain_number("x") is None
    assert verifiers.plain_number(".") is None and verifiers.plain_number("-") is None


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


def test_rewards_reject_mismatched_lengths():
    # zip() would silently truncate, returning fewer rewards than completions
    # and misaligning the rest; TRL expects exactly one float per completion.
    comps = [r"\boxed{1}", r"\boxed{2}"]
    with pytest.raises(ValueError, match="answer has 1 entries for 2 completions"):
        correctness_reward(completions=comps, answer=["1"])
    with pytest.raises(ValueError, match="answer has 3 entries for 2 completions"):
        correctness_reward(completions=comps, answer=["1", "2", "3"])
    with pytest.raises(ValueError, match="kind has 1 entries for 2 completions"):
        correctness_reward(completions=comps, answer=["1", "2"], kind=["math"])
    with pytest.raises(ValueError, match="kind has 1 entries for 2 completions"):
        format_reward(completions=comps, kind=["math"])


def test_rewards_reject_missing_or_scalar_inputs():
    with pytest.raises(ValueError, match="completions is required"):
        correctness_reward(answer=["1"])
    with pytest.raises(ValueError, match="completions is required"):
        format_reward()
    with pytest.raises(ValueError, match="answer is required"):
        correctness_reward(completions=[r"\boxed{1}"])
    # A bare string would otherwise be iterated character by character.
    with pytest.raises(TypeError, match="completions must be a sequence"):
        format_reward(completions=r"\boxed{1}")
    with pytest.raises(TypeError, match="answer must be a sequence"):
        correctness_reward(completions=[r"\boxed{1}", r"\boxed{2}"], answer="12")
    with pytest.raises(TypeError, match="kind must be a sequence"):
        format_reward(completions=[r"\boxed{1}"], kind="math")


def test_rewards_empty_batch():
    assert correctness_reward(completions=[], answer=[]) == []
    assert format_reward(completions=[]) == []


def test_rewards_accept_trl_extra_kwargs():
    # TRL forwards every dataset column and trainer_state etc.
    r = correctness_reward(prompts=["p"], completions=["\\boxed{1}"], answer=["1"], kind=["math"],
                           id=["x"], source=["gsm8k"], trainer_state=object())
    assert r == [1.0]


# --- what TRL really hands the rewards for Qwen4 (observed with TRL 1.20 and the model's own tokenizers) -----------
CLOSE = 248069                                              # any id works: stands for </think>
FMT = ReasoningFormat("<think>", "</think>", prefilled=True)


def test_a_boxed_guess_in_an_unfinished_thought_earns_nothing():
    # Qwen4's prompt already ends with <think> and its own tokenizer drops </think> when decoding, so TRL's text for a
    # truncated thought has no tags at all. This used to be graded as a final answer and paid in full.
    correct, form = make_rewards(FMT, (1.0, 0.1), close_token_id=CLOSE)
    text = [{"role": "assistant", "content": "I guess \\boxed{7}, but let me double check"}]
    kw = dict(answer=["7"], kind=["math"])
    assert correct(completions=[text], completion_ids=[[5, 6, 7]], **kw) == [0.0]
    assert form(completions=[text], completion_ids=[[5, 6, 7]], kind=["math"]) == [0.0]
    assert correct(completions=[text], **kw) == [0.0]                                      # fails closed without ids too
    assert correct(completions=[text], completion_ids=[[5, CLOSE, 7]], **kw) == [1.0]      # the thought did finish


def test_messages_already_split_by_a_response_template():
    correct, form = make_rewards(FMT, (1.0, 0.1), close_token_id=CLOSE)
    msg = lambda content, **k: [{"role": "assistant", "content": content} | k]
    comps = [msg("It is \\boxed{7}.", reasoning_content="3+4"), msg("", reasoning_content="maybe \\boxed{7}"),
             msg("It is \\boxed{7}."), msg("It is \\boxed{8}.", reasoning_content="\\boxed{7}?")]
    ids = [[1, CLOSE, 2], [1, 2], [CLOSE, 2], [1, CLOSE, 2]]
    kw = dict(completions=comps, completion_ids=ids, kind=["math"] * 4)
    assert correct(answer=["7"] * 4, **kw) == [1.0, 0.0, 1.0, 0.0]
    assert form(**kw) == [0.1, 0.0, 0.1, 0.1]


def test_rewards_survive_pickling_and_keep_their_names():
    import pickle
    for r in make_rewards(FMT, (1.0, 0.1), close_token_id=CLOSE):                          # TRL spawns a rollout process
        back = pickle.loads(pickle.dumps(r))
        assert (back.__name__, back.weight, back.fmt) == (r.__name__, r.weight, r.fmt)
    assert [r.__name__ for r in make_rewards()] == ["correctness_reward", "format_reward"]
    with pytest.raises(ValueError, match="unknown reward"):
        type(correctness_reward)("speed")


def test_with_a_length_cap_a_long_right_answer_earns_as_little_as_a_wrong_one():
    correct, form = make_rewards(ReasoningFormat("<think>", "</think>", prefilled=False), (1.0, 0.1))
    kw = dict(completions=["So \\boxed{7}"] * 3, completion_ids=[[1] * 5, [1] * 6, [1] * 5], kind=["math"] * 3, answer_cap=[5] * 3)
    assert correct(answer=["7", "7", "8"], **kw) == [1.0, 0.0, 0.0]
    assert form(**kw) == [0.1] * 3
    with pytest.raises(ValueError, match="completion_ids"):                                # length unknown: never guess
        correct(completions=["\\boxed{7}"], answer=["7"], answer_cap=[5])
