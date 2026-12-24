from qwen4lab.answers import (ReasoningFormat, count_boxed, extract_choice, extract_gsm8k_gold,
                              final_answer_text, last_boxed, normalize_choice, split_reasoning)


def test_last_boxed_nested_braces():
    assert last_boxed(r"so \boxed{\frac{1}{2}}") == r"\frac{1}{2}"
    assert last_boxed(r"\boxed{1} then \boxed{\{1,2\}}") == r"\{1,2\}"


def test_last_boxed_escaped_braces_are_literal():
    # \{ and \} are literal braces (set notation), not grouping: an answer
    # that is a single escaped brace must not truncate or vanish, and an
    # unbalanced escaped brace must not swallow the closing brace.
    assert last_boxed(r"\boxed{\}}") == r"\}"
    assert last_boxed(r"\boxed{\{}") == r"\{"
    assert last_boxed(r"\boxed{\{1}") == r"\{1"
    assert last_boxed(r"\boxed{1\}}") == r"1\}"
    assert last_boxed(r"\boxed{x \in \{1,2\}}") == r"x \in \{1,2\}"
    # an escaped backslash leaves a following brace as grouping, as in LaTeX
    assert last_boxed(r"\boxed{\\{1}}") == r"\\{1}"
    assert last_boxed(r"\boxed{1\\}") == r"1\\"
    # a trailing escaped closing brace means the box never closes
    assert last_boxed(r"\boxed{1\}") is None


def test_last_boxed_none_and_unclosed():
    assert last_boxed("no answer here") is None
    assert last_boxed(r"\boxed{12") is None  # unbalanced -> not an answer
    assert count_boxed(r"\boxed{1} \boxed{2}") == 2


def test_split_reasoning_complete():
    r, f, ok = split_reasoning("<think>let me think \\boxed{3}</think>The answer is \\boxed{4}")
    assert ok and "boxed{3}" in r and f == "The answer is \\boxed{4}"


def test_split_reasoning_truncated_thinking_has_no_final_answer():
    text = "<think>still thinking \\boxed{7}"
    assert final_answer_text(text) == ""          # a boxed inside unfinished thinking must not count


def test_split_reasoning_no_tags_means_all_final():
    assert final_answer_text("just \\boxed{5}") == "just \\boxed{5}"


def test_prefilled_open_tag_close_only():
    # chat templates may pre-fill the opening tag, so the completion only has the close tag
    assert final_answer_text("reasoning...</think>\\boxed{9}") == "\\boxed{9}"


def test_custom_tags():
    fmt = ReasoningFormat("<R>", "</R>")
    assert final_answer_text("<R>x</R>\\boxed{1}", fmt) == "\\boxed{1}"


def test_last_close_tag_wins():
    assert final_answer_text("<think>a</think>mid</think>\\boxed{2}") == "\\boxed{2}"


def test_normalize_choice_accepts_clean_forms():
    for s in ["B", "b", "(B)", "B.", r"\text{B}", r"\textbf{(C)}", "$D$", "A. forty two", "(E) none"]:
        assert normalize_choice(s) is not None, s
    assert normalize_choice("(B)") == "B"
    assert normalize_choice("A. forty two") == "A"


def test_normalize_choice_rejects_sloppy_forms():
    for s in ["B and C", "the answer is B", "", "42", "F", "BC"]:
        assert normalize_choice(s) is None, s


def test_extract_choice_uses_last_box():
    assert extract_choice(r"maybe \boxed{A} no wait \boxed{C}") == "C"
    assert extract_choice("no box") is None


def test_gsm8k_gold():
    assert extract_gsm8k_gold("Natalia sold 48/2 = <<48/2=24>>24...\n#### 72") == "72"
    assert extract_gsm8k_gold("blah\n#### 1,234") == "1234"


def test_prefilled_open_tag_makes_untagged_text_an_unfinished_thought():
    raw = ReasoningFormat(prefilled=True)
    assert split_reasoning("still thinking \\boxed{7}", raw) == ("still thinking \\boxed{7}", "", False)
    assert split_reasoning("done</think>\\boxed{7}", raw) == ("done", "\\boxed{7}", True)
    assert split_reasoning("\\boxed{7}") == ("", "\\boxed{7}", True)      # a server that strips the thinking
