"""Answer extraction: reasoning-block splitting, \\boxed{} parsing, gold extraction.

Everything here is pure Python so it can be unit-tested without a GPU.

Reasoning delimiters, confirmed on Qwen4's real chat template (scripts/check_template.py): thinking sits between
<think> and </think>, and the generation prompt already ENDS with <think>. Raw model output therefore never
contains the opening tag, and output without a closing tag is an unfinished thought, not a final answer. Servers
with a reasoning parser (vLLM, llama.cpp, hosted APIs) strip the thinking instead, and then text without tags IS
the final answer. `ReasoningFormat.prefilled` says which of the two a piece of text is.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterator, Optional


@dataclass(frozen=True)
class ReasoningFormat:
    open_tag: str = "<think>"
    close_tag: str = "</think>"
    prefilled: bool = False  # True for RAW output of a template whose prompt ends with the opening tag (Qwen4)


DEFAULT_FMT = ReasoningFormat()


def split_reasoning(text: str, fmt: ReasoningFormat = DEFAULT_FMT) -> tuple[str, str, bool]:
    """Split a completion into (reasoning, final_answer_text, complete).

    * close tag present  -> text after the LAST close tag is the final answer.
    * only open tag      -> thinking never finished (truncated): complete=False.
    * no tags at all     -> whole text is the final answer (a reasoning parser already stripped the
                            thinking, or thinking was off) - unless fmt.prefilled, where it is raw
                            output whose thinking never finished: complete=False.
    """
    if fmt.close_tag in text:
        head, _, tail = text.rpartition(fmt.close_tag)
        reasoning = head.split(fmt.open_tag, 1)[1] if fmt.open_tag in head else head
        return reasoning.strip(), tail.strip(), True
    if fmt.open_tag in text:
        return text.split(fmt.open_tag, 1)[1].strip(), "", False
    if fmt.prefilled:
        return text.strip(), "", False
    return "", text.strip(), True


def final_answer_text(text: str, fmt: ReasoningFormat = DEFAULT_FMT) -> str:
    """Text the grader should look at. Empty string if thinking was truncated."""
    _, final, complete = split_reasoning(text, fmt)
    return final if complete else ""


_BOXED_RE = re.compile(r"\\(?:boxed|fbox)\s*\{")


def iter_boxed(text: str) -> Iterator[str]:
    """Yield the contents of every \\boxed{...}, with proper brace matching.

    Escaped braces (\\{ and \\}, e.g. set notation) are literal characters,
    not grouping, so they do not change the depth; an escaped backslash
    (\\\\) leaves a following brace as grouping, as in LaTeX.
    """
    for m in _BOXED_RE.finditer(text):
        start = m.end()
        depth, i = 1, start
        while i < len(text) and depth:
            c = text[i]
            if c == "\\":
                i += 2  # skip the escaped character, whatever it is
                continue
            if c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
            i += 1
        if depth == 0:
            yield text[start : i - 1]


def last_boxed(text: str) -> Optional[str]:
    items = list(iter_boxed(text))
    return items[-1] if items else None


def count_boxed(text: str) -> int:
    return sum(1 for _ in iter_boxed(text))


_TEXT_WRAP = re.compile(r"\\(?:text|textbf|mathrm|mathbf)\s*\{([^{}]*)\}")
_CHOICE_SHORT = re.compile(r"\(?([A-Ea-e])\)?\.?")
_CHOICE_LONG = re.compile(r"\(?([A-E])(?:\)|\.|:)\s*\S.*", re.S)


def normalize_choice(s: str) -> Optional[str]:
    """Map '\\text{(B)}', 'B.', 'b', 'B. 42' -> 'B'. Returns None if not a clean choice.

    Deliberately strict: 'B and C' or 'the answer is B' are NOT accepted.
    """
    s = _TEXT_WRAP.sub(r"\1", s).strip().strip("$").strip()
    m = _CHOICE_SHORT.fullmatch(s)
    if m:
        return m.group(1).upper()
    m = _CHOICE_LONG.fullmatch(s)
    if m:
        return m.group(1).upper()
    return None


def extract_choice(final_text: str) -> Optional[str]:
    boxed = last_boxed(final_text)
    return normalize_choice(boxed) if boxed is not None else None


def extract_gsm8k_gold(answer_field: str) -> str:
    """GSM8K stores the gold after '####', possibly with thousands separators."""
    return answer_field.split("####")[-1].strip().replace(",", "")
