"""Prompt construction. One place so SFT, GRPO and evaluation see identical prompts."""
from __future__ import annotations

MATH_SUFFIX = "\n\nPlease reason step by step, and put your final answer within \\boxed{}."
CHOICE_SUFFIX = (
    "\n\nSelect the single best option and put only its letter within \\boxed{}, "
    "for example \\boxed{B}."
)
LETTERS = "ABCDE"


def format_question(ex: dict) -> str:
    if ex["kind"] == "choice":
        opts = "\n".join(f"{LETTERS[i]}. {c}" for i, c in enumerate(ex["choices"]))
        return f"{ex['problem']}\n\n{opts}{CHOICE_SUFFIX}"
    return f"{ex['problem']}{MATH_SUFFIX}"


def build_messages(ex: dict) -> list[dict]:
    return [{"role": "user", "content": format_question(ex)}]
