"""Reward functions for TRL (GRPO / AsyncGRPO).

TRL calls each reward function as ``f(prompts=..., completions=..., **dataset_columns)``
and expects one float per completion. Dataset columns used here: ``answer`` and ``kind``.
Completions may be plain strings or conversational ``[{"role": "assistant", "content": ...}]``.

Design (anti reward-hacking):
  * correctness is 1.0 / 0.0 from a rule-based verifier - no partial credit for 'close' answers;
  * a completion whose thinking never closed (truncated) gets 0 on both rewards;
  * the format reward is small (weight 0.1 in configs/grpo.yaml) so it cannot dominate.
"""
from __future__ import annotations

from typing import Any, Optional, Sequence

from .answers import DEFAULT_FMT, ReasoningFormat, final_answer_text
from .verifiers import format_ok, verify


def completion_text(completion: Any) -> str:
    if isinstance(completion, str):
        return completion
    if isinstance(completion, (list, tuple)) and completion:
        last = completion[-1]
        content = last.get("content", "") if isinstance(last, dict) else str(last)
        if isinstance(content, list):  # multimodal-style content parts
            content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
        return content or ""
    if isinstance(completion, dict):
        return str(completion.get("content", ""))
    return ""


def _as_list(name: str, value: Any) -> list:
    if value is None:
        raise ValueError(f"{name} is required (got None); TRL must pass one entry per completion")
    if isinstance(value, (str, bytes)):
        raise TypeError(f"{name} must be a sequence with one entry per completion, not a single string")
    return list(value)


def _checked_column(name: str, value: Any, n: int) -> list:
    column = _as_list(name, value)
    if len(column) != n:
        raise ValueError(
            f"{name} has {len(column)} entries for {n} completions; "
            "lengths must match so rewards stay aligned with completions"
        )
    return column


def _kinds(kind: Optional[Sequence[str]], n: int) -> list[str]:
    return ["math"] * n if kind is None else _checked_column("kind", kind, n)


def make_rewards(fmt: ReasoningFormat = DEFAULT_FMT):
    """Build (correctness_reward, format_reward) bound to a reasoning delimiter format."""

    def correctness_reward(prompts=None, completions=None, answer=None, kind=None, **kwargs) -> list[float]:
        comps = _as_list("completions", completions)
        answers = _checked_column("answer", answer, len(comps))
        kinds = _kinds(kind, len(comps))
        out = []
        for c, a, k in zip(comps, answers, kinds):
            final = final_answer_text(completion_text(c), fmt)
            out.append(1.0 if final and verify(final, str(a), k) else 0.0)
        return out

    def format_reward(prompts=None, completions=None, kind=None, **kwargs) -> list[float]:
        comps = _as_list("completions", completions)
        kinds = _kinds(kind, len(comps))
        out = []
        for c, k in zip(comps, kinds):
            final = final_answer_text(completion_text(c), fmt)
            out.append(1.0 if final and format_ok(final, k) else 0.0)
        return out

    return correctness_reward, format_reward


correctness_reward, format_reward = make_rewards()
