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


def _kinds(kind: Optional[Sequence[str]], n: int) -> list[str]:
    return list(kind) if kind is not None else ["math"] * n


def make_rewards(fmt: ReasoningFormat = DEFAULT_FMT):
    """Build (correctness_reward, format_reward) bound to a reasoning delimiter format."""

    def correctness_reward(prompts=None, completions=None, answer=None, kind=None, **kwargs) -> list[float]:
        kinds = _kinds(kind, len(completions))
        out = []
        for c, a, k in zip(completions, answer, kinds):
            final = final_answer_text(completion_text(c), fmt)
            out.append(1.0 if final and verify(final, str(a), k) else 0.0)
        return out

    def format_reward(prompts=None, completions=None, kind=None, **kwargs) -> list[float]:
        kinds = _kinds(kind, len(completions))
        out = []
        for c, k in zip(completions, kinds):
            final = final_answer_text(completion_text(c), fmt)
            out.append(1.0 if final and format_ok(final, k) else 0.0)
        return out

    return correctness_reward, format_reward


correctness_reward, format_reward = make_rewards()
