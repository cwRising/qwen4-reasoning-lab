"""Reward functions for TRL (GRPO / AsyncGRPO).

TRL calls each reward as ``f(prompts=..., completions=..., completion_ids=..., **dataset_columns)`` and expects one
float per completion. Dataset columns used here: ``answer``, ``kind`` and, when shorter answers are the target, ``answer_cap``.

Design (anti reward-hacking):
  * correctness is 1.0 / 0.0 from a rule-based verifier - no partial credit for 'close' answers;
  * a completion whose thinking never closed (truncated) gets 0 on both rewards;
  * with ``answer_cap``, a right answer longer than that many tokens is worth as much as a wrong one;
  * the format reward is small (weight 0.1 in configs/grpo.yaml) so it cannot dominate.

The second rule needs care. Depending on the tokenizer, TRL either parses a completion into a message with separate
``reasoning_content`` and ``content``, or decodes it with special tokens skipped - and with Qwen4's own tokenizer
that drops ``</think>``, so a half-finished thought looks exactly like a final answer and a \\boxed{} guess inside it
would be rewarded. The token ids still know: pass ``close_token_id`` (the id of ``</think>``) and a completion that
never produced it scores 0, however it was decoded.

The rewards are instances of a module-level class, not closures: AsyncGRPOTrainer pickles them into its rollout process.
"""
from __future__ import annotations

from dataclasses import replace
from typing import Any, Optional, Sequence

from .answers import DEFAULT_FMT, ReasoningFormat, final_answer_text
from .verifiers import format_ok, verify

REASONING_KEYS = ("reasoning_content", "reasoning", "thinking")


def _last_message(completion: Any) -> Any:
    if isinstance(completion, (list, tuple)):
        return completion[-1] if completion else ""
    return completion


def completion_text(completion: Any) -> str:
    last = _last_message(completion)
    if isinstance(last, dict):
        content = last.get("content", "")
        if isinstance(content, list):  # multimodal-style content parts
            content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
        return str(content or "")
    return last if isinstance(last, str) else str(last or "")


def graded_text(completion: Any, fmt: ReasoningFormat = DEFAULT_FMT) -> str:
    """The final answer to grade, or "" when the thinking never finished."""
    last = _last_message(completion)
    if isinstance(last, dict) and any(last.get(k) for k in REASONING_KEYS):
        return completion_text(completion).strip()  # already parsed: an unfinished thought leaves content empty
    return final_answer_text(completion_text(completion), fmt)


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


class VerifierReward:
    """`weight` if the finished answer passes the rule, else 0.0. what: "correctness" or "format"."""

    def __init__(self, what: str, fmt: ReasoningFormat = DEFAULT_FMT, weight: float = 1.0,
                 close_token_id: Optional[int] = None):
        if what not in ("correctness", "format"):
            raise ValueError(f"unknown reward: {what!r}")
        self.what, self.fmt, self.weight, self.close_token_id = what, fmt, float(weight), close_token_id
        self.__name__ = f"{what}_reward"  # TRL logs it as rewards/<name>/mean

    def __call__(self, prompts=None, completions=None, answer=None, kind=None, completion_ids=None, answer_cap=None,
                 **kwargs) -> list[float]:
        comps = _as_list("completions", completions)
        n = len(comps)
        kinds = _kinds(kind, n)
        golds = _checked_column("answer", answer, n) if self.what == "correctness" else [None] * n
        fmt, finished = self.fmt, [True] * n
        if self.close_token_id is not None and completion_ids is not None:
            finished = [self.close_token_id in ids for ids in _checked_column("completion_ids", completion_ids, n)]
            fmt = replace(fmt, prefilled=False)  # the ids settle it; text without tags is then a parsed answer
        if answer_cap is not None and self.what == "correctness":
            ids = _checked_column("completion_ids", completion_ids, n)
            finished = [done and len(i) <= cap for done, i, cap in zip(finished, ids, _checked_column("answer_cap", answer_cap, n))]
        out = []
        for comp, gold, k, done in zip(comps, golds, kinds, finished):
            final = graded_text(comp, fmt) if done else ""
            ok = bool(final) and (verify(final, str(gold), k) if self.what == "correctness" else format_ok(final, k))
            out.append(self.weight if ok else 0.0)
        return out


def make_rewards(fmt: ReasoningFormat = DEFAULT_FMT, weights: Sequence[float] = (1.0, 1.0),
                 close_token_id: Optional[int] = None) -> tuple[VerifierReward, VerifierReward]:
    """Build (correctness_reward, format_reward) for one reasoning format."""
    return (VerifierReward("correctness", fmt, weights[0], close_token_id),
            VerifierReward("format", fmt, weights[1], close_token_id))


correctness_reward, format_reward = make_rewards()
