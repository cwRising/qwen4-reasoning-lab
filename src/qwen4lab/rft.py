"""Rejection-sampling fine-tuning (RFT) data: keep only samples the rule-based verifier accepts.

Why not SFT on the datasets' own solutions?  ARC and LogiQA ship *no* rationale (only a label),
and GSM8K/MATH solutions are far terser than this model's native reasoning. SFT on them would
teach a thinking model to skip or shorten its reasoning. Self-generated, verified traces stay
on-policy and cannot change the reasoning style - they only reinforce what is already correct.
"""
from __future__ import annotations

import math
import random
from collections import defaultdict
from numbers import Real

from .prompts import build_messages


def pass_rates(samples: list[dict]) -> dict[str, float]:
    """Share of each problem's samples that are correct."""
    by_id: dict[str, list[bool]] = defaultdict(list)
    for s in samples:
        by_id[s["id"]].append(bool(s["correct"]))
    return {pid: sum(ok) / len(ok) for pid, ok in by_id.items()}


def grpo_prompt_ids(rates: dict[str, float]) -> set[str]:
    """Problems solved sometimes: the only ones whose groups of samples carry a relative reward."""
    return {pid for pid, rate in rates.items() if 0 < rate < 1}


def answer_caps(samples: list[dict]) -> dict[str, int]:
    """Median length, in tokens, of the right answers to each source's problems."""
    lengths: dict[str, list[int]] = defaultdict(list)
    for s in samples:
        if s["correct"]:
            lengths[s["source"]].append(s["completion_tokens"])
    return {source: sorted(n)[(len(n) - 1) // 2] for source, n in sorted(lengths.items())}


def within_caps(records: list[dict], caps: dict[str, int]) -> list[dict]:
    """The same records when length is the target: an answer longer than its source's cap no longer counts as right."""
    return [r | {"correct": r["correct"] and r["completion_tokens"] <= caps["math" if r["source"] == "math500" else r["source"]]}
            for r in records]


def select_rft(samples: list[dict], max_per_problem: int = 1, max_pass_rate: float = 1.0,
               seed: int = 0, rates: dict[str, float] | None = None, thinking: bool = True) -> list[dict]:
    """samples: records of evaluation.run_eval, with their reasoning kept if they were written with `thinking` on.

    * only correct + well-formatted + non-truncated samples are eligible;
    * problems solved in more than `max_pass_rate` of attempts are skipped (little to learn from). `rates` gives the
      pass rates of the mode being trained when the samples come from another one;
    * up to `max_per_problem` eligible samples are drawn at random (not 'shortest', which would bias
      the tuned model toward shorter thinking).
    """
    # A negative cap slices from the end (ok[:-1] keeps almost everything)
    # instead of failing, and bool is an int subclass (True would mean 1).
    if isinstance(max_per_problem, bool) or not isinstance(max_per_problem, int) or max_per_problem < 0:
        raise ValueError(f"max_per_problem must be a non-negative int, got {max_per_problem!r}")
    # NaN compares False against every pass rate, silently disabling the
    # trivial-problem skip; a rate outside [0, 1] is a caller bug, not a policy.
    if isinstance(max_pass_rate, bool) or not isinstance(max_pass_rate, Real) \
            or not math.isfinite(max_pass_rate) or not 0.0 <= max_pass_rate <= 1.0:
        raise ValueError(f"max_pass_rate must be a real number in [0, 1], got {max_pass_rate!r}")
    rng = random.Random(seed)
    by_id: dict[str, list[dict]] = defaultdict(list)
    for s in samples:
        by_id[s["id"]].append(s)
    rates = pass_rates(samples) if rates is None else rates
    out = []
    for pid in sorted(by_id):
        group = by_id[pid]
        if rates[pid] > max_pass_rate:
            continue
        ok = [s for s in group if s["correct"] and s["format_ok"] and not s["thinking_truncated"]
              and s.get("finish_reason") == "stop" and (s.get("reasoning") or not thinking)]
        rng.shuffle(ok)
        out += ok[:max_per_problem]
    return out


def to_sft_row(ex: dict, sample: dict, think: bool = True) -> dict:
    """TRL prompt-completion (conversational) row; loss is computed on the completion only.

    think=False teaches the direct mode: the verified answer alone, under a prompt rendered with
    reasoning_effort=off (which already contains the empty <think></think>).

    The thinking goes into `reasoning_content`, never into `content`: Qwen4's chat template writes
    <think>{reasoning_content}</think>{content} itself, so tags inside `content` would train the model on
    <think></think><think>...</think>, a shape it must never produce.
    """
    answer = {"role": "assistant", "content": sample["output"].strip()}
    if think:
        answer["reasoning_content"] = sample["reasoning"].strip()
    return {"id": ex["id"], "source": ex["source"], "prompt": build_messages(ex), "completion": [answer],
            "chat_template_kwargs": {"reasoning_effort": "high" if think else "off"}}
