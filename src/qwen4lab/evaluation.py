"""Evaluation core: sampling loop (backend-agnostic), scoring, bootstrap CIs, paired tests."""
from __future__ import annotations

import asyncio
import math
from collections import defaultdict
from numbers import Real
from typing import Awaitable, Callable, Iterable

import numpy as np

from .answers import DEFAULT_FMT, ReasoningFormat, split_reasoning
from .stats import wilson_interval
from .verifiers import format_ok, verify

# chat_fn(messages) -> {"content": str, "finish_reason": str, "completion_tokens": int}
ChatFn = Callable[[list], Awaitable[dict]]


def score_sample(ex: dict, content: str, fmt: ReasoningFormat = DEFAULT_FMT) -> dict:
    _, final, complete = split_reasoning(content, fmt)
    if not complete:
        final = ""  # truncated thinking is never graded
    return {
        "correct": bool(final) and verify(final, ex["answer"], ex["kind"]),
        "format_ok": bool(final) and format_ok(final, ex["kind"]),
        # Only an unclosed reasoning block is truncation. A completed block
        # with an empty final answer (or an empty completion) is a format
        # failure, not truncated thinking, and must not inflate the rate.
        "thinking_truncated": not complete,
    }


def score_response(ex: dict, resp: dict, fmt: ReasoningFormat = DEFAULT_FMT) -> dict:
    """score_sample for a chat_fn response, which may carry the thinking in a separate `reasoning` field.

    With a reasoning parser (vLLM --reasoning-parser, and most hosted APIs) `content` holds no tags, so
    score_sample alone cannot see an unfinished thinking block: thinking that hit the token limit before
    any answer was written must still count as truncated, not as a plain format failure.
    """
    content = resp.get("content") or ""
    s = score_sample(ex, content, fmt)
    if (not s["thinking_truncated"] and resp.get("reasoning") and not content.strip()
            and resp.get("finish_reason") == "length"):
        s["thinking_truncated"] = True
    return s


def is_request_error(rec: dict) -> bool:
    return str(rec.get("finish_reason", "")).startswith("error")


async def run_eval(chat_fn: ChatFn, examples: list[dict], n_samples: int = 1, concurrency: int = 32,
                   fmt: ReasoningFormat = DEFAULT_FMT, skip: set | frozenset = frozenset(),
                   on_record: Callable[[dict], None] | None = None,
                   keep_reasoning: bool = False) -> list[dict]:
    """Sample every (example, sample index) pair not in `skip`; returns the new records only.

    on_record is called with each record as soon as it is scored (e.g. to append it to a file, so an
    interrupted run can be resumed). keep_reasoning stores the separately returned thinking text.
    """
    from .prompts import build_messages

    # Semaphore(0) never releases, so concurrency=0 deadlocks the whole eval
    # instead of failing; n_samples<=0 silently returned [] (range() is empty),
    # which downstream summarize() turns into a KeyError after writing an
    # empty samples file. Bool is an int subclass (True would silently mean 1).
    for name, value in (("n_samples", n_samples), ("concurrency", concurrency)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive int, got {value!r}")
    sem = asyncio.Semaphore(concurrency)

    async def one(ex: dict, s: int) -> dict:
        async with sem:
            try:
                resp = await chat_fn(build_messages(ex))
            except Exception as e:  # keep going; a failed request counts as wrong, loudly
                resp = {"content": "", "finish_reason": f"error:{type(e).__name__}", "completion_tokens": 0}
        rec = {"id": ex["id"], "source": ex["source"], "category": ex["category"],
               "difficulty": ex["difficulty"], "kind": ex["kind"], "answer": ex["answer"],
               "sample": s, "output": resp.get("content") or "", "finish_reason": resp.get("finish_reason"),
               "completion_tokens": resp.get("completion_tokens", 0)}
        for key in ("served_model", "provider"):  # provenance from hosted APIs / routers
            if resp.get(key):
                rec[key] = resp[key]
        if keep_reasoning:
            rec["reasoning"] = resp.get("reasoning") or ""
        rec.update(score_response(ex, resp, fmt))
        if on_record is not None:
            on_record(rec)
        return rec

    return await asyncio.gather(*(one(ex, s) for ex in examples for s in range(n_samples)
                                  if (ex["id"], s) not in skip))


def per_problem_accuracy(records: list[dict]) -> dict[str, float]:
    acc: dict[str, list[float]] = defaultdict(list)
    for r in records:
        acc[r["id"]].append(1.0 if r["correct"] else 0.0)
    return {k: float(np.mean(v)) for k, v in acc.items()}


def bootstrap_ci(values, n_boot: int = 2000, seed: int = 0, alpha: float = 0.05) -> tuple[float, float]:
    # alpha outside (0, 1) silently inverts or collapses the interval
    # (alpha=2 returns lo > hi); n_boot=0 crashes deep inside numpy.
    if isinstance(n_boot, bool) or not isinstance(n_boot, int) or n_boot < 1:
        raise ValueError(f"n_boot must be a positive int, got {n_boot!r}")
    if isinstance(alpha, bool) or not isinstance(alpha, Real) \
            or not math.isfinite(alpha) or not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be a real number in (0, 1), got {alpha!r}")
    v = np.asarray(list(values), dtype=float)
    if v.size == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, v.size, size=(n_boot, v.size))
    means = v[idx].mean(axis=1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def accuracy_ci(per_problem: Iterable[float]) -> tuple[float, float]:
    """95% interval for a benchmark's accuracy: Wilson when every problem is simply right or wrong (one sample each),
    otherwise a bootstrap over problems, because repeated samples of one problem are not independent."""
    v = list(per_problem)
    if v and all(x in (0.0, 1.0) for x in v):
        return wilson_interval(sum(v), len(v))
    return bootstrap_ci(v)


def summarize(records: list[dict]) -> dict:
    if not records:
        return {"n_problems": 0}
    per_prob = per_problem_accuracy(records)
    lo, hi = accuracy_ci(per_prob.values())
    by_cat: dict[str, list[float]] = defaultdict(list)
    cat_of = {r["id"]: r["category"] for r in records}
    for pid, a in per_prob.items():
        by_cat[cat_of[pid]].append(a)
    n = len(records)
    return {
        "n_problems": len(per_prob), "n_samples": n,
        "accuracy": float(np.mean(list(per_prob.values()))), "ci95": [lo, hi],
        "format_rate": sum(r["format_ok"] for r in records) / n,
        "truncated_thinking_rate": sum(r["thinking_truncated"] for r in records) / n,
        "length_cutoff_rate": sum(r.get("finish_reason") == "length" for r in records) / n,
        "request_error_rate": sum(is_request_error(r) for r in records) / n,
        "mean_completion_tokens": float(np.mean([r.get("completion_tokens", 0) for r in records])),
        "by_category": {c: {"n": len(v), "accuracy": float(np.mean(v))} for c, v in sorted(by_cat.items())},
    }


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value. b = base-only correct, c = tuned-only correct."""
    # A negative count makes range(k + 1) empty, so mcnemar_exact(-1, 5)
    # returned p=0.0 -- maximally "significant" -- instead of failing.
    for name, value in (("b", b), ("c", c)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"{name} must be a non-negative int, got {value!r}")
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * tail)


def sign_flip_p(diffs, n_draws: int = 20000, seed: int = 0) -> float:
    """Two-sided paired permutation test: if the models were interchangeable, each problem's difference could as well
    have had the opposite sign. For one sample per problem this is what the exact McNemar test computes exactly."""
    d = np.asarray([x for x in diffs if x != 0], dtype=float)
    if d.size == 0:
        return 1.0
    rng, observed, hits = np.random.default_rng(seed), abs(d.sum()), 0
    for start in range(0, n_draws, 2000):
        signs = rng.integers(0, 2, size=(min(2000, n_draws - start), d.size)) * 2 - 1
        hits += int((np.abs(signs @ d) >= observed - 1e-9).sum())
    return (hits + 1) / (n_draws + 1)


def paired_compare(base: list[dict], tuned: list[dict], n_boot: int = 5000, seed: int = 0) -> dict:
    """Paired comparison on the problems both runs answered (per-problem mean correctness).

    p: exact McNemar for one sample per problem; with several samples, a sign-flip permutation test on the per-problem
    differences, which uses their size and not just their direction."""
    a, b = per_problem_accuracy(base), per_problem_accuracy(tuned)
    ids = sorted(set(a) & set(b))
    if not ids:
        raise ValueError("no overlapping problem ids between the two runs")
    da = np.array([b[i] - a[i] for i in ids])
    lo, hi = bootstrap_ci(da, n_boot=n_boot, seed=seed)
    only_base = sum(1 for i in ids if a[i] > b[i])
    only_tuned = sum(1 for i in ids if b[i] > a[i])
    one_sample = all(float(x) in (-1.0, 0.0, 1.0) for x in da)
    p = mcnemar_exact(only_base, only_tuned) if one_sample else sign_flip_p(da, seed=seed)
    return {
        "p": p, "test": "exact McNemar" if one_sample else "sign-flip permutation",
        "n_problems": len(ids),
        "base_accuracy": float(np.mean([a[i] for i in ids])),
        "tuned_accuracy": float(np.mean([b[i] for i in ids])),
        "diff": float(da.mean()), "diff_ci95": [lo, hi],
        "base_only_correct": only_base, "tuned_only_correct": only_tuned,
        "mcnemar_p": mcnemar_exact(only_base, only_tuned),
    }
