"""Dataset normalisation, de-duplication, decontamination and stratified splitting.

Unified schema (superset of the one in the original plan):
    id, source, category, difficulty, kind ("math"|"choice"), problem, choices (list|None),
    answer (gold, machine-checkable), solution (reference text or None), verified (bool)

`verified` means: the gold answer was parsed into a machine-checkable form from the
dataset's own label. It does NOT certify the label itself is error-free.

Split policy (differs from a pooled random 8k/1k/1k split on purpose):
  * train / val are drawn ONLY from official *train* splits;
  * test = the official test sets, kept separate per benchmark, so numbers stay
    comparable with published results and nothing from test can leak into training;
  * train rows that overlap any test problem (exact or n-gram) are dropped.
"""
from __future__ import annotations

import hashlib
import random
import re
from collections import defaultdict
from typing import Callable, Iterable, Optional

from .answers import extract_gsm8k_gold, last_boxed
from .fastngram import overlap_flags
from .prompts import LETTERS, build_messages


def make_example(*, id, source, category, difficulty, kind, problem, answer,
                 choices=None, solution=None) -> dict:
    assert kind in ("math", "choice")
    if kind == "choice":
        assert choices and 2 <= len(choices) <= len(LETTERS), "choice items need 2-5 options"
    return {
        "id": id, "source": source, "category": category, "difficulty": difficulty,
        "kind": kind, "problem": problem.strip(), "choices": choices,
        "answer": str(answer).strip(), "solution": solution, "verified": True,
    }


def _slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(s).lower()).strip("_") or "unknown"


# ---------------------------------------------------------------- normalisers
def norm_gsm8k(row: dict, idx: int, split: str) -> Optional[dict]:
    gold = extract_gsm8k_gold(row["answer"])
    if not gold:
        return None
    return make_example(id=f"gsm8k-{split}-{idx}", source="gsm8k", category="word_problem",
                        difficulty="grade_school", kind="math", problem=row["question"],
                        answer=gold, solution=row["answer"])


def norm_math(row: dict, idx: int, split: str, source: str = "math") -> Optional[dict]:
    """MATH-style row with fields problem / solution / level / type."""
    gold = last_boxed(row["solution"])
    if not gold:
        return None
    return make_example(id=f"{source}-{split}-{idx}", source=source,
                        category=_slug(row.get("type", "unknown")),
                        difficulty=_slug(row.get("level", "unknown")), kind="math",
                        problem=row["problem"], answer=gold, solution=row["solution"])


def norm_math500(row: dict, idx: int) -> Optional[dict]:
    """HuggingFaceH4/MATH-500 row: problem / solution / answer / subject / level / unique_id."""
    if not str(row.get("answer", "")).strip():
        return None
    return make_example(id=f"math500-{row.get('unique_id', idx)}", source="math500",
                        category=_slug(row.get("subject", "unknown")),
                        difficulty=f"level_{row.get('level', 'unknown')}", kind="math",
                        problem=row["problem"], answer=row["answer"], solution=row.get("solution"))


def norm_arc(row: dict, idx: int, split: str) -> Optional[dict]:
    labels = [str(label).strip() for label in row["choices"]["label"]]
    texts = list(row["choices"]["text"])
    key = str(row["answerKey"]).strip()
    # A label/text length mismatch can map the key past the last choice, and
    # duplicate labels make the gold ambiguous; drop such rows (returning
    # None) instead of emitting a corrupt example or crashing the batch.
    if (len(labels) != len(texts) or not (2 <= len(texts) <= len(LETTERS))
            or len(set(labels)) != len(labels) or key not in labels
            or any(not isinstance(t, str) or not t.strip() for t in texts)):
        return None
    return make_example(id=f"arc-{split}-{row.get('id', idx)}", source="arc",
                        category="science_mc", difficulty="challenge", kind="choice",
                        problem=row["question"], choices=texts, answer=LETTERS[labels.index(key)])


def norm_logiqa(row: dict, idx: int, split: str) -> Optional[dict]:
    if isinstance(row["options"], (str, bytes)):
        return None  # a bare string would be split into per-character options
    opts = list(row["options"])
    gold = row["correct_option"]
    # bool is an int subclass (True would silently become option B), and
    # fewer than 2 options must drop the row, not trip make_example's assert.
    if (isinstance(gold, bool) or not isinstance(gold, int)
            or not (2 <= len(opts) <= len(LETTERS)) or not (0 <= gold < len(opts))
            or any(not isinstance(o, str) or not o.strip() for o in opts)):
        return None
    problem = f"{row['context'].strip()}\n\n{row['query'].strip()}"
    return make_example(id=f"logiqa-{split}-{idx}", source="logiqa", category="logical_mc",
                        difficulty="exam", kind="choice", problem=problem, choices=opts,
                        answer=LETTERS[gold])


# ------------------------------------------------------- hygiene / splitting
def norm_text(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def text_hash(s: str) -> str:
    return hashlib.sha1(norm_text(s).encode("utf-8")).hexdigest()


def dedupe(rows: Iterable[dict]) -> tuple[list[dict], int]:
    seen, out, dropped = set(), [], 0
    for r in rows:
        h = text_hash(r["problem"])
        if h in seen:
            dropped += 1
            continue
        seen.add(h)
        out.append(r)
    return out, dropped


def decontaminate(train: list[dict], test_sets: dict[str, list[dict]], n: int = 13,
                  prefer_native: bool = True) -> tuple[list[dict], int]:
    """Drop train rows sharing an exact problem hash or any word n-gram with a test problem.

    Problems shorter than n words can only match exactly (they have no n-grams). The n-gram part runs
    in C++ when scripts/build_native.sh has been run (see fastngram.py), otherwise in pure Python.
    """
    test_rows = [r for rows in test_sets.values() for r in rows]
    test_hashes = {text_hash(r["problem"]) for r in test_rows}
    flags = overlap_flags([norm_text(r["problem"]) for r in test_rows],
                          [norm_text(r["problem"]) for r in train], n, prefer_native=prefer_native)
    kept, dropped = [], 0
    for r, hit in zip(train, flags):
        if hit or text_hash(r["problem"]) in test_hashes:
            dropped += 1
        else:
            kept.append(r)
    return kept, dropped


def overlap_report(train: list[dict], test_sets: dict[str, list[dict]], n: int = 13) -> dict:
    """Which train rows `decontaminate` would drop, and why: ids, exact repeats of a test problem, rows that only
    share an n-gram, and the count per test set (a row can overlap more than one)."""
    texts = [norm_text(r["problem"]) for r in train]
    hashes = [text_hash(r["problem"]) for r in train]
    hit, exact, by_set = [False] * len(train), [False] * len(train), {}
    for name, rows in test_sets.items():
        test_hashes = {text_hash(r["problem"]) for r in rows}
        flags = overlap_flags([norm_text(r["problem"]) for r in rows], texts, n)
        found = 0
        for i, (h, flag) in enumerate(zip(hashes, flags)):
            same = h in test_hashes
            exact[i] |= same
            if same or flag:
                hit[i] = True
                found += 1
        if found:
            by_set[name] = found
    return {"ids": [r["id"] for r, x in zip(train, hit) if x], "exact": sum(exact),
            "ngram_only": sum(hit) - sum(exact), "by_test_set": by_set}


def _check_count(name: str, value: int) -> None:
    # bool is an int subclass (True would silently mean 1), and a negative
    # count slices from the end instead of failing, corrupting the split.
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative int, got {value!r}")


def stratified_sample(rows: list[dict], k: int, key: Callable[[dict], str], seed: int) -> list[dict]:
    """Deterministic sample of k rows, proportional per stratum (largest-remainder rounding)."""
    _check_count("k", k)
    rng = random.Random(seed)
    if k >= len(rows):
        out = list(rows)
        rng.shuffle(out)
        return out
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        groups[key(r)].append(r)
    names = sorted(groups)
    for g in names:
        rng.shuffle(groups[g])
    total = len(rows)
    alloc = {g: int(k * len(groups[g]) / total) for g in names}
    rem = k - sum(alloc.values())
    for g in sorted(names, key=lambda g: (-(k * len(groups[g]) / total - alloc[g]), g)):
        if rem == 0:
            break
        if alloc[g] < len(groups[g]):
            alloc[g] += 1
            rem -= 1
    out = [r for g in names for r in groups[g][: alloc[g]]]
    rng.shuffle(out)
    return out


def build_train_val(pools: dict[str, list[dict]], quotas: dict[str, int], val_size: int,
                    seed: int) -> tuple[list[dict], list[dict], dict]:
    """Per-source stratified draw (by category+difficulty), then a per-source val carve-out.

    The val carve-out is proportional per source (largest-remainder rounding,
    so the val total equals val_size exactly when feasible) and always keeps
    at least one train row per drawn source.
    """
    _check_count("val_size", val_size)
    missing = sorted(set(quotas) - set(pools))
    if missing:
        raise ValueError(f"quotas for sources with no pool: {missing}")
    for source, quota in quotas.items():
        _check_count(f"quota[{source!r}]", quota)
    takes = {source: stratified_sample(pools[source], quotas[source],
                                       key=lambda r: f"{r['category']}|{r['difficulty']}",
                                       seed=seed + si)
             for si, source in enumerate(sorted(quotas))}
    total_drawn = sum(len(t) for t in takes.values())
    caps = {s: max(len(t) - 1, 0) for s, t in takes.items()}
    target = min(val_size, sum(caps.values()))
    ideal = {s: (val_size * len(t) / total_drawn if total_drawn else 0.0)
             for s, t in takes.items()}
    n_vals = {s: min(int(ideal[s]), caps[s]) for s in takes}
    remaining = target - sum(n_vals.values())
    order = sorted(takes, key=lambda s: (-(ideal[s] - int(ideal[s])), s))
    while remaining > 0:
        progressed = False
        for s in order:
            if remaining == 0:
                break
            if n_vals[s] < caps[s]:
                n_vals[s] += 1
                remaining -= 1
                progressed = True
        if not progressed:  # unreachable while target <= sum(caps); guard anyway
            break
    train, val, report = [], [], {}
    for source in sorted(quotas):
        take, n_val = takes[source], n_vals[source]
        val += take[:n_val]
        train += take[n_val:]
        report[source] = {"available": len(pools[source]), "requested": quotas[source],
                          "drawn": len(take), "val": n_val, "train": len(take) - n_val}
    rng = random.Random(seed)
    rng.shuffle(train)
    rng.shuffle(val)
    return train, val, report


def to_training_row(ex: dict) -> dict:
    """Row layout consumed by TRL: `prompt` (messages) + columns forwarded to reward functions."""
    return {**ex, "prompt": build_messages(ex)}
