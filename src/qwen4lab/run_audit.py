"""Publish gate for one evaluate.py run: recompute every published number from the raw samples.

The README protocol says a run is published only once its request-error rate is 0, all four
benchmarks are reported, and every number carries provenance. Nothing enforced that: a stale
summary.json, a truncated samples file, a resumed run that quietly dropped a benchmark, or a
hand-edited accuracy would flow straight into the README table. This module is the check that
stands between a run directory and publication:

    report = audit_run("results/baseline-gpu", data_dir="data/processed")
    assert report.publishable, report.render()

It verifies, per benchmark: the samples file exists and parses; every problem has exactly the
requested sample indices with no duplicates; problem metadata is consistent across samples;
every field of summary.json (accuracy, CI, rates, mean tokens, per-category numbers, served
model / provider counts) equals a recomputation from the raw records; the scoring invariants
hold (a correct answer is well-formed, truncated thinking is never scored); and, when a data
directory is given, the sample ids and gold answers match the eval files whose sha256 the
provenance recorded. It also refuses partial (--limit) runs and runs with request errors, and
scans the summary for leaked credentials. With a `regrade` callable it re-scores every stored
output, so a flipped `correct` flag is caught even if the summary was edited to match.

Bad run content never raises: problems are collected as issues so one audit reports everything
wrong at once, including a regrade callable that crashes on a record.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Optional
from urllib.parse import parse_qsl, urlsplit

from .stats import wilson_interval

DEFAULT_SETS = ("gsm8k", "math500", "arc_challenge", "logiqa")

# Fields scripts/evaluate.py writes per record (qwen4lab.evaluation.run_eval).
RECORD_FIELDS = ("id", "source", "category", "difficulty", "kind", "answer", "sample",
                 "output", "finish_reason", "completion_tokens",
                 "correct", "format_ok", "thinking_truncated")
# Fields qwen4lab.evaluation.summarize writes per benchmark (for a non-empty run).
SUMMARY_FIELDS = ("n_problems", "n_samples", "accuracy", "ci95", "format_rate",
                  "truncated_thinking_rate", "length_cutoff_rate", "request_error_rate",
                  "mean_completion_tokens", "by_category")
RATE_FIELDS = ("accuracy", "format_rate", "truncated_thinking_rate",
               "length_cutoff_rate", "request_error_rate")

_SECRET_PATTERNS = (re.compile(r"\bsk-[A-Za-z0-9_-]{16,}\b"),
                    re.compile(r"\bBearer\s+[A-Za-z0-9._-]{16,}"))
_SECRET_QUERY_KEYS = {"api_key", "apikey", "key", "token", "access_token", "secret", "password"}
_SHA256 = re.compile(r"^[0-9a-f]{64}$")


@dataclass
class Issue:
    level: str            # "error" blocks publication; "warning" does not (unless strict)
    code: str             # stable machine-readable code, e.g. "summary_mismatch"
    message: str
    set_name: Optional[str] = None

    def to_dict(self) -> dict:
        return {"level": self.level, "code": self.code, "set": self.set_name, "message": self.message}


@dataclass
class AuditReport:
    run_dir: str
    issues: list = field(default_factory=list)
    recomputed: dict = field(default_factory=dict)   # set name -> recomputed summary fields

    @property
    def errors(self) -> list:
        return [i for i in self.issues if i.level == "error"]

    @property
    def warnings(self) -> list:
        return [i for i in self.issues if i.level == "warning"]

    @property
    def publishable(self) -> bool:
        return not self.errors

    @property
    def ok(self) -> bool:
        return self.publishable

    def codes(self) -> set:
        return {i.code for i in self.issues}

    def to_dict(self) -> dict:
        return {"run_dir": self.run_dir, "publishable": self.publishable,
                "errors": [i.to_dict() for i in self.errors],
                "warnings": [i.to_dict() for i in self.warnings],
                "recomputed": self.recomputed}

    def render(self, max_issues: int = 50) -> str:
        head = (f"{'PUBLISHABLE' if self.publishable else 'NOT PUBLISHABLE'}: {self.run_dir} "
                f"({len(self.errors)} error(s), {len(self.warnings)} warning(s))")
        lines = [head]
        for name in sorted(self.recomputed):
            r = self.recomputed[name]
            if r.get("n_problems"):
                lines.append(f"  {name:14s} problems={r['n_problems']} samples={r['n_samples']} "
                             f"acc={r['accuracy']:.4f} errors={r['request_error_rate']:.4f}")
        for issue in self.issues[:max_issues]:
            where = f"[{issue.set_name}] " if issue.set_name else ""
            lines.append(f"  {issue.level.upper()} {where}{issue.code}: {issue.message}")
        if len(self.issues) > max_issues:
            lines.append(f"  ... and {len(self.issues) - max_issues} more issue(s)")
        return "\n".join(lines)


def is_request_error(rec: dict) -> bool:
    return str(rec.get("finish_reason", "")).startswith("error")


def bootstrap_ci(values: Iterable[float], n_boot: int = 2000, seed: int = 0,
                 alpha: float = 0.05) -> Optional[tuple]:
    """The same bootstrap qwen4lab.evaluation.summarize uses, so the CI can be checked exactly.

    Returns None when numpy is unavailable (the caller then warns instead of failing: the CI is
    the one number that cannot be recomputed with the standard library alone, because it depends
    on numpy's PCG64 stream)."""
    try:
        import numpy as np
    except Exception:
        return None
    v = np.asarray(list(values), dtype=float)
    if v.size == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, v.size, size=(n_boot, v.size))
    means = v[idx].mean(axis=1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def recompute_summary(records: list) -> dict:
    """summarize() recomputed from raw records, plus served-model/provider counts.

    Accuracy is the mean of per-problem means (each problem weighs equally however many
    samples it has), matching qwen4lab.evaluation.summarize."""
    if not records:
        return {"n_problems": 0, "n_samples": 0}
    per_problem: dict = defaultdict(list)
    category_of: dict = {}
    for r in records:
        per_problem[r["id"]].append(1.0 if r["correct"] else 0.0)
        category_of[r["id"]] = r["category"]
    accuracies = {pid: sum(v) / len(v) for pid, v in per_problem.items()}
    by_category: dict = defaultdict(list)
    for pid, acc in accuracies.items():
        by_category[category_of[pid]].append(acc)
    n = len(records)
    out = {
        "n_problems": len(per_problem),
        "n_samples": n,
        "accuracy": sum(accuracies.values()) / len(accuracies),
        "format_rate": sum(1 for r in records if r["format_ok"]) / n,
        "truncated_thinking_rate": sum(1 for r in records if r["thinking_truncated"]) / n,
        "length_cutoff_rate": sum(1 for r in records if r.get("finish_reason") == "length") / n,
        "request_error_rate": sum(1 for r in records if is_request_error(r)) / n,
        "mean_completion_tokens": sum(float(r.get("completion_tokens", 0)) for r in records) / n,
        "by_category": {c: {"n": len(v), "accuracy": sum(v) / len(v)}
                        for c, v in sorted(by_category.items())},
    }
    # The rule of evaluation.accuracy_ci: Wilson for right-or-wrong problems, else a bootstrap over problems.
    if all(a in (0.0, 1.0) for a in accuracies.values()):
        ci = wilson_interval(sum(accuracies.values()), len(accuracies))
    else:
        ci = bootstrap_ci(accuracies.values())
    if ci is not None:
        out["ci95"] = [ci[0], ci[1]]
    for key in ("served_model", "provider"):
        counts = Counter(r[key] for r in records if r.get(key))
        if counts:
            out[f"{key}_counts"] = dict(counts.most_common())
    return out


class _Collector:
    def __init__(self, strict: bool):
        self.issues: list = []
        self.strict = strict

    def error(self, code, message, set_name=None):
        self.issues.append(Issue("error", code, message, set_name))

    def warn(self, code, message, set_name=None):
        # --strict promotes every warning to a publication blocker.
        self.issues.append(Issue("error" if self.strict else "warning", code, message, set_name))


def _is_number(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _close(a, b, tol) -> bool:
    return _is_number(a) and _is_number(b) and math.isclose(a, b, rel_tol=tol, abs_tol=tol)


def _load_json(path: Path, col: _Collector, code_prefix: str):
    if not path.exists():
        col.error(f"{code_prefix}_missing", f"{path.name} does not exist")
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as e:
        col.error(f"{code_prefix}_invalid_json", f"{path.name} is not valid JSON: {e}")
        return None


def _check_secrets(summary: dict, col: _Collector):
    """A run directory is meant to be committed as written; a leaked key must block that.

    Messages never echo the suspected secret itself."""
    args = summary.get("args") if isinstance(summary.get("args"), dict) else {}
    key = args.get("api_key")
    if key not in (None, "", "<redacted>"):
        col.error("secret_in_summary", "args.api_key is present and not redacted")
    base_url = args.get("base_url")
    if isinstance(base_url, str):
        parts = urlsplit(base_url)
        if parts.username or parts.password:
            col.error("secret_in_summary", "args.base_url embeds credentials")
        leaked = [k for k, _ in parse_qsl(parts.query) if k.lower() in _SECRET_QUERY_KEYS]
        if leaked:
            col.error("secret_in_summary", f"args.base_url query carries {leaked[0]!r}")
    text = json.dumps(summary)
    if any(p.search(text) for p in _SECRET_PATTERNS):
        col.error("secret_in_summary", "summary.json contains a credential-shaped string")


def _check_args(summary: dict, col: _Collector, expected_sets, allow_partial: bool):
    args = summary.get("args")
    if not isinstance(args, dict):
        col.error("args_missing", "summary.json has no args object")
        return {}
    for name in ("model", "base_url"):
        if not isinstance(args.get(name), str) or not args[name]:
            col.error("args_bad_type", f"args.{name} must be a non-empty string, got {args.get(name)!r}")
    n = args.get("n_samples")
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        col.error("args_bad_type", f"args.n_samples must be a positive int, got {n!r}")
    limit = args.get("limit", 0)
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 0:
        col.error("args_bad_type", f"args.limit must be a non-negative int, got {limit!r}")
    elif limit and not allow_partial:
        col.error("partial_run",
                  f"args.limit={limit}: a partial run is a smoke test, not a publishable result "
                  "(pass allow_partial/--allow-partial to audit it anyway)")
    for name, lo, hi in (("temperature", 0.0, None), ("top_p", 0.0, 1.0)):
        if name in args and (not _is_number(args[name]) or args[name] < lo
                             or (hi is not None and args[name] > hi) or (name == "top_p" and args[name] == 0)):
            col.error("args_bad_type", f"args.{name}={args[name]!r} is outside its valid range")
    for name in ("max_tokens", "concurrency"):
        if name in args and (isinstance(args[name], bool) or not isinstance(args[name], int)
                             or args[name] < 1):
            col.error("args_bad_type", f"args.{name} must be a positive int, got {args[name]!r}")
    for name in ("reasoning_effort", "extra_body"):
        if name in args and args[name] is not None and not isinstance(args[name], str):
            col.error("args_bad_type", f"args.{name} must be a string, got {type(args[name]).__name__}")
    declared = args.get("sets")
    if declared is not None:
        if not isinstance(declared, list) or not all(isinstance(s, str) for s in declared):
            col.error("args_bad_type", "args.sets must be a list of benchmark names")
        elif len(declared) != len(set(declared)):
            col.error("args_bad_type", f"args.sets repeats a benchmark: {declared}")
        elif set(declared) != set(summary["sets"] if isinstance(summary.get("sets"), dict) else {}):
            col.error("sets_mismatch",
                      f"args.sets {sorted(declared)} != summary sets "
                      f"{sorted(summary['sets']) if isinstance(summary.get('sets'), dict) else '[]'}")
    sets = summary.get("sets")
    if not isinstance(sets, dict) or not sets:
        col.error("sets_missing", "summary.json has no sets object")
        return args
    for name in expected_sets:
        if name not in sets and not allow_partial:
            col.error("missing_set", f"benchmark {name!r} is missing; all of {list(expected_sets)} "
                                     "must be reported (pass allow_partial/--allow-partial for a subset run)",
                      name)
    for name in sets:
        if name not in expected_sets:
            col.warn("unexpected_set", f"benchmark {name!r} is not one of {list(expected_sets)}", name)
    return args


def _check_provenance(summary: dict, col: _Collector, set_names):
    prov = summary.get("provenance")
    if not isinstance(prov, dict):
        col.error("provenance_missing", "summary.json has no provenance object")
        return {}
    hashes = prov.get("data_sha256")
    if not isinstance(hashes, dict):
        col.error("data_hash_missing", "provenance.data_sha256 is missing")
        hashes = {}
    for name in set_names:
        h = hashes.get(name)
        if h is None:
            col.error("data_hash_missing", f"no data_sha256 recorded for {name}", name)
        elif not isinstance(h, str) or not _SHA256.match(h):
            col.error("data_hash_bad_format", f"data_sha256 for {name} is not a sha256 hex digest", name)
    git = prov.get("git") if isinstance(prov.get("git"), dict) else {}
    if not git.get("commit"):
        col.warn("git_commit_missing", "provenance.git.commit is missing; the run cannot be tied to code")
    elif not isinstance(git["commit"], str) or not re.fullmatch(r"[0-9a-f]{7,40}", git["commit"]):
        col.warn("git_commit_bad_format", f"provenance.git.commit {git['commit']!r} is not a commit hash")
    if git.get("dirty"):
        col.warn("git_dirty", "the run was made with uncommitted changes (provenance.git.dirty)")
    started, finished = prov.get("started_utc"), prov.get("finished_utc")
    def parse(ts):
        # fromisoformat only learned the "Z" suffix in Python 3.11; the repo supports 3.10.
        return dt.datetime.fromisoformat(ts.replace("Z", "+00:00") if isinstance(ts, str) else ts)
    try:
        if started and finished and parse(finished) < parse(started):
            col.error("timestamps_reversed", f"finished_utc {finished} is before started_utc {started}")
    except (TypeError, ValueError):
        col.error("timestamps_bad_format", "provenance timestamps are not ISO-8601")
    if not started or not finished:
        col.warn("timestamps_missing", "provenance started_utc/finished_utc incomplete")
    return hashes


def _load_records(run: Path, name: str, col: _Collector) -> Optional[list]:
    path = run / f"samples_{name}.jsonl"
    if not path.exists():
        col.error("samples_missing", f"{path.name} does not exist", name)
        return None
    records = []
    try:
        lines = path.read_text(encoding="utf-8-sig").splitlines()
    except (OSError, UnicodeDecodeError) as e:
        col.error("samples_unreadable", f"{path.name} cannot be read: {e}", name)
        return None
    for lineno, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError as e:
            col.error("samples_invalid_json", f"{path.name}:{lineno} is not valid JSON: {e}", name)
            continue
        if not isinstance(rec, dict):
            col.error("record_not_object", f"{path.name}:{lineno} is not a JSON object", name)
            continue
        records.append(rec)
    return records


def _check_records(records: list, name: str, col: _Collector, n_samples_arg) -> bool:
    """Structural checks; returns True when the records are safe to recompute from."""
    usable = True
    seen: dict = {}
    meta: dict = {}
    indices: dict = defaultdict(list)
    for i, r in enumerate(records):
        missing = [f for f in RECORD_FIELDS if f not in r]
        if missing:
            col.error("record_missing_field", f"record {i} is missing {missing}", name)
            usable = False
            continue
        bad = []
        if isinstance(r["id"], bool) or not isinstance(r["id"], (str, int)) or r["id"] == "":
            bad.append("id")
        for f in ("source", "category", "difficulty"):
            if not isinstance(r[f], str) or not r[f]:
                bad.append(f)
        if r["kind"] not in ("math", "choice"):
            bad.append("kind")
        if isinstance(r["answer"], bool) or not isinstance(r["answer"], (str, int, float)) \
                or (isinstance(r["answer"], float) and not math.isfinite(r["answer"])):
            bad.append("answer")
        if isinstance(r["sample"], bool) or not isinstance(r["sample"], int) or r["sample"] < 0:
            bad.append("sample")
        if not isinstance(r["output"], str):
            bad.append("output")
        if r["finish_reason"] is not None and not isinstance(r["finish_reason"], str):
            bad.append("finish_reason")
        if not _is_number(r["completion_tokens"]) or r["completion_tokens"] < 0:
            bad.append("completion_tokens")
        for f in ("correct", "format_ok", "thinking_truncated"):
            if not isinstance(r[f], bool):   # 1/0 would silently pass sum() checks downstream
                bad.append(f)
        for f in ("served_model", "provider", "reasoning"):
            if f in r and r[f] is not None and not isinstance(r[f], str):
                bad.append(f)
        if bad:
            col.error("record_bad_type", f"record {i} (id={r.get('id')!r}) has bad field(s) {bad}", name)
            usable = False
            continue
        key = (r["id"], r["sample"])
        if key in seen:
            col.error("duplicate_sample", f"problem {r['id']!r} sample {r['sample']} appears twice", name)
            usable = False
        seen[key] = r
        indices[r["id"]].append(r["sample"])
        signature = (r["source"], r["category"], r["difficulty"], r["kind"], r["answer"])
        if r["id"] in meta and meta[r["id"]] != signature:
            col.error("inconsistent_problem",
                      f"problem {r['id']!r} has inconsistent source/category/kind/answer across samples", name)
            usable = False
        meta[r["id"]] = signature
        if r["correct"] and not r["format_ok"]:
            col.error("invariant_correct_without_format",
                      f"problem {r['id']!r} sample {r['sample']} is correct but not format_ok", name)
        if r["thinking_truncated"] and (r["correct"] or r["format_ok"]):
            col.error("invariant_truncated_scored",
                      f"problem {r['id']!r} sample {r['sample']} is truncated but scored", name)
        if is_request_error(r) and (r["correct"] or r["format_ok"]):
            col.error("invariant_error_scored",
                      f"problem {r['id']!r} sample {r['sample']} is a request error but scored", name)
    if isinstance(n_samples_arg, int) and not isinstance(n_samples_arg, bool) and n_samples_arg >= 1:
        for pid, idx in indices.items():
            if sorted(idx) != list(range(n_samples_arg)):
                col.error("sample_index_gap",
                          f"problem {pid!r} has sample indices {sorted(idx)}, expected 0..{n_samples_arg - 1}",
                          name)
                usable = False
    return usable


def _check_summary_fields(reported, recomputed: dict, name: str, col: _Collector, tol: float):
    if not isinstance(reported, dict):
        col.error("set_not_object", f"summary sets.{name} is not an object", name)
        return
    if reported.get("n_problems") == 0 or recomputed.get("n_problems") == 0:
        col.error("empty_set", f"{name} has no problems; an empty benchmark is not a result", name)
        return
    for f in SUMMARY_FIELDS:
        if f not in reported:
            col.error("missing_field", f"summary sets.{name}.{f} is missing", name)
    for f in RATE_FIELDS:
        if f in reported and (not _is_number(reported[f]) or not 0.0 <= reported[f] <= 1.0):
            col.error("out_of_range", f"summary sets.{name}.{f}={reported[f]!r} is not a rate in [0, 1]", name)
    ci = reported.get("ci95")
    if ci is not None:
        if not (isinstance(ci, list) and len(ci) == 2 and all(_is_number(x) for x in ci)):
            col.error("ci_bad_format", f"summary sets.{name}.ci95 must be [lo, hi] numbers", name)
        elif ci[0] > ci[1]:
            col.error("ci_inverted", f"summary sets.{name}.ci95 is inverted: {ci}", name)
        elif not (0.0 <= ci[0] and ci[1] <= 1.0):
            col.error("out_of_range", f"summary sets.{name}.ci95 {ci} lies outside [0, 1]", name)
    for f in ("n_problems", "n_samples"):
        if f in reported and (isinstance(reported[f], bool) or not isinstance(reported[f], int)
                              or reported[f] != recomputed[f]):
            col.error("summary_mismatch",
                      f"summary sets.{name}.{f}={reported[f]!r} but the samples contain {recomputed[f]}", name)
    for f in RATE_FIELDS + ("mean_completion_tokens",):
        if f in reported and _is_number(reported[f]) and not _close(reported[f], recomputed[f], tol):
            col.error("summary_mismatch",
                      f"summary sets.{name}.{f}={reported[f]!r} but recomputed from samples is "
                      f"{recomputed[f]!r}", name)
    if isinstance(ci, list) and len(ci) == 2 and all(_is_number(x) for x in ci):
        if "ci95" in recomputed:
            if not (_close(ci[0], recomputed["ci95"][0], max(tol, 1e-6))
                    and _close(ci[1], recomputed["ci95"][1], max(tol, 1e-6))):
                col.error("summary_mismatch",
                          f"summary sets.{name}.ci95={ci} but recomputed bootstrap CI is "
                          f"{recomputed['ci95']}", name)
        else:
            col.warn("ci_not_recomputed", "numpy is unavailable, so ci95 was range-checked only", name)
    reported_cat = reported.get("by_category")
    if isinstance(reported_cat, dict):
        if set(reported_cat) != set(recomputed["by_category"]):
            col.error("by_category_mismatch",
                      f"summary by_category keys {sorted(reported_cat)} != recomputed "
                      f"{sorted(recomputed['by_category'])}", name)
        else:
            for cat, vals in recomputed["by_category"].items():
                rep = reported_cat[cat] if isinstance(reported_cat[cat], dict) else {}
                if rep.get("n") != vals["n"] or not _close(rep.get("accuracy"), vals["accuracy"], tol):
                    col.error("by_category_mismatch",
                              f"summary by_category[{cat!r}]={reported_cat[cat]!r} but recomputed is {vals!r}",
                              name)
    elif "by_category" in reported:
        col.error("by_category_mismatch", f"summary sets.{name}.by_category is not an object", name)
    for f in ("served_model_counts", "provider_counts"):
        if reported.get(f) != recomputed.get(f):
            col.error("counts_mismatch",
                      f"summary sets.{name}.{f}={reported.get(f)!r} but recomputed is {recomputed.get(f)!r}",
                      name)


def _check_against_data(records: list, name: str, col: _Collector, data_dir: Path,
                        recorded_hash, limit: int):
    path = data_dir / f"eval_{name}.jsonl"
    if not path.exists():
        col.error("data_file_missing", f"{path} does not exist", name)
        return
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if recorded_hash and digest != recorded_hash:
        col.error("data_hash_mismatch",
                  f"eval_{name}.jsonl sha256 {digest[:12]}... != provenance {str(recorded_hash)[:12]}...; "
                  "the test set changed after the run (or the run used a different one)", name)
    rows = []
    for lineno, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if line.strip():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                col.error("data_invalid_json", f"eval_{name}.jsonl:{lineno} is not valid JSON", name)
                return
    if limit:
        rows = rows[:limit]
    expected = {}
    for row in rows:
        if isinstance(row, dict) and "id" in row:
            if row["id"] in expected:
                col.error("data_duplicate_id", f"eval_{name}.jsonl repeats problem id {row['id']!r}", name)
            expected[row["id"]] = row
    actual_ids = {r["id"] for r in records}
    if actual_ids != set(expected):
        missing = sorted(set(expected) - actual_ids, key=str)[:5]
        extra = sorted(actual_ids - set(expected), key=str)[:5]
        col.error("data_ids_mismatch",
                  f"sample problem ids != eval_{name}.jsonl ids (missing e.g. {missing}, extra e.g. {extra})",
                  name)
    for r in records:
        row = expected.get(r["id"])
        if row is None:
            continue
        for f in ("source", "category", "difficulty", "kind", "answer"):
            if f in row and r[f] != row[f]:
                col.error("data_row_mismatch",
                          f"problem {r['id']!r} {f}={r[f]!r} but eval_{name}.jsonl says {row[f]!r}", name)
                break


def _check_regrade(records: list, name: str, col: _Collector, regrade: Callable):
    mismatches, unverifiable, crashed = [], 0, []
    for r in records:
        try:
            scored = regrade(r)
            if not isinstance(scored, dict):
                raise TypeError(f"regrade returned {type(scored).__name__}, not a dict")
        except Exception as e:   # a grader that crashes on a record has not verified it
            crashed.append(f"{r['id']!r} sample {r['sample']}: {type(e).__name__}: {e}")
            continue
        for f in ("correct", "format_ok", "thinking_truncated"):
            if scored.get(f) == r[f]:
                continue
            # A reasoning parser returns thinking separately; when it was not saved
            # (--save-reasoning off) a truncated record regrades as merely empty. That
            # discrepancy is explainable and must not block an honest run.
            if (f == "thinking_truncated" and r[f] and not scored.get(f)
                    and not str(r.get("output", "")).strip() and r.get("finish_reason") == "length"
                    and not r.get("reasoning")):
                unverifiable += 1
                continue
            mismatches.append(f"{r['id']!r} sample {r['sample']} {f}: stored {r[f]}, regraded {scored.get(f)}")
    if crashed:
        col.error("regrade_error",
                  f"re-scoring raised on {len(crashed)} record(s), e.g. {crashed[:3]}", name)
    if mismatches:
        col.error("regrade_mismatch",
                  f"{len(mismatches)} stored verdict(s) disagree with re-scoring the outputs, "
                  f"e.g. {mismatches[:3]}", name)
    if unverifiable:
        col.warn("regrade_truncated_unverifiable",
                 f"{unverifiable} truncated record(s) cannot be re-verified because the reasoning "
                 "text was not saved", name)


def audit_run(run_dir, *, expected_sets=DEFAULT_SETS, allow_partial: bool = False,
              allow_errors: bool = False, strict: bool = False, data_dir=None,
              regrade: Optional[Callable] = None, tolerance: float = 1e-9) -> AuditReport:
    """Audit one run directory. See the module docstring for what is checked.

    allow_partial: accept a subset of benchmarks and/or a --limit smoke run.
    allow_errors:  accept request errors (the protocol says re-run with --resume instead).
    strict:        warnings (dirty git tree, unexpected benchmark, ...) also block publication.
    data_dir:      directory holding eval_<set>.jsonl; enables hash and id/gold-answer checks.
    regrade:       callable(record) -> {"correct": bool, "format_ok": bool,
                   "thinking_truncated": bool}; re-scores every stored output.
    """
    if not _is_number(tolerance) or tolerance < 0:
        raise ValueError(f"tolerance must be a non-negative number, got {tolerance!r}")
    expected_sets = tuple(dict.fromkeys(expected_sets))
    run = Path(run_dir)
    col = _Collector(strict)
    report = AuditReport(run_dir=str(run))
    if not run.is_dir():
        col.error("run_dir_missing", f"{run} is not a directory")
        report.issues = col.issues
        return report
    summary = _load_json(run / "summary.json", col, "summary")
    if summary is None:
        report.issues = col.issues
        return report
    if not isinstance(summary, dict):
        col.error("summary_not_object", "summary.json is not a JSON object")
        report.issues = col.issues
        return report
    _check_secrets(summary, col)
    args = _check_args(summary, col, tuple(expected_sets), allow_partial)
    sets = summary.get("sets") if isinstance(summary.get("sets"), dict) else {}
    hashes = _check_provenance(summary, col, list(sets))
    limit = args.get("limit") if isinstance(args.get("limit"), int) else 0
    for name in sets:
        records = _load_records(run, name, col)
        if records is None:
            continue
        if not records:
            col.error("empty_set", f"samples_{name}.jsonl contains no records", name)
            report.recomputed[name] = {"n_problems": 0, "n_samples": 0}
            continue
        usable = _check_records(records, name, col, args.get("n_samples"))
        if not usable:
            continue
        recomputed = recompute_summary(records)
        report.recomputed[name] = recomputed
        _check_summary_fields(sets[name], recomputed, name, col, tolerance)
        if recomputed["request_error_rate"] > 0 and not allow_errors:
            col.error("request_errors_present",
                      f"request_error_rate={recomputed['request_error_rate']:.4f}; failed requests are "
                      "scored as wrong, so re-run with --resume before publishing "
                      "(or pass allow_errors/--allow-errors)", name)
        if data_dir is not None:
            _check_against_data(records, name, col, Path(data_dir), hashes.get(name), limit or 0)
        if regrade is not None:
            _check_regrade(records, name, col, regrade)
    env_path = run / "environment.json"
    if env_path.exists():
        env = _load_json(env_path, col, "environment")
        if env is not None and not isinstance(env, dict):
            col.error("environment_not_object", "environment.json is not a JSON object")
        elif isinstance(env, dict) and any(p.search(json.dumps(env)) for p in _SECRET_PATTERNS):
            col.error("secret_in_summary", "environment.json contains a credential-shaped string")
    report.issues = col.issues
    return report
