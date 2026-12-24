"""scripts/verify_run.py / qwen4lab.run_audit: the publish gate for an evaluate.py run.

The fixture summary is computed here, independently of run_audit.recompute_summary, so a bug
shared by both cannot make a bad run look publishable. Every tamper test starts from a run
that passes and changes exactly one thing.
"""
import hashlib
import json
import os
import random
import re
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from qwen4lab.run_audit import DEFAULT_SETS, audit_run, bootstrap_ci, recompute_summary  # noqa: E402

KINDS = {"gsm8k": "math", "math500": "math", "arc_challenge": "choice", "logiqa": "choice"}


def record(pid, sample=0, correct=True, category="cat_a", kind="math", answer=None,
           tokens=100, finish="stop", fmt=None, trunc=False, source="src", output=None,
           served="model-1", provider="prov-1"):
    answer = ("B" if kind == "choice" else "42") if answer is None else answer
    if output is None:
        shown = answer if correct else ("C" if kind == "choice" else "0")
        output = "" if trunc else f"working\n\\boxed{{{shown}}}"
    rec = {"id": pid, "source": source, "category": category, "difficulty": "d1", "kind": kind,
           "answer": answer, "sample": sample, "output": output, "finish_reason": finish,
           "completion_tokens": tokens, "correct": correct,
           "format_ok": (correct or not trunc) if fmt is None else fmt,
           "thinking_truncated": trunc}
    if served:
        rec["served_model"] = served
    if provider:
        rec["provider"] = provider
    return rec


def default_records(name):
    kind = KINDS[name]
    recs = []
    for pid, cat, pattern in (("p0", "cat_a", [True, True]), ("p1", "cat_a", [True, False]),
                              ("p2", "cat_b", [False, False])):
        for s, ok in enumerate(pattern):
            recs.append(record(f"{name}-{pid}", s, ok, cat, kind, tokens=100 + 10 * s,
                               source=name))
    return recs


def summary_for(records):
    """Independent recomputation (the test's own arithmetic, not the module's)."""
    per = defaultdict(list)
    cat = {}
    for r in records:
        per[r["id"]].append(1.0 if r["correct"] else 0.0)
        cat[r["id"]] = r["category"]
    acc = {k: sum(v) / len(v) for k, v in per.items()}
    by_cat = defaultdict(list)
    for k, v in acc.items():
        by_cat[cat[k]].append(v)
    n = len(records)
    if set(acc.values()) <= {0.0, 1.0}:      # Wilson, as the roots of (x - p)^2 = z^2 x (1 - x) / n
        m, p, z2 = len(acc), sum(acc.values()) / len(acc), 1.959963984540054 ** 2
        a, b = 1 + z2 / m, 2 * p + z2 / m
        root = (b * b - 4 * a * p * p) ** 0.5
        ci = [(b - root) / (2 * a), (b + root) / (2 * a)]
    else:
        import numpy as np
        v = np.array(list(acc.values()))
        rng = np.random.default_rng(0)
        means = v[rng.integers(0, v.size, size=(2000, v.size))].mean(axis=1)
        ci = [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))]
    out = {"n_problems": len(per), "n_samples": n, "accuracy": sum(acc.values()) / len(acc),
           "ci95": ci,
           "format_rate": sum(r["format_ok"] for r in records) / n,
           "truncated_thinking_rate": sum(r["thinking_truncated"] for r in records) / n,
           "length_cutoff_rate": sum(r["finish_reason"] == "length" for r in records) / n,
           "request_error_rate": sum(str(r["finish_reason"]).startswith("error") for r in records) / n,
           "mean_completion_tokens": sum(r["completion_tokens"] for r in records) / n,
           "by_category": {c: {"n": len(v), "accuracy": sum(v) / len(v)}
                           for c, v in sorted(by_cat.items())}}
    for key in ("served_model", "provider"):
        counts = Counter(r[key] for r in records if r.get(key))
        if counts:
            out[f"{key}_counts"] = dict(counts)
    return out


def write_run(tmp_path, sets_records=None, args=None, provenance=None, with_data=False):
    run = tmp_path / "run"
    run.mkdir(parents=True, exist_ok=True)
    sets_records = sets_records or {name: default_records(name) for name in DEFAULT_SETS}
    data_dir = tmp_path / "data"
    hashes = {}
    for name, recs in sets_records.items():
        (run / f"samples_{name}.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in recs), encoding="utf-8")
        if with_data:
            data_dir.mkdir(exist_ok=True)
            seen, rows = set(), []
            for r in recs:
                if r["id"] not in seen:
                    seen.add(r["id"])
                    rows.append({k: r[k] for k in
                                 ("id", "source", "category", "difficulty", "kind", "answer")})
            path = data_dir / f"eval_{name}.jsonl"
            path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
            hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
        else:
            hashes[name] = "a" * 64
    n_samples = max((r["sample"] for recs in sets_records.values() for r in recs), default=-1) + 1
    summary = {
        "args": {"model": "Qwen/Qwen4-35B-A3B-FP8", "base_url": "http://127.0.0.1:8000/v1",
                 "api_key": None, "temperature": 0.6, "top_p": 0.95, "max_tokens": 16384,
                 "n_samples": n_samples, "limit": 0, "sets": list(sets_records),
                 "reasoning_effort": "high", "extra_body": "", **(args or {})},
        "sets": {name: summary_for(recs) for name, recs in sets_records.items()},
        "provenance": {"started_utc": "2026-12-24T01:00:00+00:00",
                       "finished_utc": "2026-12-24T02:00:00+00:00",
                       "git": {"commit": "b" * 40, "dirty": False},
                       "data_sha256": hashes, **(provenance or {})},
    }
    (run / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return run, summary, (data_dir if with_data else None)


def edit_summary(run, fn):
    summary = json.loads((run / "summary.json").read_text())
    fn(summary)
    (run / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def edit_samples(run, name, fn):
    path = run / f"samples_{name}.jsonl"
    recs = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    recs = fn(recs)
    path.write_text("".join(json.dumps(r) + "\n" for r in recs))


def fake_regrade(rec):
    boxes = re.findall(r"\\boxed\{([^{}]*)\}", rec.get("output") or "")
    boxed = boxes[-1].strip() if boxes else None
    return {"correct": boxed is not None and boxed == str(rec["answer"]),
            "format_ok": bool(boxed),
            "thinking_truncated": (rec.get("output") or "").startswith("<think>")
            and "</think>" not in (rec.get("output") or "")}


# --- the happy path ---------------------------------------------------------------------------

def test_a_clean_run_is_publishable(tmp_path):
    run, _, data_dir = write_run(tmp_path, with_data=True)
    report = audit_run(run, data_dir=data_dir, regrade=fake_regrade)
    assert report.publishable, report.render()
    assert report.errors == [] and report.warnings == []
    assert set(report.recomputed) == set(DEFAULT_SETS)
    for name in DEFAULT_SETS:   # (1 + 0.5 + 0) / 3 problems, 2 samples each
        assert report.recomputed[name]["accuracy"] == pytest.approx(0.5)
        assert report.recomputed[name]["n_problems"] == 3
        assert report.recomputed[name]["n_samples"] == 6
    assert "PUBLISHABLE" in report.render()
    assert report.to_dict()["publishable"] is True


def test_recompute_weights_problems_equally_not_samples():
    recs = [record("a", 0, True), record("a", 1, True), record("a", 2, True),
            record("b", 0, False)]
    out = recompute_summary(recs)
    assert out["accuracy"] == pytest.approx(0.5)        # not 3/4
    assert out["n_problems"] == 2 and out["n_samples"] == 4
    assert recompute_summary([]) == {"n_problems": 0, "n_samples": 0}


def test_bootstrap_ci_is_deterministic_and_sane():
    ci = bootstrap_ci([0.0, 1.0] * 50)
    if ci is None:
        pytest.skip("numpy unavailable")
    assert ci == bootstrap_ci([0.0, 1.0] * 50)
    assert 0.0 <= ci[0] < 0.5 < ci[1] <= 1.0
    assert bootstrap_ci([1.0]) == (1.0, 1.0)
    lo, hi = bootstrap_ci([])
    assert lo != lo and hi != hi  # NaN, like evaluation.bootstrap_ci


# --- summary numbers that do not match the samples --------------------------------------------

@pytest.mark.parametrize("field,value", [
    ("accuracy", 0.99), ("format_rate", 0.5), ("truncated_thinking_rate", 0.5),
    ("length_cutoff_rate", 0.5), ("mean_completion_tokens", 9999.0),
    ("n_problems", 300), ("n_samples", 300),
])
def test_a_tampered_summary_number_is_caught(tmp_path, field, value):
    run, _, _ = write_run(tmp_path)
    edit_summary(run, lambda s: s["sets"]["gsm8k"].__setitem__(field, value))
    report = audit_run(run)
    assert not report.publishable and "summary_mismatch" in report.codes()


def test_a_tampered_ci_is_caught(tmp_path):
    run, _, _ = write_run(tmp_path)
    edit_summary(run, lambda s: s["sets"]["math500"].__setitem__("ci95", [0.49, 0.51]))
    report = audit_run(run)
    if "ci_not_recomputed" in report.codes():
        pytest.skip("numpy unavailable; CI is range-checked only")
    assert not report.publishable and "summary_mismatch" in report.codes()


@pytest.mark.parametrize("mutate,code", [
    (lambda s: s["sets"]["gsm8k"].pop("accuracy"), "missing_field"),
    (lambda s: s["sets"]["gsm8k"].__setitem__("accuracy", 1.5), "out_of_range"),
    (lambda s: s["sets"]["gsm8k"].__setitem__("ci95", [0.9, 0.1]), "ci_inverted"),
    (lambda s: s["sets"]["gsm8k"].__setitem__("ci95", "wide"), "ci_bad_format"),
    (lambda s: s["sets"]["gsm8k"].__setitem__("ci95", [-0.1, 0.5]), "out_of_range"),
    (lambda s: s["sets"].__setitem__("gsm8k", [1, 2]), "set_not_object"),
    (lambda s: s["sets"]["gsm8k"]["by_category"].__setitem__("cat_a", {"n": 2, "accuracy": 1.0}),
     "by_category_mismatch"),
    (lambda s: s["sets"]["gsm8k"]["by_category"].pop("cat_b"), "by_category_mismatch"),
    (lambda s: s["sets"]["gsm8k"].__setitem__("served_model_counts", {"other": 6}),
     "counts_mismatch"),
    (lambda s: s["sets"]["gsm8k"].pop("provider_counts"), "counts_mismatch"),
])
def test_malformed_summary_fields_are_caught(tmp_path, mutate, code):
    run, _, _ = write_run(tmp_path)
    edit_summary(run, mutate)
    report = audit_run(run)
    assert not report.publishable and code in report.codes(), report.render()


def test_a_flipped_verdict_is_caught_even_if_the_summary_matches_it(tmp_path):
    run, _, _ = write_run(tmp_path)
    edit_samples(run, "gsm8k", lambda recs: [dict(r, correct=False) if r["id"] == "gsm8k-p0"
                                             and r["sample"] == 0 else r for r in recs])
    # summary now disagrees with the samples...
    assert "summary_mismatch" in audit_run(run).codes()
    # ...and re-scoring the stored output catches it independently of the summary
    report = audit_run(run, regrade=fake_regrade)
    assert "regrade_mismatch" in report.codes() and not report.publishable


def test_regrade_truncated_without_saved_reasoning_is_a_warning_not_an_error(tmp_path):
    recs = {name: default_records(name) for name in DEFAULT_SETS}
    recs["gsm8k"][0] = record("gsm8k-p0", 0, False, "cat_a", "math", finish="length",
                              fmt=False, trunc=True, output="", source="gsm8k")
    run, _, _ = write_run(tmp_path, recs)
    report = audit_run(run, regrade=fake_regrade)
    assert report.publishable, report.render()
    assert "regrade_truncated_unverifiable" in report.codes()


# --- sample-file structure ---------------------------------------------------------------------

@pytest.mark.parametrize("mutate,code", [
    (lambda recs: recs + [recs[0]], "duplicate_sample"),
    (lambda recs: recs[:-1], "sample_index_gap"),
    (lambda recs: recs + [record("gsm8k-p0", 2, True, source="gsm8k")], "sample_index_gap"),
    (lambda recs: [dict(r, answer="43") if r["sample"] == 1 and r["id"] == "gsm8k-p0" else r
                   for r in recs], "inconsistent_problem"),
    (lambda recs: [{k: v for k, v in r.items() if k != "correct"} if i == 0 else r
                   for i, r in enumerate(recs)], "record_missing_field"),
    (lambda recs: [dict(r, correct=1) if i == 0 else r for i, r in enumerate(recs)],
     "record_bad_type"),
    (lambda recs: [dict(r, sample=True) if i == 0 else r for i, r in enumerate(recs)],
     "record_bad_type"),
    (lambda recs: [dict(r, completion_tokens=-5) if i == 0 else r for i, r in enumerate(recs)],
     "record_bad_type"),
    (lambda recs: [dict(r, kind="essay") if i == 0 else r for i, r in enumerate(recs)],
     "record_bad_type"),
    (lambda recs: [dict(r, format_ok=False) if r["correct"] else r for r in recs],
     "invariant_correct_without_format"),
    (lambda recs: [dict(r, thinking_truncated=True) if r["correct"] else r for r in recs],
     "invariant_truncated_scored"),
    (lambda recs: [dict(r, finish_reason="error:Timeout") if r["correct"] else r for r in recs],
     "invariant_error_scored"),
])
def test_broken_sample_files_are_caught(tmp_path, mutate, code):
    run, _, _ = write_run(tmp_path)
    edit_samples(run, "gsm8k", mutate)
    report = audit_run(run)
    assert not report.publishable and code in report.codes(), report.render()


def test_missing_and_malformed_files(tmp_path):
    assert "run_dir_missing" in audit_run(tmp_path / "nope").codes()
    run, _, _ = write_run(tmp_path)
    (run / "samples_logiqa.jsonl").unlink()
    assert "samples_missing" in audit_run(run).codes()

    run, _, _ = write_run(tmp_path / "b")
    with (run / "samples_gsm8k.jsonl").open("a") as f:
        f.write("{not json}\n[1, 2]\n")
    codes = audit_run(run).codes()
    assert "samples_invalid_json" in codes and "record_not_object" in codes

    run, _, _ = write_run(tmp_path / "c")
    (run / "samples_gsm8k.jsonl").write_text("")
    assert "empty_set" in audit_run(run).codes()

    run, _, _ = write_run(tmp_path / "d")
    (run / "summary.json").write_text("{oops")
    assert "summary_invalid_json" in audit_run(run).codes()
    (run / "summary.json").write_text("[1, 2]")
    assert "summary_not_object" in audit_run(run).codes()
    (run / "summary.json").unlink()
    assert "summary_missing" in audit_run(run).codes()


# --- protocol gates: completeness, partial runs, request errors --------------------------------

def test_all_four_benchmarks_must_be_reported(tmp_path):
    sets = {name: default_records(name) for name in DEFAULT_SETS if name != "logiqa"}
    run, _, _ = write_run(tmp_path, sets)
    report = audit_run(run)
    assert not report.publishable and "missing_set" in report.codes()
    assert audit_run(run, allow_partial=True).publishable


def test_a_limit_smoke_run_is_not_publishable(tmp_path):
    run, _, _ = write_run(tmp_path, args={"limit": 20})
    report = audit_run(run)
    assert not report.publishable and "partial_run" in report.codes()
    assert audit_run(run, allow_partial=True).publishable


def test_request_errors_block_publication_until_resumed(tmp_path):
    recs = {name: default_records(name) for name in DEFAULT_SETS}
    recs["math500"][0] = record("math500-p0", 0, False, "cat_a", "math",
                                finish="error:TimeoutError", fmt=False, tokens=0, source="math500")
    run, _, _ = write_run(tmp_path, recs)
    report = audit_run(run)
    assert not report.publishable and "request_errors_present" in report.codes()
    assert audit_run(run, allow_errors=True).publishable


def test_args_and_sets_must_agree(tmp_path):
    run, _, _ = write_run(tmp_path, args={"sets": ["gsm8k"]})
    assert "sets_mismatch" in audit_run(run).codes()
    run, _, _ = write_run(tmp_path / "b", args={"n_samples": 0})
    assert "args_bad_type" in audit_run(run).codes()
    run, _, _ = write_run(tmp_path / "c", args={"model": ""})
    assert "args_bad_type" in audit_run(run).codes()


def test_unexpected_benchmark_warns_and_strict_blocks(tmp_path):
    sets = {name: default_records(name) for name in DEFAULT_SETS}
    sets["aime"] = [record("aime-p0", 0, True, kind="math", source="aime"),
                    record("aime-p0", 1, False, kind="math", source="aime")]
    run, _, _ = write_run(tmp_path, sets)
    report = audit_run(run)
    assert report.publishable and "unexpected_set" in report.codes()
    assert not audit_run(run, strict=True).publishable


# --- provenance, data files, secrets -------------------------------------------------------------

def test_provenance_problems(tmp_path):
    run, _, _ = write_run(tmp_path, provenance={"data_sha256": {"gsm8k": "not-a-hash"}})
    codes = audit_run(run).codes()
    assert "data_hash_bad_format" in codes and "data_hash_missing" in codes

    run, _, _ = write_run(tmp_path / "b", provenance={"git": {"commit": None, "dirty": True}})
    report = audit_run(run)
    assert report.publishable
    assert {"git_commit_missing", "git_dirty"} <= report.codes()
    assert not audit_run(run, strict=True).publishable

    run, _, _ = write_run(tmp_path / "c", provenance={
        "started_utc": "2026-12-24T03:00:00+00:00", "finished_utc": "2026-12-24T02:00:00+00:00"})
    assert "timestamps_reversed" in audit_run(run).codes()

    run, _, _ = write_run(tmp_path / "d")
    edit_summary(run, lambda s: s.pop("provenance"))
    assert "provenance_missing" in audit_run(run).codes()


def test_data_dir_checks_hash_ids_and_gold_answers(tmp_path):
    run, _, data_dir = write_run(tmp_path, with_data=True)
    assert audit_run(run, data_dir=data_dir).publishable

    path = data_dir / "eval_gsm8k.jsonl"          # test set changed after the run
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows[0]["answer"] = "999"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    codes = audit_run(run, data_dir=data_dir).codes()
    assert "data_hash_mismatch" in codes and "data_row_mismatch" in codes

    run, _, data_dir = write_run(tmp_path / "b", with_data=True)
    path = data_dir / "eval_logiqa.jsonl"          # a problem vanished from the eval file
    lines = path.read_text().splitlines()
    path.write_text("\n".join(lines[1:]) + "\n")
    # refresh the recorded hash so only the id check can fire
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    edit_summary(run, lambda s: s["provenance"]["data_sha256"].__setitem__("logiqa", digest))
    assert "data_ids_mismatch" in audit_run(run, data_dir=data_dir).codes()

    assert "data_file_missing" in audit_run(run, data_dir=tmp_path / "empty").codes()


@pytest.mark.parametrize("args", [
    {"api_key": "sk-live-1234567890abcdef"},
    {"base_url": "https://user:hunter2@example.com/v1"},
    {"base_url": "https://example.com/v1?api_key=abc123"},
])
def test_leaked_credentials_block_publication_and_are_not_echoed(tmp_path, args):
    run, _, _ = write_run(tmp_path, args=args)
    report = audit_run(run)
    assert not report.publishable and "secret_in_summary" in report.codes()
    assert "hunter2" not in report.render() and "sk-live" not in report.render()


def test_environment_json_is_checked_when_present(tmp_path):
    run, _, _ = write_run(tmp_path)
    (run / "environment.json").write_text(json.dumps({"gpus": [{"name": "H100"}]}))
    assert audit_run(run).publishable
    (run / "environment.json").write_text("{broken")
    assert "environment_invalid_json" in audit_run(run).codes()
    (run / "environment.json").write_text(json.dumps({"note": "Bearer abcdefghijklmnop1234"}))
    assert "secret_in_summary" in audit_run(run).codes()


# --- randomised and full-scale runs --------------------------------------------------------------

def test_random_runs_pass_and_any_single_flip_fails(tmp_path):
    rng = random.Random(20261224)
    for trial in range(20):
        sets = {}
        for name in DEFAULT_SETS:
            recs = []
            for p in range(rng.randint(1, 15)):
                for s in range(3):
                    recs.append(record(f"{name}-{p}", s, rng.random() < 0.7,
                                       category=rng.choice(["x", "y", "z"]),
                                       kind=KINDS[name], tokens=rng.randint(0, 5000),
                                       source=name, served=None, provider=None))
                # category must be consistent within a problem
                cat = recs[-1]["category"]
                for r in recs[-3:]:
                    r["category"] = cat
            sets[name] = recs
        run, _, _ = write_run(tmp_path / f"t{trial}", sets)
        assert audit_run(run, regrade=fake_regrade).publishable, trial
        edit_samples(run, "gsm8k",
                     lambda recs: [dict(recs[0], correct=not recs[0]["correct"],
                                        format_ok=True)] + recs[1:])
        assert not audit_run(run).publishable, trial


def test_full_scale_run_audits_quickly(tmp_path):
    sizes = {"gsm8k": 1319, "math500": 500, "arc_challenge": 1172, "logiqa": 651}
    sets, expected = {}, {}
    for name, n in sizes.items():
        recs = [record(f"{name}-{i}", 0, i % 3 != 0, category=f"c{i % 5}",
                       kind=KINDS[name], tokens=1000 + i, source=name) for i in range(n)]
        sets[name] = recs
        expected[name] = sum(r["correct"] for r in recs) / n
    run, _, data_dir = write_run(tmp_path, sets, with_data=True)
    start = time.monotonic()
    report = audit_run(run, data_dir=data_dir, regrade=fake_regrade)
    elapsed = time.monotonic() - start
    assert report.publishable, report.render()
    assert sum(sizes.values()) == 3642
    for name in sizes:
        assert report.recomputed[name]["accuracy"] == pytest.approx(expected[name])
    assert elapsed < 10, f"auditing 3,642 records took {elapsed:.1f}s"


# --- CLI and demo --------------------------------------------------------------------------------

def run_cli(script, *argv):
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    return subprocess.run([sys.executable, str(ROOT / "scripts" / script), *argv],
                          capture_output=True, text=True, timeout=120, env=env)


def test_cli_exit_codes_and_json(tmp_path):
    run, _, data_dir = write_run(tmp_path, with_data=True)
    p = run_cli("verify_run.py", str(run), "--data-dir", str(data_dir), "--no-regrade")
    assert p.returncode == 0 and "PUBLISHABLE" in p.stdout, p.stdout + p.stderr

    out = tmp_path / "report.json"
    p = run_cli("verify_run.py", str(run), "--no-regrade", "--json", "--out", str(out))
    assert p.returncode == 0
    assert json.loads(p.stdout)["publishable"] is True
    assert json.loads(out.read_text())["publishable"] is True

    edit_summary(run, lambda s: s["sets"]["gsm8k"].__setitem__("accuracy", 0.99))
    p = run_cli("verify_run.py", str(run), "--no-regrade")
    assert p.returncode == 1 and "summary_mismatch" in p.stdout

    p = run_cli("verify_run.py", str(tmp_path / "missing"))
    assert p.returncode == 2


def test_cli_allow_flags_and_strict(tmp_path):
    run, _, _ = write_run(tmp_path, args={"limit": 5},
                          provenance={"git": {"commit": "b" * 40, "dirty": True}})
    assert run_cli("verify_run.py", str(run), "--no-regrade").returncode == 1
    p = run_cli("verify_run.py", str(run), "--no-regrade", "--allow-partial")
    assert p.returncode == 0, p.stdout
    p = run_cli("verify_run.py", str(run), "--no-regrade", "--allow-partial", "--strict")
    assert p.returncode == 1 and "git_dirty" in p.stdout


def test_demo_run_passes_the_gate_and_tampering_fails_it(tmp_path):
    run, data = tmp_path / "demo-run", tmp_path / "demo-data"
    p = run_cli("make_demo_run.py", str(run), "--data-dir", str(data))
    assert p.returncode == 0 and "not model results" in p.stdout
    p = run_cli("verify_run.py", str(run), "--data-dir", str(data), "--no-regrade")
    assert p.returncode == 0, p.stdout + p.stderr
    summary = json.loads((run / "summary.json").read_text())
    assert summary["sets"]["gsm8k"]["accuracy"] == pytest.approx(11 / 12)
    assert "SYNTHETIC" in summary["args"]["model"]
    edit_summary(run, lambda s: s["sets"]["logiqa"].__setitem__("accuracy", 1.0))
    assert run_cli("verify_run.py", str(run), "--no-regrade").returncode == 1


# --- adversarial: bad parameters, crashing graders, random corruption ----------------------------

@pytest.mark.parametrize("args", [
    {"temperature": -0.1}, {"top_p": 1.5}, {"top_p": 0}, {"max_tokens": 0},
    {"concurrency": 0}, {"extra_body": {"x": 1}}, {"sets": ["gsm8k", "gsm8k"]},
])
def test_nonsense_sampling_args_are_caught(tmp_path, args):
    run, _, _ = write_run(tmp_path, args=args)
    assert "args_bad_type" in audit_run(run).codes()


def test_z_suffix_timestamps_and_bad_commit_format(tmp_path):
    run, _, _ = write_run(tmp_path, provenance={
        "started_utc": "2026-12-24T01:00:00Z", "finished_utc": "2026-12-24T02:00:00Z",
        "git": {"commit": "not-a-hash", "dirty": False}})
    report = audit_run(run)
    assert report.publishable, report.render()
    assert "git_commit_bad_format" in report.codes()
    assert "timestamps_bad_format" not in report.codes()


def test_a_crashing_regrade_blocks_publication(tmp_path):
    run, _, _ = write_run(tmp_path)
    def boom(rec):
        raise RuntimeError("grader exploded")
    report = audit_run(run, regrade=boom)
    assert not report.publishable and "regrade_error" in report.codes()
    report = audit_run(run, regrade=lambda rec: "not a dict")
    assert not report.publishable and "regrade_error" in report.codes()


def test_bad_tolerance_is_a_programming_error(tmp_path):
    run, _, _ = write_run(tmp_path)
    with pytest.raises(ValueError):
        audit_run(run, tolerance=-1)


def test_random_corruption_never_crashes_the_audit(tmp_path):
    rng = random.Random(7)
    junk = [None, True, 0, -1, 1.5, float("nan"), "", "x", [], {}, [1], {"a": 1}]
    for trial in range(200):
        run, summary, _ = write_run(tmp_path / f"f{trial}")
        target = rng.choice(["summary", "samples"])
        if target == "summary":
            def corrupt(obj):
                if isinstance(obj, dict) and obj:
                    key = rng.choice(list(obj))
                    if rng.random() < 0.5:
                        obj[key] = rng.choice(junk)
                    else:
                        corrupt(obj[key])
                elif isinstance(obj, list) and obj:
                    corrupt(rng.choice(obj))
            corrupt(summary)
            (run / "summary.json").write_text(json.dumps(summary))
        else:
            edit_samples(run, "gsm8k", lambda recs: [
                dict(r, **{rng.choice(list(r)): rng.choice(junk)}) if i == 0 else r
                for i, r in enumerate(recs)])
        report = audit_run(run, data_dir=tmp_path / "no-data")   # must return, never raise
        assert isinstance(report.publishable, bool)


# --- remaining branches ---------------------------------------------------------------------------

def test_report_rendering_and_dict_shape(tmp_path):
    run, _, _ = write_run(tmp_path, args={"limit": "many"})
    report = audit_run(run)
    assert "args_bad_type" in report.codes() and not report.ok
    assert report.errors[0].to_dict()["level"] == "error"
    assert "... and" in report.render(max_issues=0)


def test_unreadable_samples_and_empty_summary_set(tmp_path):
    run, _, _ = write_run(tmp_path)
    path = run / "samples_gsm8k.jsonl"
    path.unlink()
    path.mkdir()
    assert "samples_unreadable" in audit_run(run).codes()

    run, _, _ = write_run(tmp_path / "b")
    edit_summary(run, lambda s: s["sets"]["gsm8k"].__setitem__("n_problems", 0))
    assert "empty_set" in audit_run(run).codes()
    edit_summary(run, lambda s: s["sets"]["gsm8k"].__setitem__("by_category", "nope"))
    # n_problems is still 0, so restore it to reach the by_category check
    edit_summary(run, lambda s: s["sets"]["gsm8k"].__setitem__("n_problems", 3))
    assert "by_category_mismatch" in audit_run(run).codes()


def test_data_file_corruption_and_limit_slicing(tmp_path):
    run, _, data_dir = write_run(tmp_path, with_data=True)
    (data_dir / "eval_gsm8k.jsonl").write_text("{broken\n")
    assert "data_invalid_json" in audit_run(run, data_dir=data_dir).codes()

    run, _, data_dir = write_run(tmp_path / "b", with_data=True)
    path = data_dir / "eval_gsm8k.jsonl"
    lines = path.read_text().splitlines()
    path.write_text("\n".join(lines + [lines[0]]) + "\n")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    edit_summary(run, lambda s: s["provenance"]["data_sha256"].__setitem__("gsm8k", digest))
    assert "data_duplicate_id" in audit_run(run, data_dir=data_dir).codes()

    # a --limit run is checked against the first `limit` eval rows only
    sets = {name: [r for r in default_records(name) if not r["id"].endswith("p2")]
            for name in DEFAULT_SETS}
    run, _, data_dir = write_run(tmp_path / "c", sets, args={"limit": 2}, with_data=True)
    for name in DEFAULT_SETS:   # eval files hold a third problem the run never saw
        path = data_dir / f"eval_{name}.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        rows.append({**rows[0], "id": f"{name}-p2"})
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        edit_summary(run, lambda s, n=name, d=digest:
                     s["provenance"]["data_sha256"].__setitem__(n, d))
    report = audit_run(run, data_dir=data_dir, allow_partial=True)
    assert report.publishable, report.render()


def test_environment_not_object_and_ci_without_numpy(tmp_path, monkeypatch):
    run, _, _ = write_run(tmp_path)
    (run / "environment.json").write_text("[1, 2]")
    assert "environment_not_object" in audit_run(run).codes()

    from qwen4lab import run_audit as module
    original = module.bootstrap_ci
    monkeypatch.setattr(module, "bootstrap_ci", lambda values, **kw: None)
    (run / "environment.json").unlink()
    report = audit_run(run)
    assert report.publishable and "ci_not_recomputed" in report.codes()

    monkeypatch.setitem(sys.modules, "numpy", None)   # import numpy now raises
    assert original([1.0]) is None
