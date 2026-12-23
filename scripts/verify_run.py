#!/usr/bin/env python3
"""Publish gate for one evaluate.py run: recompute every number, refuse a bad run.

    python scripts/verify_run.py results/baseline-gpu --data-dir data/processed

Exit code 0 means the run may be published (README table, results notes, grant application);
1 means it may not, with every reason listed; 2 is a usage error. Run it after
scripts/evaluate.py / scripts/gpu_baseline.sh and before scripts/update_readme_results.py.

By default every stored output is also re-scored with the project's own graders, so a flipped
`correct` flag is caught even when summary.json was edited to match. --no-regrade skips that
(useful where math-verify is unavailable); the structural and arithmetic checks still run.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from qwen4lab.run_audit import DEFAULT_SETS, Issue, audit_run


def make_regrade(run: Path):
    """Re-scorer using the project's graders and the run's own reasoning tags, or None."""
    try:
        from qwen4lab.answers import ReasoningFormat
        from qwen4lab.evaluation import score_response
    except Exception:
        return None
    think_open, think_close = "<think>", "</think>"
    try:
        args = json.loads((run / "summary.json").read_text(encoding="utf-8-sig")).get("args", {})
        if isinstance(args.get("think_open"), str) and args["think_open"]:
            think_open = args["think_open"]
        if isinstance(args.get("think_close"), str) and args["think_close"]:
            think_close = args["think_close"]
    except Exception:
        pass
    fmt = ReasoningFormat(think_open, think_close)

    def regrade(record: dict) -> dict:
        resp = {"content": record.get("output") or "", "reasoning": record.get("reasoning") or "",
                "finish_reason": record.get("finish_reason")}
        return score_response(record, resp, fmt)

    return regrade


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run_dir", help="directory written by scripts/evaluate.py")
    ap.add_argument("--data-dir", default="",
                    help="directory holding eval_<set>.jsonl; enables hash and id/gold checks")
    ap.add_argument("--sets", nargs="+", default=list(DEFAULT_SETS),
                    help=f"benchmarks that must all be present (default: {' '.join(DEFAULT_SETS)})")
    ap.add_argument("--allow-partial", action="store_true",
                    help="accept a subset of benchmarks and/or a --limit smoke run")
    ap.add_argument("--allow-errors", action="store_true",
                    help="accept request errors instead of requiring a --resume re-run")
    ap.add_argument("--strict", action="store_true", help="warnings also block publication")
    ap.add_argument("--no-regrade", action="store_true",
                    help="do not re-score stored outputs with the project graders")
    ap.add_argument("--json", action="store_true", help="print the report as JSON")
    ap.add_argument("--out", default="", help="also write the JSON report to this file")
    a = ap.parse_args(argv)
    run = Path(a.run_dir)
    if not run.is_dir():
        print(f"verify_run: {run} is not a directory", file=sys.stderr)
        return 2
    regrade = None if a.no_regrade else make_regrade(run)
    report = audit_run(run, expected_sets=tuple(a.sets), allow_partial=a.allow_partial,
                       allow_errors=a.allow_errors, strict=a.strict,
                       data_dir=a.data_dir or None, regrade=regrade)
    if not a.no_regrade and regrade is None:
        report.issues.append(Issue(
            "error" if a.strict else "warning", "regrade_unavailable",
            "project graders could not be imported, so stored verdicts were not re-scored; "
            "install the package (pip install -e .) or pass --no-regrade to accept this"))
    if a.out:
        try:
            Path(a.out).write_text(json.dumps(report.to_dict(), indent=2) + "\n", encoding="utf-8")
        except OSError as e:
            print(f"verify_run: cannot write --out {a.out}: {e}", file=sys.stderr)
            return 2
    print(json.dumps(report.to_dict(), indent=2) if a.json else report.render())
    return 0 if report.publishable else 1


if __name__ == "__main__":
    raise SystemExit(main())
