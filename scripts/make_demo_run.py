#!/usr/bin/env python3
"""Write a tiny SYNTHETIC run directory so verify_run.py can be tried without a GPU.

    python scripts/make_demo_run.py /tmp/demo-run --data-dir /tmp/demo-data
    python scripts/verify_run.py /tmp/demo-run --data-dir /tmp/demo-data --no-regrade

The numbers are invented for demonstration and are labelled as such in the summary; they are
not model results and must never be published as any. The layout, fields and provenance match
what scripts/evaluate.py writes, which is the point: the audit cannot tell it from a real run
except by size.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from qwen4lab.run_audit import DEFAULT_SETS, recompute_summary

# (problems, correct problems) per benchmark; deterministic, no randomness.
PLAN = {"gsm8k": (12, 11), "math500": (10, 7), "arc_challenge": (9, 8), "logiqa": (8, 5)}
KINDS = {"gsm8k": "math", "math500": "math", "arc_challenge": "choice", "logiqa": "choice"}


def build(run_dir: Path, data_dir: Path) -> dict:
    if (run_dir / "summary.json").exists():
        raise SystemExit(f"{run_dir} already holds a run; refusing to overwrite it with demo data")
    run_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "args": {"model": "SYNTHETIC-DEMO-NOT-A-MODEL", "base_url": "http://localhost:8000/v1",
                 "api_key": None, "temperature": 0.6, "top_p": 0.95, "max_tokens": 16384,
                 "n_samples": 1, "concurrency": 64, "limit": 0, "sets": list(DEFAULT_SETS),
                 "reasoning_effort": "high", "extra_body": ""},
        "sets": {},
        "provenance": {"started_utc": "2026-12-24T01:00:00+00:00",
                       "finished_utc": "2026-12-24T01:05:00+00:00",
                       "git": {"commit": "0" * 40, "dirty": False},
                       "python": "3.12", "packages": {}, "data_sha256": {}},
    }
    for name in DEFAULT_SETS:
        n, n_correct = PLAN[name]
        kind = KINDS[name]
        rows, records = [], []
        for i in range(n):
            answer = "B" if kind == "choice" else str(i + 1)
            rows.append({"id": f"{name}-demo-{i}", "source": name, "category": "demo",
                         "difficulty": "demo", "kind": kind, "problem": f"demo problem {i}",
                         "choices": None, "answer": answer})
            correct = i < n_correct
            shown = answer if correct else ("C" if kind == "choice" else str(i + 2))
            records.append({"id": f"{name}-demo-{i}", "source": name, "category": "demo",
                            "difficulty": "demo", "kind": kind, "answer": answer, "sample": 0,
                            "output": f"demo reasoning\n\\boxed{{{shown}}}",
                            "finish_reason": "stop", "completion_tokens": 100 + i,
                            "correct": correct, "format_ok": True, "thinking_truncated": False,
                            "served_model": "SYNTHETIC-DEMO-NOT-A-MODEL", "provider": "demo"})
        data_path = data_dir / f"eval_{name}.jsonl"
        data_path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        summary["provenance"]["data_sha256"][name] = hashlib.sha256(data_path.read_bytes()).hexdigest()
        (run_dir / f"samples_{name}.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
        summary["sets"][name] = recompute_summary(records)
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run_dir")
    ap.add_argument("--data-dir", required=True)
    a = ap.parse_args(argv)
    build(Path(a.run_dir), Path(a.data_dir))
    print(f"synthetic demo run written to {a.run_dir} (data in {a.data_dir}); "
          "these are invented numbers, not model results")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
