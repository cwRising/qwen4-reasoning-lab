#!/usr/bin/env python3
"""Build the training data from official TRAIN splits, decontaminated against the four official test sets.

    python scripts/fetch_eval_sets.py      # the test sets (run automatically if they are missing)
    python scripts/prepare_data.py         # needs `pip install datasets`

Outputs (data/processed/):
  train.jsonl, val.jsonl   - stratified draw from the cleaned pools (quotas in configs/data.yaml)
  manifest.json            - sources, per-pool counts, how many rows overlapped which test set, sha256 of every file

A train row is dropped when it repeats an earlier row, repeats a test problem, or shares any run of
`decontam_ngram` (13) consecutive words with one. --audit also writes the overlap statistics to a directory meant to be
committed (counts and row ids only, no dataset text).
"""
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import yaml

from fetch_eval_sets import fetch, logiqa_rows, sha256_file
from qwen4lab.data import (build_train_val, dedupe, norm_arc, norm_gsm8k, norm_logiqa, norm_math, overlap_report,
                           to_training_row)

TESTS = ("gsm8k", "math500", "arc_challenge", "logiqa")
POOLS = {"gsm8k": norm_gsm8k, "math": norm_math, "arc": norm_arc, "logiqa": norm_logiqa}


def load(spec, raw_dir: Path):
    if "url" in spec:
        return logiqa_rows(fetch(spec, raw_dir).read_text("utf-8"))
    from datasets import load_dataset
    kw = {k: spec[k] for k in ("name", "revision") if k in spec}
    try:
        return load_dataset(spec["path"], split=spec["split"], **kw)
    except Exception as e:
        raise SystemExit(f"failed to load {spec}: {type(e).__name__}: {e}") from e


def write_jsonl(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/data.yaml")
    ap.add_argument("--out", default="data/processed")
    ap.add_argument("--raw-dir", default="data/raw")
    ap.add_argument("--audit", default="", help="also write overlap statistics here, e.g. results/data-audit")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    out, raw, n = Path(a.out), Path(a.raw_dir), cfg["decontam_ngram"]

    paths = {name: out / f"eval_{name}.jsonl" for name in TESTS}
    if not all(p.exists() for p in paths.values()):
        subprocess.run([sys.executable, str(Path(__file__).with_name("fetch_eval_sets.py")), "--out", str(out),
                        "--raw-dir", str(raw)], check=True)
    tests = {name: [json.loads(line) for line in p.open(encoding="utf-8")] for name, p in paths.items()}

    pools, stats = {}, {}
    for name, norm in POOLS.items():
        source = load(cfg["sources"][f"{name}_train"], raw)
        rows = [ex for ex in (norm(r, i, "train") for i, r in enumerate(source)) if ex is not None]
        unique, dup = dedupe(rows)
        report = overlap_report(unique, tests, n)
        dropped = set(report["ids"])
        pools[name] = [r for r in unique if r["id"] not in dropped]
        stats[name] = {"rows": len(source), "unusable": len(source) - len(rows), "duplicates": dup,
                       "exact_test_problem": report["exact"], "shared_ngram_only": report["ngram_only"],
                       "by_test_set": report["by_test_set"], "remaining": len(pools[name]), "dropped_ids": report["ids"]}
        s = stats[name]
        print(f"  {name}: {s['rows']} rows, {s['unusable']} unusable, {dup} duplicates, {s['exact_test_problem']} exact test "
              f"problems, {s['shared_ngram_only']} more sharing a {n}-gram {s['by_test_set']}; {s['remaining']} remain")

    train, val, report = build_train_val(pools, cfg["train_quota"], cfg["val_size"], cfg["seed"])
    files = {"train.jsonl": write_jsonl(out / "train.jsonl", map(to_training_row, train)),
             "val.jsonl": write_jsonl(out / "val.jsonl", map(to_training_row, val)),
             "eval_val.jsonl": write_jsonl(out / "eval_val.jsonl", val)}         # for scripts/select_checkpoint.py
    manifest = {"seed": cfg["seed"], "ngram": n, "sources": cfg["sources"], "pools": stats, "split_report": report,
                "n_train": len(train), "n_val": len(val), "n_test": {k: len(v) for k, v in tests.items()},
                "test_sha256": {p.name: sha256_file(p) for p in paths.values()}, "sha256": files}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    if a.audit:
        d = Path(a.audit)
        d.mkdir(parents=True, exist_ok=True)
        (d / "summary.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(f"train={len(train)} val={len(val)} tests={manifest['n_test']}\nmanifest -> {out / 'manifest.json'}")


if __name__ == "__main__":
    main()
