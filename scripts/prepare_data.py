#!/usr/bin/env python3
"""Build train/val/test files from public datasets.  Needs network + `pip install datasets`.

Outputs (data/processed/):
  train.jsonl, val.jsonl            - from official TRAIN splits, decontaminated against all test sets
  eval_<name>.jsonl                 - official test sets: gsm8k, math500, arc_challenge, logiqa
  manifest.json                     - counts, drop statistics, sha256 of every file, dataset ids
"""
import argparse
import hashlib
import json
from pathlib import Path

import yaml

from qwen4lab.data import (build_train_val, decontaminate, dedupe, norm_arc, norm_gsm8k, norm_logiqa,
                           norm_math, norm_math500, to_training_row)


def load(spec):
    from datasets import load_dataset
    kw = {"name": spec["name"]} if "name" in spec else {}
    return load_dataset(spec["path"], split=spec["split"], **kw)


def normalise(name, ds, fn, split):
    rows, bad = [], 0
    for i, r in enumerate(ds):
        ex = fn(r, i, split) if split else fn(r, i)
        if ex is None:
            bad += 1
        else:
            rows.append(ex)
    print(f"  {name}: {len(rows)} usable, {bad} skipped (unparseable gold)")
    return rows, bad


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
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    S, out = cfg["sources"], Path(a.out)

    print("loading + normalising test sets")
    tests = {}
    tests["gsm8k"], _ = normalise("gsm8k test", load(S["gsm8k_test"]), norm_gsm8k, "test")
    tests["math500"], _ = normalise("math500 test", load(S["math500_test"]), norm_math500, None)
    tests["arc_challenge"], _ = normalise("arc test", load(S["arc_test"]), norm_arc, "test")
    tests["logiqa"], _ = normalise("logiqa test", load(S["logiqa_test"]), norm_logiqa, "test")

    print("loading + normalising train pools")
    pools = {}
    pools["gsm8k"], _ = normalise("gsm8k train", load(S["gsm8k_train"]), norm_gsm8k, "train")
    pools["math"], _ = normalise("math train", load(S["math_train"]), norm_math, "train")
    pools["arc"], _ = normalise("arc train", load(S["arc_train"]), norm_arc, "train")
    pools["logiqa"], _ = normalise("logiqa train", load(S["logiqa_train"]), norm_logiqa, "train")

    stats = {}
    for k in pools:
        pools[k], d1 = dedupe(pools[k])
        pools[k], d2 = decontaminate(pools[k], tests, n=cfg["decontam_ngram"])
        stats[k] = {"dedup_dropped": d1, "test_overlap_dropped": d2, "remaining": len(pools[k])}
        print(f"  {k}: dropped {d1} duplicates, {d2} test-overlapping; {len(pools[k])} remain")

    train, val, report = build_train_val(pools, cfg["train_quota"], cfg["val_size"], cfg["seed"])
    files = {}
    files["train.jsonl"] = write_jsonl(out / "train.jsonl", map(to_training_row, train))
    files["val.jsonl"] = write_jsonl(out / "val.jsonl", map(to_training_row, val))
    for name, rows in tests.items():
        files[f"eval_{name}.jsonl"] = write_jsonl(out / f"eval_{name}.jsonl", map(to_training_row, rows))
    manifest = {"seed": cfg["seed"], "sources": S, "split_report": report, "hygiene": stats,
                "n_train": len(train), "n_val": len(val), "n_test": {k: len(v) for k, v in tests.items()},
                "sha256": files}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"train={len(train)} val={len(val)} tests={manifest['n_test']}\nmanifest -> {out/'manifest.json'}")


if __name__ == "__main__":
    main()
