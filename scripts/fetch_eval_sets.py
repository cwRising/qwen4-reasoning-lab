#!/usr/bin/env python3
"""Build the four official test sets from their ORIGINAL upstream files, without Hugging Face.

Writes the same files as `prepare_data.py --eval-only` (data/processed/eval_<name>.jsonl and
manifest_eval.json), using the same normalisers, but downloads the upstream releases that the Hugging Face
datasets in configs/data.yaml were built from. Use it where huggingface.co is unreachable. Every download is
pinned by sha256, so a changed or corrupted upstream file stops the run instead of silently changing the test set.

  GSM8K test     openai/grade-school-math, grade_school_math/data/test.jsonl
  MATH-500       openai/prm800k, prm800k/math_splits/test.jsonl. That file is stored in Git LFS; the copy
                 used here is byte-identical: its sha256 equals the oid in the official LFS pointer
  ARC-Challenge  AI2's ARC-V1-Feb2018.zip, ARC-Challenge-Test.jsonl (the zip is ~680 MB)
  LogiQA         lgw863/LogiQA-dataset, Test.txt (English release; 8 lines per item)
"""
import argparse
import hashlib
import json
import re
import shutil
import urllib.request
import zipfile
from pathlib import Path

from qwen4lab.data import norm_arc, norm_gsm8k, norm_logiqa, norm_math500, to_training_row

SOURCES = {
    "gsm8k": {
        "url": "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl",
        "file": "gsm8k_test.jsonl",
        "sha256": "3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14",
    },
    "math500": {
        "url": "https://raw.githubusercontent.com/hkust-nlp/simpleRL-reason/main/eval/data/math500/test.jsonl",
        "official": "https://github.com/openai/prm800k/blob/main/prm800k/math_splits/test.jsonl (Git LFS oid below)",
        "file": "math500_test.jsonl",
        "sha256": "35dc41080a3680858b27fa7e0533d2d547825316fc5dafe5d316f4ccc5a06132",
    },
    "arc_challenge": {
        "url": "https://ai2-public-datasets.s3.amazonaws.com/arc/ARC-V1-Feb2018.zip",
        "file": "ARC-V1-Feb2018.zip",
        "sha256": "6d2d5ab50b2ceec6ba5f79c921be77cf2de712ea25a2b3f4fff3acc101cecfa0",
        "member": "ARC-V1-Feb2018-2/ARC-Challenge/ARC-Challenge-Test.jsonl",
        "member_sha256": "9fa8ffb3e3a1f88cb302d53dd95aae81e39209ad9bcf974376b319d8fd35717c",
    },
    "logiqa": {
        "url": "https://raw.githubusercontent.com/lgw863/LogiQA-dataset/master/Test.txt",
        "file": "logiqa_Test.txt",
        "sha256": "359acb78c37802208f7fde9e2f6574b8526527c63d6a336f90a53f1932cb4701",
    },
}


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(src: dict, raw_dir: Path) -> Path:
    """Download (or reuse) one upstream file and check its sha256."""
    path = raw_dir / src["file"]
    if path.exists() and sha256_file(path) == src["sha256"]:
        return path
    raw_dir.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    print(f"  downloading {src['url']}")
    with urllib.request.urlopen(src["url"], timeout=600) as r, tmp.open("wb") as f:
        shutil.copyfileobj(r, f, 1 << 20)
    got = sha256_file(tmp)
    if got != src["sha256"]:
        tmp.unlink()
        raise SystemExit(f"sha256 mismatch for {src['url']}: expected {src['sha256']}, got {got}")
    tmp.replace(path)
    return path


def jsonl(text: str) -> list[dict]:
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def arc_rows(text: str) -> list[dict]:
    """AI2 release -> the Hugging Face allenai/ai2_arc row shape that norm_arc expects."""
    return [{"id": r["id"], "question": r["question"]["stem"], "answerKey": r["answerKey"],
             "choices": {"text": [c["text"] for c in r["question"]["choices"]],
                         "label": [c["label"] for c in r["question"]["choices"]]}}
            for r in jsonl(text)]


def strip_option_prefix(line: str, letter: str) -> str:
    """'A.text', 'A. text', 'A text', 'A?text' -> 'text' when the leading letter is the expected one.

    The English LogiQA release mostly writes 'A.text' but a few items use other separators, and two items
    have no prefix at all (their text is kept whole rather than guessed at).
    """
    m = re.match(rf"{letter}(?:\s*[.．?？:：]\s*|\s+)(?=\S)", line)
    return line[m.end():] if m else line


def logiqa_rows(text: str) -> list[dict]:
    """8 lines per item: blank, answer letter (a-d), context, query, four options -> HF lucasmccabe/logiqa shape."""
    lines = text.split("\n")
    rows = []
    for i in range(len(lines) // 8):
        blank, ans, context, query, *opts = lines[i * 8: i * 8 + 8]
        ans = ans.strip().lower()
        if blank.strip() or ans not in ("a", "b", "c", "d"):
            raise SystemExit(f"LogiQA item {i}: unexpected layout (blank={blank!r}, answer={ans!r})")
        rows.append({"context": context, "query": query, "correct_option": "abcd".index(ans),
                     "options": [strip_option_prefix(o.strip(), "ABCD"[j]) for j, o in enumerate(opts)]})
    if any(s.strip() for s in lines[len(lines) // 8 * 8:]):
        raise SystemExit("LogiQA: trailing lines that do not form a whole item")
    return rows


def normalise(name, rows, fn):
    out, bad = [], 0
    for i, r in enumerate(rows):
        ex = fn(r, i)
        if ex is None:
            bad += 1
        else:
            out.append(ex)
    print(f"  {name}: {len(out)} usable, {bad} skipped (unparseable gold)")
    return out, bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default="data/raw", help="where upstream files are downloaded (git-ignored)")
    ap.add_argument("--out", default="data/processed")
    a = ap.parse_args()
    raw, out = Path(a.raw_dir), Path(a.out)

    print("fetching upstream files (sha256-pinned)")
    paths = {name: fetch(src, raw) for name, src in SOURCES.items()}
    with zipfile.ZipFile(paths["arc_challenge"]) as z:
        arc_bytes = z.read(SOURCES["arc_challenge"]["member"])
    if sha256_bytes(arc_bytes) != SOURCES["arc_challenge"]["member_sha256"]:
        raise SystemExit("sha256 mismatch for the ARC-Challenge test member of the zip")

    print("normalising")
    tests, skipped = {}, {}
    tests["gsm8k"], skipped["gsm8k"] = normalise(
        "gsm8k", jsonl(paths["gsm8k"].read_text("utf-8")), lambda r, i: norm_gsm8k(r, i, "test"))
    tests["math500"], skipped["math500"] = normalise(
        "math500", jsonl(paths["math500"].read_text("utf-8")), norm_math500)
    tests["arc_challenge"], skipped["arc_challenge"] = normalise(
        "arc_challenge", arc_rows(arc_bytes.decode("utf-8")), lambda r, i: norm_arc(r, i, "test"))
    tests["logiqa"], skipped["logiqa"] = normalise(
        "logiqa", logiqa_rows(paths["logiqa"].read_text("utf-8")), lambda r, i: norm_logiqa(r, i, "test"))

    out.mkdir(parents=True, exist_ok=True)
    files = {}
    for name, rows in tests.items():
        p = out / f"eval_{name}.jsonl"
        with p.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(to_training_row(r), ensure_ascii=False) + "\n")
        files[p.name] = sha256_file(p)
    manifest = {"eval_only": True, "built_by": "scripts/fetch_eval_sets.py", "sources": SOURCES,
                "n_test": {k: len(v) for k, v in tests.items()}, "skipped": skipped, "sha256": files}
    (out / "manifest_eval.json").write_text(json.dumps(manifest, indent=2))
    print(f"tests={manifest['n_test']}\nmanifest -> {out / 'manifest_eval.json'}")


if __name__ == "__main__":
    main()
