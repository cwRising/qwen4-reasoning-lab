#!/usr/bin/env python3
"""Audit the graders on the real test sets (CPU only, no model).

A benchmark score is only as good as its grader. For every problem of the four official test sets this builds
completions with a KNOWN verdict and checks that the scoring code (scoring.score_sample: reasoning split +
verifier) agrees:

  should be accepted   the gold answer written the ways models write it (plain, inside a sentence, thousands
                       separators, trailing .0, a dollar sign, \\dfrac, a choice letter as (B), \\text{B}, b,
                       "B. option text"), and for MATH-500 the boxed answer of the dataset's own reference solution
  should be rejected   wrong answers (gold + 1, 10 x gold, -gold, a decimal with its last digit changed, the same
                       digits in another base, another problem's answer, every other choice letter, "B and C"), the
                       right answer without \\boxed{}, the right answer only inside the reasoning, an unfinished
                       reasoning block, and a correct box followed by a wrong one

    python scripts/audit_verifier.py            # writes results/verifier-audit/
"""
from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

from qwen4lab.answers import last_boxed
from qwen4lab.evaluation import score_sample
from qwen4lab.prompts import LETTERS
from qwen4lab.verifiers import HAVE_MATH_VERIFY, normalize_math_string, plain_number

SETS = ("gsm8k", "math500", "arc_challenge", "logiqa")
NAMES = {"gsm8k": "GSM8K", "math500": "MATH-500", "arc_challenge": "ARC-Challenge", "logiqa": "LogiQA"}
INT_RE = re.compile(r"-?\d+")
DECIMAL_RE = re.compile(r"-?\d*\.\d+")
BASE_RE = re.compile(r"(\w+)_\{?(\d+)\}?")


def done(final: str) -> str:
    """A completion whose reasoning block is finished: only `final` is graded."""
    return f"<think>\nworking it out\n</think>\n\n{final}"


def other_answer(rows: list[dict], i: int) -> str | None:
    """A nearby problem's answer that is really different: not the same text, and not 'x = <gold>'."""
    g = normalize_math_string(rows[i]["answer"])
    for k in range(1, 20):
        o = rows[(i + k) % len(rows)]["answer"]
        n = normalize_math_string(o)
        if n != g and not re.search(r"=" + re.escape(g) + r"$", n):
            return o
    return None


def math_cases(ex: dict, other_gold: str | None, reference_box: str | None):
    g = ex["answer"]
    yes = [("boxed", done(f"\\boxed{{{g}}}")),
           ("in a sentence", done(f"So the final answer is $\\boxed{{{g}}}$."))]
    if INT_RE.fullmatch(g):
        n = int(g)
        yes += [("trailing .0", done(f"\\boxed{{{n}.0}}"))]
        if abs(n) >= 1000:
            yes += [("thousands separator", done(f"\\boxed{{{n:,}}}"))]
        if ex["source"] == "gsm8k" and n >= 0:
            yes += [("dollar sign", done(f"\\boxed{{\\${n}}}"))]
    if "\\frac" in g:
        yes += [("\\dfrac", done(f"\\boxed{{{g.replace(chr(92) + 'frac', chr(92) + 'dfrac')}}}"))]
    if reference_box is not None:
        yes += [("reference solution's box", done(f"\\boxed{{{reference_box}}}"))]
    no = [("no \\boxed{}", done(f"The answer is {g}.")),
          ("answer only in the reasoning", f"<think>\n\\boxed{{{g}}}\n</think>\n\nI am not sure."),
          ("unfinished reasoning", f"<think>\nso it is \\boxed{{{g}}} and")]
    wrong = None
    if INT_RE.fullmatch(g):
        n = int(g)
        wrong = str(n + 1)
        no += [("gold + 1", done(f"\\boxed{{{n + 1}}}"))]
        if n != 0:
            no += [("10 x gold", done(f"\\boxed{{{n * 10}}}")), ("-gold", done(f"\\boxed{{{-n}}}"))]
    if DECIMAL_RE.fullmatch(g):
        near = g[:-1] + str((int(g[-1]) + 1) % 10)
        if plain_number(near) != plain_number(g):
            no += [("decimal, last digit changed", done(f"\\boxed{{{near}}}"))]
    m = BASE_RE.fullmatch(g)
    if m:
        no += [("same digits, another base", done(f"\\boxed{{{m.group(1)}_{{{int(m.group(2)) + 1}}}}}"))]
    if other_gold is not None:
        wrong = wrong or other_gold
        no += [("another problem's answer", done(f"\\boxed{{{other_gold}}}"))]
    if wrong is not None:
        no += [("correct box, then a wrong one", done(f"\\boxed{{{g}}} or maybe \\boxed{{{wrong}}}"))]
    return yes, no


def choice_cases(ex: dict):
    g = ex["answer"]
    i = LETTERS.index(g)
    yes = [("\\boxed{B}", done(f"\\boxed{{{g}}}")),
           ("\\boxed{(B)}", done(f"The answer is \\boxed{{({g})}}.")),
           ("\\boxed{\\text{B}}", done(f"\\boxed{{\\text{{{g}}}}}")),
           ("lower case", done(f"\\boxed{{{g.lower()}}}")),
           ("letter + option text", done(f"\\boxed{{{g}. {ex['choices'][i]}}}"))]
    others = [LETTERS[j] for j in range(len(ex["choices"])) if j != i]
    no = [(f"other letter ({k})", done(f"\\boxed{{{k}}}")) for k in others]
    no += [("two letters", done(f"\\boxed{{{g} and {others[0]}}}")),
           ("no \\boxed{}", done(f"The answer is {g}.")),
           ("answer only in the reasoning", f"<think>\n\\boxed{{{g}}}\n</think>\n\nNot sure."),
           ("unfinished reasoning", f"<think>\nit is \\boxed{{{g}}} because"),
           ("correct box, then a wrong one", done(f"\\boxed{{{g}}}, no wait, \\boxed{{{others[0]}}}"))]
    return yes, no


def group(variant: str) -> str:
    return "other letter" if variant.startswith("other letter") else variant


def audit(data_dir: Path):
    stats = defaultdict(lambda: defaultdict(lambda: {"n": 0, "agree": 0}))
    failures = []
    for name in SETS:
        rows = [json.loads(line) for line in (data_dir / f"eval_{name}.jsonl").open(encoding="utf-8")]
        for i, ex in enumerate(rows):
            if ex["kind"] == "math":
                ref = last_boxed(ex["solution"]) if name == "math500" and ex.get("solution") else None
                yes, no = math_cases(ex, other_answer(rows, i), ref)
            else:
                yes, no = choice_cases(ex)
            for expected, cases in ((True, yes), (False, no)):
                for variant, text in cases:
                    got = score_sample(ex, text)["correct"]
                    cell = stats[name][("accept" if expected else "reject", group(variant))]
                    cell["n"] += 1
                    if got == expected:
                        cell["agree"] += 1
                    else:
                        failures.append({"benchmark": name, "id": ex["id"], "variant": variant, "gold": ex["answer"],
                                         "expected": "accept" if expected else "reject", "completion": text})
    return stats, failures


def render(stats, failures, n_problems) -> str:
    total = sum(c["n"] for s in stats.values() for c in s.values())
    agree = sum(c["agree"] for s in stats.values() for c in s.values())
    lines = [f"**{agree:,} of {total:,} graded completions ({100 * agree / total:.2f}%) got the expected verdict**, "
             f"over {n_problems:,} problems of the four official test sets. math-verify "
             f"{'installed' if HAVE_MATH_VERIFY else 'NOT installed (string fallback only)'}.", "",
             "| benchmark | completions that must be accepted | accepted | completions that must be rejected | rejected |",
             "|---|--:|--:|--:|--:|"]
    for name, cells in stats.items():
        acc = [c for (kind, _), c in cells.items() if kind == "accept"]
        rej = [c for (kind, _), c in cells.items() if kind == "reject"]
        na, ga = sum(c["n"] for c in acc), sum(c["agree"] for c in acc)
        nr, gr = sum(c["n"] for c in rej), sum(c["agree"] for c in rej)
        lines.append(f"| {NAMES[name]} | {na:,} | {100 * ga / na:.2f}% | {nr:,} | {100 * gr / nr:.2f}% |")
    lines += ["", "<details><summary>Per variant</summary>", "",
              "| benchmark | must be | variant | completions | expected verdict |", "|---|---|---|--:|--:|"]
    for name, cells in stats.items():
        for (kind, variant), c in sorted(cells.items()):
            lines.append(f"| {NAMES[name]} | {kind}ed | {variant} | {c['n']:,} | {100 * c['agree'] / c['n']:.2f}% |")
    lines += ["", "</details>", ""]
    if failures:
        lines.append(f"{len(failures)} disagreements are listed in `failures.jsonl`.")
    else:
        lines.append("No disagreements.")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/processed")
    ap.add_argument("--out", default="results/verifier-audit")
    a = ap.parse_args()
    stats, failures = audit(Path(a.data_dir))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    n_problems = sum(1 for name in SETS for _ in (Path(a.data_dir) / f"eval_{name}.jsonl").open())
    manifest = json.loads((Path(a.data_dir) / "manifest_eval.json").read_text())
    summary = {"math_verify_installed": HAVE_MATH_VERIFY, "n_problems": n_problems,
               "test_set_sha256": manifest.get("sha256"),
               "benchmarks": {name: [{"must_be": k + "ed", "variant": v, **c} for (k, v), c in sorted(cells.items())]
                              for name, cells in stats.items()},
               "disagreements": len(failures)}
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    with (out / "failures.jsonl").open("w", encoding="utf-8") as f:
        for r in failures:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    table = render(stats, failures, n_problems)
    (out / "RESULTS.md").write_text("# Grader audit\n\n" + table + "\n")
    print(table)


if __name__ == "__main__":
    main()
