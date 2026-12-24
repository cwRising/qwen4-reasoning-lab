#!/usr/bin/env python3
"""Choose a checkpoint on the validation split, so the test sets are only ever used once (end of Gates 2 and 3).

    LORA_MODULES="$(python scripts/select_checkpoint.py outputs/grpo --list)" scripts/serve_vllm_eval.sh &
    python scripts/select_checkpoint.py outputs/grpo --base-model Qwen/Qwen4-35B-A3B --reasoning-effort off

Scores the base model and every adapter of the run on data/processed/eval_val.jsonl with scripts/evaluate.py, in the mode
that was trained, and picks the highest accuracy; a tie goes to the earlier checkpoint. Stopping and starting again
continues where it left off. Writes <run>/val/selection.json and selection.md.

The winner's validation score is biased upwards, because it is the best of several noisy ones. That is what the separate
test sets are for: report the test result of the chosen checkpoint, not this number.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

from qwen4lab.evaluation import summarize
from qwen4lab.rft import within_caps


def adapters(run: Path) -> dict[str, Path]:
    """checkpoint-N directories that hold a LoRA adapter, in training order."""
    found = [p.parent for p in run.glob("checkpoint-*/adapter_config.json")]
    return {p.name: p for p in sorted(found, key=lambda p: int(p.name.split("-")[1]))}


def choose(scores: dict[str, dict]) -> str:
    """Highest accuracy among the checkpoints; max() keeps the first, i.e. earliest, of equals."""
    return max((name for name in scores if name != "base"), key=lambda name: scores[name]["accuracy"])


def table(scores: dict[str, dict], chosen: str) -> str:
    lines = ["| model | validation accuracy | 95% CI | mean tokens | |", "|---|--:|:-:|--:|---|"]
    for name, s in scores.items():
        lo, hi = s["ci95"]
        lines.append(f"| {name} | {100 * s['accuracy']:.1f}% | {100 * lo:.1f} - {100 * hi:.1f} | "
                     f"{s['mean_completion_tokens']:,.0f} | {'chosen' if name == chosen else ''} |")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path, help="training output directory, e.g. outputs/grpo")
    ap.add_argument("--list", action="store_true", help="only print name=path pairs for LORA_MODULES")
    ap.add_argument("--base-model", default="Qwen/Qwen4-35B-A3B")
    ap.add_argument("--base-url", default="http://localhost:8000/v1")
    ap.add_argument("--reasoning-effort", default="high", help="the mode that was trained")
    ap.add_argument("--caps", default="", help="answer_caps.json of sample_rft.py --shorten: longer answers do not count")
    ap.add_argument("--data-dir", default="data/processed")
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--concurrency", type=int, default=64)
    a = ap.parse_args()
    found = adapters(a.run)
    if not found:
        raise SystemExit(f"no checkpoint-*/adapter_config.json under {a.run}")
    if a.list:
        print(" ".join(f"{name}={path}" for name, path in found.items()))
        return

    scores = {}
    for name in ["base", *found]:
        out = a.run / "val" / name
        subprocess.run([sys.executable, str(Path(__file__).with_name("evaluate.py")), "--sets", "val", "--resume",
                        "--model", a.base_model if name == "base" else name, "--base-url", a.base_url,
                        "--reasoning-effort", a.reasoning_effort, "--data-dir", a.data_dir, "--out", str(out),
                        "--max-tokens", str(a.max_tokens), "--concurrency", str(a.concurrency)], check=True)
        scores[name] = json.loads((out / "summary.json").read_text())["sets"]["val"]
        if scores[name]["request_error_rate"] > 0:
            raise SystemExit(f"{name}: some requests failed; run the same command again to retry only those")
        if a.caps:
            records = [json.loads(line) for line in (out / "samples_val.jsonl").open(encoding="utf-8")]
            scores[name] = summarize(within_caps(records, json.loads(Path(a.caps).read_text())))
    best = choose(scores)
    beats = scores[best]["accuracy"] >= scores["base"]["accuracy"]
    text = table(scores, best)
    (a.run / "val" / "selection.md").write_text(text)
    (a.run / "val" / "selection.json").write_text(json.dumps(
        {"chosen": best, "path": str(found[best]), "at_least_base": beats, "scores": scores}, indent=1) + "\n")
    print(text)
    print(f"chosen: {found[best]}" if beats else
          f"{best} is the best checkpoint but scores below the base model: this arm does not pass its gate")


if __name__ == "__main__":
    main()
