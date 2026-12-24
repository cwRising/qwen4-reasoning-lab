#!/usr/bin/env python3
"""Turn the base model's own answers into training data for both arms (Gate 2).

    scripts/serve_vllm_eval.sh &                                               # the untouched base model
    python scripts/sample_rft.py --model Qwen/Qwen4-35B-A3B --train-mode off   # or: thinking

1. The model answers every training and validation problem k times; the rule-based verifiers check each answer.
2. SFT rows (sft_rft.jsonl, sft_rft_val.jsonl): for each problem the trained mode does not already solve every time, one
   accepted answer written with thinking on. --train-mode thinking keeps the thinking; off keeps only the answer that
   followed it, so the model learns to say directly what it could so far only reach by thinking.
3. GRPO prompts (grpo_prompts.jsonl): problems the trained mode solves sometimes. A group of equally right or equally
   wrong answers has no relative reward and teaches nothing, and wrong dataset labels collect among the never-solved.

--shorten (with --train-mode off) is for a baseline that leaves no room in accuracy: a right answer then counts only if it
is no longer than the median right answer to problems of its source. Those limits go to answer_caps.json and into the GRPO
rows, and the SFT rows are the model's own short right answers.

Samples are appended to disk as they arrive, so a stopped pod loses nothing: run the same command again to continue.
"""
import argparse
import asyncio
import json
from pathlib import Path

from evaluate import SAMPLING, evaluate_set, make_chat_fn

from qwen4lab.answers import ReasoningFormat
from qwen4lab.evaluation import is_request_error
from qwen4lab.rft import answer_caps, grpo_prompt_ids, pass_rates, select_rft, to_sft_row, within_caps


def load(path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def sample(a, effort: str, splits: dict[str, list[dict]]) -> dict[str, list[dict]]:
    """k scored answers per problem in one mode, kept in <samples-dir>/<effort>/samples_<split>.jsonl."""
    mode = SAMPLING["off" if effort == "off" else "thinking"]
    out = Path(a.samples_dir) / (effort + (f"-limit{a.limit}" if a.limit else ""))
    out.mkdir(parents=True, exist_ok=True)
    setup, saved = {"model": a.model, "effort": effort, "max_tokens": a.max_tokens, **mode}, out / "setup.json"
    if saved.exists() and json.loads(saved.read_text()) != setup:
        raise SystemExit(f"{out} holds samples made with other settings: {saved.read_text()}. Use another --samples-dir")
    saved.write_text(json.dumps(setup))
    run = argparse.Namespace(n_samples=a.k, concurrency=a.concurrency, resume=True, save_reasoning=True)

    async def all_splits():
        chat = make_chat_fn(a.base_url, a.api_key, a.model, effort, mode["temperature"], mode["top_p"], a.max_tokens,
                            top_k=mode["top_k"], presence_penalty=mode["presence_penalty"])
        return {s: (await evaluate_set(run, chat, ReasoningFormat(), s, rows, out))[0] for s, rows in splits.items()}
    records = asyncio.run(all_splits())
    failed = sum(is_request_error(r) for recs in records.values() for r in recs)
    if failed:
        raise SystemExit(f"{failed} requests failed: run the same command again to retry only those")
    return records


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://localhost:8000/v1")
    ap.add_argument("--api-key", default="EMPTY")
    ap.add_argument("--model", required=True)
    ap.add_argument("--train-mode", choices=["thinking", "off"], required=True,
                    help="the mode to train: the one where the Gate-1 baseline shows room (docs/research_plan.md)")
    ap.add_argument("--shorten", action="store_true", help="train shorter right answers instead of more right answers")
    ap.add_argument("--effort", default="high", choices=["xhigh", "high", "low"], help="when thinking")
    ap.add_argument("--data-dir", default="data/processed")
    ap.add_argument("--samples-dir", default="data/processed/samples")
    ap.add_argument("--k", type=int, default=4, help="samples per problem and mode")
    ap.add_argument("--max-per-problem", type=int, default=1)
    ap.add_argument("--max-pass-rate", type=float, default=0.9, help="SFT skips problems the trained mode solves more often")
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--concurrency", type=int, default=128)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    for name in ("k", "concurrency"):  # fail before reading data or touching outputs
        if getattr(a, name) < 1:
            ap.error(f"--{name} must be a positive int, got {getattr(a, name)!r}")

    if a.shorten and a.train_mode != "off":
        ap.error("--shorten trains the direct mode: use --train-mode off")

    d, thinks, caps = Path(a.data_dir), a.train_mode == "thinking", {}
    splits = {s: load(d / f"{s}.jsonl")[: a.limit or None] for s in ("train", "val")}
    taught = {} if a.shorten else sample(a, a.effort, splits)         # where the SFT answers come from
    trained = taught if thinks else sample(a, "off", splits)          # how good the mode to be trained already is
    if a.shorten:
        caps = answer_caps(trained["train"])
        (d / "answer_caps.json").write_text(json.dumps(caps) + "\n")
        print(f"longest answer that counts, in tokens: {caps} -> {d / 'answer_caps.json'}")
        taught = trained = {split: within_caps(recs, caps) for split, recs in trained.items()}

    for split, out_name in (("train", "sft_rft.jsonl"), ("val", "sft_rft_val.jsonl")):
        by_id = {r["id"]: r for r in splits[split]}
        rates = pass_rates(trained[split])
        chosen = select_rft(taught[split], a.max_per_problem, a.max_pass_rate, rates=rates, thinking=not a.shorten)
        with (d / out_name).open("w", encoding="utf-8") as f:
            for s in chosen:
                f.write(json.dumps(to_sft_row(by_id[s["id"]], s, thinks), ensure_ascii=False) + "\n")
        print(f"{split}: the mode to train solves {sum(rates.values()) / len(rates):.1%} of attempts; "
              f"{len(chosen)} SFT rows -> {d / out_name}")
        if split == "train":
            keep = grpo_prompt_ids(rates)
            with (d / "grpo_prompts.jsonl").open("w", encoding="utf-8") as f:
                for r in splits[split]:
                    if r["id"] in keep:
                        f.write(json.dumps(r | ({"answer_cap": caps[r["source"]]} if caps else {}), ensure_ascii=False) + "\n")
            print(f"{split}: {len(keep)} problems solved in some but not all of {a.k} attempts -> {d / 'grpo_prompts.jsonl'}")


if __name__ == "__main__":
    main()
