#!/usr/bin/env python3
"""Async GRPO + LoRA with verifiable rewards.  UNTESTED ON GPU until the Gate-0 smoke test.

Topology (single node, 2 GPUs): GPU0 = vLLM server (scripts/serve_vllm_grpo.sh), GPU1 = this trainer.
The trainer publishes LoRA adapters under <output_dir>/.vllm_lora/ and tells vLLM to load them,
so both processes must see the same filesystem (they do on one pod).

--dry-run verifies data + reward functions on CPU (gold answers must score 1.0, wrong ones 0.0).
"""
import argparse
import dataclasses
import json

import yaml

from qwen4lab.answers import ReasoningFormat
from qwen4lab.rewards import make_rewards


def scaled(fn, w, name):
    def wrapped(*args, **kwargs):
        return [w * x for x in fn(*args, **kwargs)]
    wrapped.__name__ = name
    return wrapped


def filter_kwargs(cls, kw, strict):
    names = {f.name for f in dataclasses.fields(cls)}
    kept = {k: v for k, v in kw.items() if k in names}
    dropped = sorted(set(kw) - set(kept))
    if dropped:
        msg = f"{cls.__name__} does not accept: {dropped}"
        if strict:
            raise SystemExit("ERROR " + msg)
        print("WARNING", msg, "(ignored - check the installed TRL version / docs)")
    return kept


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/grpo.yaml")
    ap.add_argument("--max-steps", type=int, default=-1, help="use 20 for the Gate-0 smoke test")
    ap.add_argument("--strict", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))

    fmt = ReasoningFormat(cfg["reasoning_tags"]["open"], cfg["reasoning_tags"]["close"])
    correct, format_ = make_rewards(fmt)
    w_correct, w_format = cfg["trainer"].pop("reward_weights", [1.0, 0.1])
    reward_funcs = [scaled(correct, w_correct, "correctness_reward"), scaled(format_, w_format, "format_reward")]

    rows = [json.loads(l) for l in open(cfg["train_file"], encoding="utf-8")]
    assert rows, "empty train file - run scripts/prepare_data.py"
    for r in rows[:50]:   # reward sanity: gold -> 1.0, a wrong answer -> 0.0
        good = f"{fmt.open_tag}x{fmt.close_tag}\\boxed{{{r['answer']}}}"
        bad = f"{fmt.open_tag}x{fmt.close_tag}\\boxed{{__wrong__}}"
        assert reward_funcs[0](completions=[good], answer=[r["answer"]], kind=[r["kind"]]) == [w_correct], r["id"]
        assert reward_funcs[0](completions=[bad], answer=[r["answer"]], kind=[r["kind"]]) == [0.0], r["id"]
    print(f"{len(rows)} training rows OK; reward sanity checks passed; weights=[{w_correct}, {w_format}]")
    if a.dry_run:
        return

    from datasets import load_dataset
    from peft import LoraConfig
    try:
        from trl import AsyncGRPOConfig, AsyncGRPOTrainer
    except ImportError:
        from trl.experimental.async_grpo import AsyncGRPOConfig, AsyncGRPOTrainer

    l = cfg["lora"]
    peft_config = LoraConfig(r=l["r"], lora_alpha=l["alpha"], lora_dropout=l["dropout"],
                             target_modules=l["target_modules"], task_type="CAUSAL_LM")
    tr = filter_kwargs(AsyncGRPOConfig, cfg["trainer"], a.strict)
    if a.max_steps > 0:
        tr["max_steps"] = a.max_steps
    args = AsyncGRPOConfig(output_dir=cfg["output_dir"], **tr)
    ds = load_dataset("json", data_files=cfg["train_file"], split="train")
    trainer = AsyncGRPOTrainer(model=cfg["model_id"], args=args, reward_funcs=reward_funcs,
                               train_dataset=ds, peft_config=peft_config)
    trainer.train()   # log must contain "Adapter-only vLLM sync enabled" (per the TRL/HF write-up)
    trainer.save_model(cfg["output_dir"] + "/final_adapter")
    # <output_dir>/trainer_state.json: the per-step log (correctness reward, completion length, ...) that
    # scripts/plot_figures.py training turns into accuracy / response-length curves
    trainer.save_state()


if __name__ == "__main__":
    main()
