#!/usr/bin/env python3
"""Async GRPO + LoRA with verifiable rewards.

Topology (single node, 2 GPUs): GPU0 = vLLM server (scripts/serve_vllm_grpo.sh), GPU1 = this trainer.
The trainer publishes LoRA adapters under <output_dir>/.vllm_lora/ and tells vLLM to load them,
so both processes must see the same filesystem (they do on one pod).

--dry-run         data + rewards only, no torch: gold answers must score full marks, wrong ones 0.
--check-tokenizer also loads the real tokenizer and runs TRL's own decoding on a finished, a truncated and a direct
                  answer (CPU, a few MB of downloads). A real run always does this first.

Status: data, rewards, tokenizer path, config keys and LoRA targets are checked on CPU against TRL 1.20; the training
loop itself has not run on a GPU yet.
"""
import argparse
import dataclasses
import json

import yaml

from qwen4lab.answers import ReasoningFormat
from qwen4lab.rewards import make_rewards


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


def load_tokenizer(cfg):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(cfg["tokenizer"]["repo"], subfolder=cfg["tokenizer"].get("subfolder", ""))


def trl_message(tokenizer, prompt_ids, output_ids):
    """The message TRL's rollout loop builds from generated ids (AsyncRolloutLoop.generate_one)."""
    if getattr(tokenizer, "response_template", None) is None and getattr(tokenizer, "response_schema", None) is None:
        return {"role": "assistant", "content": tokenizer.decode(output_ids, skip_special_tokens=True)}
    from trl.chat_template_utils import parse_response
    return parse_response(tokenizer, output_ids, prefix=prompt_ids, tools=[])


def check_reward_path(tokenizer, correctness, tags, chat_template_kwargs=None):
    """Refuse to train if a truncated thought could earn a reward, or a finished answer could not."""
    prompt = tokenizer.apply_chat_template([{"role": "user", "content": "What is 3+4?"}], add_generation_prompt=True,
                                           return_dict=False, **(chat_template_kwargs or {}))
    tail = tokenizer.decode(prompt[-4:])
    if not tail.rstrip().endswith(tags["open"]):
        raise SystemExit(f"the generation prompt ends with {tail!r}, not with {tags['open']}: fix reasoning_tags")
    cases = {"finished": (f"3+4 is 7.{tags['close']}The answer is \\boxed{{7}}.<|im_end|>", True),
             "truncated thought": ("I guess \\boxed{7}, but let me double check this by", False),
             "direct answer": (f"{tags['close']}The answer is \\boxed{{7}}.<|im_end|>", True),
             "guess in the thought, wrong answer": (f"\\boxed{{7}}?{tags['close']}It is \\boxed{{8}}.<|im_end|>", False)}
    for name, (text, should_earn) in cases.items():
        ids = tokenizer.encode(text, add_special_tokens=False)
        r = correctness(completions=[[trl_message(tokenizer, prompt, ids)]], completion_ids=[ids], answer=["7"], kind=["math"])[0]
        print(f"  reward path, {name}: {r}")
        if (r > 0) is not should_earn:
            raise SystemExit(f"reward path is wrong for a {name}: earned {r}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/grpo.yaml")
    ap.add_argument("--max-steps", type=int, default=-1, help="use 20 for the Gate-0 smoke test")
    ap.add_argument("--strict", action="store_true", help="fail on config keys the installed TRL doesn't know")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--check-tokenizer", action="store_true")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    tags = cfg["reasoning_tags"]
    fmt = ReasoningFormat(tags["open"], tags["close"], prefilled=True)
    weights = cfg["reward_weights"]

    rows = [json.loads(l) for l in open(cfg["train_file"], encoding="utf-8")]
    assert rows, "empty train file - run scripts/prepare_data.py"
    correct, _ = make_rewards(fmt, weights)
    for r in rows[:50]:   # reward sanity: gold earns the full weight, a wrong or unfinished answer nothing
        gold = f"\\boxed{{{r['answer']}}}"
        for text, want in ((f"x{fmt.close_tag}{gold}", weights[0]), (f"x{fmt.close_tag}\\boxed{{__wrong__}}", 0.0), (gold, 0.0)):
            assert correct(completions=[text], answer=[r["answer"]], kind=[r["kind"]]) == [want], (r["id"], text)
    print(f"{len(rows)} training rows OK; reward sanity checks passed; weights={weights}")
    if a.dry_run:
        return

    tokenizer = load_tokenizer(cfg)
    close_id = tokenizer.convert_tokens_to_ids(tags["close"])
    reward_funcs = list(make_rewards(fmt, weights, close_token_id=close_id))
    check_reward_path(tokenizer, reward_funcs[0], tags, cfg["trainer"].get("chat_template_kwargs"))
    if a.check_tokenizer:
        return

    from datasets import load_dataset
    from peft import LoraConfig
    from trl import AsyncGRPOConfig, AsyncGRPOTrainer

    l = cfg["lora"]
    peft_config = LoraConfig(r=l["r"], lora_alpha=l["alpha"], lora_dropout=l["dropout"],
                             target_modules=l["target_modules"], task_type="CAUSAL_LM")
    tr = filter_kwargs(AsyncGRPOConfig, cfg["trainer"], a.strict)
    if a.max_steps > 0:
        tr["max_steps"] = a.max_steps
    args = AsyncGRPOConfig(output_dir=cfg["output_dir"], **tr)
    ds = load_dataset("json", data_files=cfg["train_file"], split="train")
    trainer = AsyncGRPOTrainer(model=cfg["model_id"], args=args, reward_funcs=reward_funcs, train_dataset=ds,
                               processing_class=tokenizer, peft_config=peft_config)
    trainer.train()   # log must contain "Adapter-only vLLM sync enabled" (per the TRL/HF write-up)
    trainer.save_model(cfg["output_dir"] + "/final_adapter")
    # <output_dir>/trainer_state.json: the per-step log (correctness reward, completion length, ...) that
    # scripts/plot_figures.py training turns into accuracy / response-length curves
    trainer.save_state()


if __name__ == "__main__":
    main()
