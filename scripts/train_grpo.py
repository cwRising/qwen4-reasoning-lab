#!/usr/bin/env python3
"""Async GRPO + LoRA with verifiable rewards.

    python scripts/train_grpo.py --train-mode off      # the mode Gate 1 chose, as for scripts/sample_rft.py

Topology (single node, 2 GPUs): GPU0 = vLLM server (scripts/serve_vllm_grpo.sh), GPU1 = this trainer.
The trainer publishes LoRA adapters under <output_dir>/.vllm_lora/ and tells vLLM to load them,
so both processes must see the same filesystem (they do on one pod).

--dry-run         data + rewards only, no torch: gold answers must score full marks, wrong ones 0.
--check-tokenizer also loads the real tokenizer and runs TRL's own decoding on a finished, a truncated and a direct
                  answer (CPU, a few MB of downloads). A real run always does this first.

Status: data, rewards, tokenizer path, config keys and LoRA targets are checked on CPU against TRL 1.20, and the whole loop
has trained a small model there (scripts/cpu_grpo_check.py). It has not run on a GPU yet.
"""
import argparse
import dataclasses
import json
from pathlib import Path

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


def set_mode(cfg, mode: str) -> None:
    """The mode comes from the command line, never from YAML: there, an unquoted off is the boolean false, which would
    have trained the thinking mode on problems chosen for the direct one."""
    kwargs = cfg["trainer"]["chat_template_kwargs"]
    kwargs["reasoning_effort"] = "off" if mode == "off" else kwargs["reasoning_effort"]


def trains_thinking(cfg) -> bool:
    effort = cfg["trainer"]["chat_template_kwargs"]["reasoning_effort"]
    if not isinstance(effort, str):
        raise SystemExit(f"reasoning_effort is {effort!r}, not text (YAML turns an unquoted off into false): use --train-mode")
    return effort != "off"


def reward_setup(cfg, tokenizer=None):
    """(correctness, format) rewards for the mode being trained. With thinking off the prompt already closes the empty
    thought, so a completion is all answer: there is no </think> to wait for."""
    tags, thinking = cfg["reasoning_tags"], trains_thinking(cfg)
    close_id = tokenizer.convert_tokens_to_ids(tags["close"]) if tokenizer is not None and thinking else None
    return make_rewards(ReasoningFormat(tags["open"], tags["close"], prefilled=thinking), cfg["reward_weights"], close_id)


def check_rewards_on_rows(cfg, rows):
    """The gold answer earns the full weight; a wrong one, or one still inside the thought, earns nothing."""
    correctness, _ = reward_setup(cfg)
    full, close = cfg["reward_weights"][0], cfg["reasoning_tags"]["close"]
    for r in rows:
        gold = f"\\boxed{{{r['answer']}}}"
        cases = [(f"x{close}{gold}", full), (f"x{close}\\boxed{{__wrong__}}", 0.0), (gold, 0.0)] if trains_thinking(cfg) \
            else [(gold, full), ("\\boxed{__wrong__}", 0.0)]
        for text, want in cases:
            assert correctness(completions=[text], answer=[r["answer"]], kind=[r["kind"]]) == [want], (r["id"], text)


def check_reward_path(tokenizer, correctness, cfg):
    """Refuse to train if a truncated thought could earn a reward, or a finished answer could not, once TRL has decoded it."""
    tags, thinking = cfg["reasoning_tags"], trains_thinking(cfg)
    prompt = tokenizer.apply_chat_template([{"role": "user", "content": "What is 3+4?"}], add_generation_prompt=True,
                                           return_dict=False, **cfg["trainer"]["chat_template_kwargs"])
    tail = tokenizer.decode(prompt[-4:])
    if not tail.rstrip().endswith(tags["open"] if thinking else tags["close"]):
        raise SystemExit(f"the generation prompt ends with {tail!r}: reasoning_tags do not match this template")
    if thinking:
        cases = [("finished answer", f"3+4 is 7.{tags['close']}The answer is \\boxed{{7}}.<|im_end|>", True),
                 ("truncated thought", "I guess \\boxed{7}, but let me double check this by", False),
                 ("direct answer", f"{tags['close']}The answer is \\boxed{{7}}.<|im_end|>", True),
                 ("right guess in the thought, wrong answer", f"\\boxed{{7}}?{tags['close']}It is \\boxed{{8}}.<|im_end|>", False)]
    else:
        cases = [("right answer", "3+4 is 7, so \\boxed{7}.<|im_end|>", True),
                 ("wrong answer", "\\boxed{7}? No: \\boxed{8}.<|im_end|>", False)]
    for name, text, should_earn in cases:
        ids = tokenizer.encode(text, add_special_tokens=False)
        r = correctness(completions=[[trl_message(tokenizer, prompt, ids)]], completion_ids=[ids], answer=["7"], kind=["math"])[0]
        print(f"  reward path, {name}: {r}")
        if (r > 0) is not should_earn:
            raise SystemExit(f"reward path is wrong for a {name}: earned {r}")


def stop_when_nothing_to_learn(share: float = 0.9, updates: int = 5):
    """TRL drops every group whose answers all earn the same. Once nearly all do, each update waits for the few that do not, and two
    GPUs are paid for waiting. End the run instead; main() then saves the adapter and the log as usual."""
    from transformers import TrainerCallback

    class Stop(TrainerCallback):
        in_a_row = 0

        def on_log(self, args, state, control, logs=None, **_):
            if "frac_zero_std_groups" in (logs or {}):
                self.in_a_row = self.in_a_row + 1 if float(logs["frac_zero_std_groups"]) >= share else 0
                if self.in_a_row == updates:
                    print(f"step {state.global_step}: {updates} updates in a row, at least {share:.0%} of the groups had equal rewards. Stopping.")
                    control.should_training_stop = True
    return Stop()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/grpo.yaml")
    ap.add_argument("--train-mode", choices=["thinking", "off"], required=True, help="off trains the direct answers")
    ap.add_argument("--train-file", default="", help="instead of the config's; train.jsonl works before any sampling")
    ap.add_argument("--max-steps", type=int, default=-1, help="use 20 for the Gate-0 smoke test")
    ap.add_argument("--strict", action="store_true", help="fail on config keys the installed TRL doesn't know")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--check-tokenizer", action="store_true")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    cfg["train_file"] = a.train_file or cfg["train_file"]
    set_mode(cfg, a.train_mode)

    if not Path(cfg["train_file"]).exists():
        raise SystemExit(f"{cfg['train_file']} is missing: run scripts/sample_rft.py, or pass --train-file")
    rows = [json.loads(l) for l in open(cfg["train_file"], encoding="utf-8")]
    assert rows, f"{cfg['train_file']} is empty"
    check_rewards_on_rows(cfg, rows[:50])
    print(f"{len(rows)} training rows OK; reward sanity checks passed; weights={cfg['reward_weights']}")
    if a.dry_run:
        return

    tokenizer = load_tokenizer(cfg)
    reward_funcs = list(reward_setup(cfg, tokenizer))
    check_reward_path(tokenizer, reward_funcs[0], cfg)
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
                               processing_class=tokenizer, peft_config=peft_config, callbacks=[stop_when_nothing_to_learn()])
    trainer.train()   # log must contain "Adapter-only vLLM sync enabled" (per the TRL/HF write-up)
    trainer.save_model(cfg["output_dir"] + "/final_adapter")
    # <output_dir>/trainer_state.json: the per-step log (correctness reward, completion length, ...) that
    # scripts/plot_figures.py training turns into accuracy / response-length curves
    trainer.save_state()


if __name__ == "__main__":
    main()
