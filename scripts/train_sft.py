#!/usr/bin/env python3
"""LoRA SFT with TRL (see docs/research_plan.md).

--dry-run checks the data files without importing torch/trl.

Status: data format, chat template, loss mask, config keys and LoRA targets are checked on CPU by training a tiny
random-weight Qwen4-MoE for a few steps (scripts/cpu_training_check.py); the real model has not been trained yet.
"""
import argparse
import dataclasses
import json
from pathlib import Path

import yaml


def filter_kwargs(cls, kw, strict):
    names = {f.name for f in dataclasses.fields(cls)}
    kept = {k: v for k, v in kw.items() if k in names}
    dropped = sorted(set(kw) - set(kept))
    if dropped:
        msg = f"{cls.__name__} does not accept: {dropped}"
        if strict:
            raise SystemExit("ERROR " + msg)
        print("WARNING", msg, "(ignored)")
    return kept


def check_rows(path, n=3):
    rows = []
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            r = json.loads(line)
            answer = r["completion"][0]
            assert r["prompt"][0]["role"] == "user" and answer["role"] == "assistant", f"row {i}"
            effort = (r.get("chat_template_kwargs") or {}).get("reasoning_effort", "high")
            assert "<think>" not in answer["content"] and bool(answer.get("reasoning_content")) == (effort != "off"), \
                f"row {i}: thinking belongs in reasoning_content (the chat template adds the tags), and only when it is on"
            rows.append(r)
    assert rows, f"{path} is empty - run scripts/sample_rft.py first"
    print(f"{path}: {len(rows)} rows; first answer starts with: {rows[0]['completion'][0]['content'][:80]!r}")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/sft.yaml")
    ap.add_argument("--strict", action="store_true", help="fail on config keys the installed TRL doesn't know")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    check_rows(cfg["train_file"])
    check_rows(cfg["val_file"])
    if a.dry_run:
        return

    import torch
    from datasets import load_dataset
    from peft import LoraConfig
    from transformers import AutoModelForMultimodalLM, AutoTokenizer
    from trl import SFTConfig, SFTTrainer

    tokenizer = AutoTokenizer.from_pretrained(cfg["tokenizer"]["repo"], subfolder=cfg["tokenizer"].get("subfolder", ""))
    # device_map="auto" spreads the ~114 GB BF16 weights over the visible GPUs (naive model parallel).
    model = AutoModelForMultimodalLM.from_pretrained(cfg["model_id"], dtype=torch.bfloat16, device_map="auto")

    l = cfg["lora"]
    peft_config = LoraConfig(r=l["r"], lora_alpha=l["alpha"], lora_dropout=l["dropout"],
                             target_modules=l["target_modules"], task_type="CAUSAL_LM")
    args = SFTConfig(output_dir=cfg["output_dir"], **filter_kwargs(SFTConfig, cfg["train"], a.strict))
    ds = load_dataset("json", data_files={"train": cfg["train_file"], "val": cfg["val_file"]})
    trainer = SFTTrainer(model=model, args=args, train_dataset=ds["train"], eval_dataset=ds["val"],
                         processing_class=tokenizer, peft_config=peft_config)
    trainer.train()
    trainer.save_model(str(Path(cfg["output_dir"]) / "final_adapter"))


if __name__ == "__main__":
    main()
