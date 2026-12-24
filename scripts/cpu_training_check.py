#!/usr/bin/env python3
"""Check the training setup on a CPU before renting a GPU: a few real TRL steps on a tiny random Qwen4-MoE.

    pip install torch transformers trl peft datasets xgrammar tiktoken
    python scripts/cpu_training_check.py          # about a minute; downloads the config and tokenizer, no weights

It takes Qwen4-35B-A3B's real config, shrinks every width and depth but keeps the architecture (linear and sparse
attention, mixture of experts, n-gram embedding, vision tower), and uses the real tokenizer, the real configs/*.yaml and
rows in the format scripts/sample_rft.py writes. The weights are random, so the loss value means nothing; what it proves
is that nothing between the config files and the optimizer step is broken:

  * every key in configs/sft.yaml and configs/grpo.yaml exists in the installed TRL;
  * the rendered training text has exactly one <think>...</think>, and the loss covers the reasoning, the answer and
    <|im_end|>, but not the prompt or the pre-filled <think>;
  * LoRA lands on the intended text-model layers only, and its weights move;
  * the reward functions survive pickling, as AsyncGRPOTrainer requires.
"""
import argparse
import json
import math
import pickle
import re
import sys
import tempfile
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).parent))
from train_grpo import check_reward_path, filter_kwargs, load_tokenizer  # noqa: E402

from qwen4lab.answers import ReasoningFormat  # noqa: E402
from qwen4lab.data import make_example  # noqa: E402
from qwen4lab.rewards import make_rewards  # noqa: E402
from qwen4lab.rft import to_sft_row  # noqa: E402


def tiny_config(model_id):
    from transformers import AutoConfig
    cfg = AutoConfig.from_pretrained(model_id)
    t = cfg.text_config
    t.hidden_size, t.num_hidden_layers, t.layer_types = 128, 4, t.layer_types[:4]   # three linear + one sparse attention
    t.num_attention_heads, t.num_key_value_heads = 2, 1
    t.linear_num_key_heads, t.linear_num_value_heads = 2, 2
    t.num_experts, t.num_experts_per_tok, t.moe_intermediate_size, t.shared_expert_intermediate_size = 8, 2, 64, 64
    t.ngram_vocab_size_base, t.ple_embed_dim, t.hc_lowrank = 1000, 128, 16
    v = cfg.vision_config
    v.depth, v.hidden_size, v.intermediate_size, v.num_heads, v.out_hidden_size = 1, 64, 64, 2, 128
    return cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=3)
    a = ap.parse_args()
    import torch
    import transformers
    import trl
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForMultimodalLM
    from trl import AsyncGRPOConfig, SFTConfig, SFTTrainer

    root = Path(__file__).resolve().parents[1]
    sft, grpo = (yaml.safe_load((root / "configs" / f"{n}.yaml").read_text()) for n in ("sft", "grpo"))
    print(f"torch {torch.__version__}, transformers {transformers.__version__}, trl {trl.__version__}")

    # --- GRPO: config keys, tokenizer path, picklable rewards
    filter_kwargs(AsyncGRPOConfig, grpo["trainer"], strict=True)
    tokenizer, tags = load_tokenizer(grpo), grpo["reasoning_tags"]
    rewards = make_rewards(ReasoningFormat(tags["open"], tags["close"], prefilled=True), grpo["reward_weights"],
                           close_token_id=tokenizer.convert_tokens_to_ids(tags["close"]))
    check_reward_path(tokenizer, pickle.loads(pickle.dumps(rewards))[0], tags, grpo["trainer"]["chat_template_kwargs"])
    print("GRPO: every config key is known to TRL; rewards pickle")

    # --- SFT: a few real steps
    rows = []
    for i in range(8):
        ex = make_example(id=f"x{i}", source="gsm8k", category="c", difficulty="d", kind="math",
                          problem=f"What is {i}+{i}?", answer=str(2 * i))
        rows.append(to_sft_row(ex, {"reasoning": f"{i} plus {i} is {2 * i}.", "content": f"The answer is \\boxed{{{2 * i}}}."}))
    ds = Dataset.from_list([{k: r[k] for k in ("prompt", "completion")} for r in rows])

    torch.manual_seed(0)
    model = AutoModelForMultimodalLM.from_config(tiny_config(sft["model_id"]), dtype=torch.float32)
    size = sum(p.numel() for p in model.parameters())
    lora = sft["lora"]
    peft_config = LoraConfig(r=lora["r"], lora_alpha=lora["alpha"], lora_dropout=lora["dropout"],
                             target_modules=lora["target_modules"], task_type="CAUSAL_LM")
    train = filter_kwargs(SFTConfig, sft["train"], strict=True)
    train |= {"max_steps": a.steps, "logging_steps": 1, "eval_strategy": "no", "save_strategy": "no", "bf16": False,
              "gradient_accumulation_steps": 1, "learning_rate": 1e-3, "use_cpu": True, "disable_tqdm": True}
    with tempfile.TemporaryDirectory() as tmp:
        trainer = SFTTrainer(model=model, args=SFTConfig(output_dir=tmp, **train), train_dataset=ds,
                             processing_class=tokenizer, peft_config=peft_config)
        batch = trainer.data_collator([trainer.train_dataset[0]])
        ids, labels = batch["input_ids"][0], batch["labels"][0]
        text, learned = tokenizer.decode(ids), tokenizer.decode(ids[labels != -100])
        want = f"{rows[0]['completion'][0]['reasoning_content']}</think>{rows[0]['completion'][0]['content']}<|im_end|>"
        assert text.count("<think>") == 1 and text.count("</think>") == 1, text
        assert learned.strip() == want, f"loss covers {learned!r}, expected {want!r}"
        print("SFT: the loss covers exactly", json.dumps(want))

        trainable = {n: p.detach().clone() for n, p in trainer.model.named_parameters() if p.requires_grad}
        layers = {re.sub(r"\.lora_[AB].*", "", n).split("base_model.model.")[-1] for n in trainable}
        stray = sorted(n for n in layers if not re.fullmatch(lora["target_modules"], n))
        assert not stray, f"LoRA on unintended layers: {stray}"
        trainer.train()
        losses = [h["loss"] for h in trainer.state.log_history if "loss" in h]
        moved = sum(not torch.equal(p, trainable[n]) for n, p in trainer.model.named_parameters() if n in trainable)
        assert losses and all(math.isfinite(x) for x in losses), losses
        assert moved == len(trainable), f"only {moved} of {len(trainable)} LoRA tensors received an update"
    kinds = sorted({re.sub(r"model\.language_model\.layers\.\d+\.", "", n) for n in layers})
    print(f"SFT: {len(losses)} steps on a {size / 1e6:.0f}M-parameter random Qwen4-MoE, losses {[round(x, 2) for x in losses]}")
    print(f"SFT: LoRA on {len(layers)} layers ({', '.join(kinds)}); all {len(trainable)} tensors updated")
    print("training setup OK")


if __name__ == "__main__":
    main()
