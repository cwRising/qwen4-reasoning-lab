#!/usr/bin/env python3
"""Show what Qwen4's chat template really writes, for each thinking mode (CPU; downloads the tokenizer only).

scripts/train_grpo.py --check-tokenizer turns the facts below into pass/fail checks; this script is for reading them.
"""
import argparse

from transformers import AutoTokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="Qwen/Qwen4-35B-A3B")
    ap.add_argument("--subfolder", default="tokenizer-compat", help="the variant TRL can parse; '' = Qwen's own")
    a = ap.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(a.repo, subfolder=a.subfolder, trust_remote_code=not a.subfolder)
    question = [{"role": "user", "content": "What is 2+2? Put the answer in \\boxed{}."}]
    answer = {"role": "assistant", "reasoning_content": "Add them.", "content": "The answer is \\boxed{4}"}
    for effort in ("high", "low", "off"):
        prompt = tokenizer.apply_chat_template(question, add_generation_prompt=True, tokenize=False, reasoning_effort=effort)
        print(f"===== prompt, reasoning_effort={effort} =====\n{prompt!r}\n")
    for effort, message in (("high", answer), ("off", {k: v for k, v in answer.items() if k != "reasoning_content"})):
        text = tokenizer.apply_chat_template([*question, message], tokenize=False, reasoning_effort=effort)
        print(f"===== training text, reasoning_effort={effort} =====\n{text!r}\n")


if __name__ == "__main__":
    main()
