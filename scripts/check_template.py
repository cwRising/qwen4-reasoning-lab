#!/usr/bin/env python3
"""Gate-0 helper (CPU, downloads only tokenizer/template files): show how the Qwen4 chat template
renders prompts, reasoning effort and assistant turns, so the <think> tags used by the reward
functions / SFT data can be CONFIRMED instead of assumed.
"""
import argparse

from transformers import AutoProcessor


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--processor", default="huggingface/Qwen4-35B-A3B-processor")
    a = ap.parse_args()
    proc = AutoProcessor.from_pretrained(a.processor)
    msgs = [{"role": "user", "content": "What is 2+2? Put the answer in \\boxed{}."}]
    for effort in ["high", "low", "off"]:
        text = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, reasoning_effort=effort)
        print(f"===== generation prompt, reasoning_effort={effort!r} =====\n{text!r}\n")
    full = msgs + [{"role": "assistant", "content": "<think>\nadd them\n</think>\n\nThe answer is \\boxed{4}"}]
    print("===== full conversation (assistant turn contains <think> text) =====")
    print(repr(proc.apply_chat_template(full, tokenize=False)))
    print("\nCheck: (1) which think tags appear? (2) is the opening tag pre-filled in the generation prompt?"
          "\n(3) does the template keep or strip reasoning in past assistant turns?"
          "\nThen set reasoning_tags in configs/grpo.yaml and --think-open/--think-close for evaluate.py.")


if __name__ == "__main__":
    main()
